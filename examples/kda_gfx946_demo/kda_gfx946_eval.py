#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""KDA gfx946 bring-up verification, TFLOPS/MFU benchmark, and hipprof target."""

import argparse
import json
import math
import os
import statistics
import sys
import time

import torch
import flash_train.torch as ft


def kda_model_flops(T: int, H: int, C: int = 64, K: int = 128, V: int = 128):
    """Exact chunked-KDA MODEL FLOPs (PaLM MFU convention: bwd = 2x fwd).

    Per chunk (C=64) and head (K=V=128) in MACs:
      - intra-chunk (Akk, Aqk, w, u): 4 * C^2 * K
      - UT inverse:                   C^3 / 3
      - recurrence (v_new, o_inter, h): 3 * C * K * V
      - o_intra (Aqk @ v_new):        C^2 * V
    """
    nt = (T + C - 1) // C
    fwd_macs = nt * H * (4 * C * C * K + (C ** 3) / 3.0 + 3 * C * K * V + C * C * V)
    fwd_flops = 2.0 * fwd_macs
    bwd_flops = 2.0 * fwd_flops
    return fwd_flops, bwd_flops, fwd_flops + bwd_flops


def kda_io_bytes(T: int, H: int, K: int = 128, V: int = 128):
    """Lower-bound external HBM tensor bytes (q,k,v,g bf16 + beta fp32 + o bf16; bwd ~3.2x)."""
    # fwd reads q,k,v,g (4 * 2B * K) + beta (4B), writes o (2B * V)
    fwd_bytes = float(T * H) * (4 * 2 * K + 4 + 2 * V)
    # bwd reads q,k,v,g,do,beta (5*2B*K + 4B) + writes dq,dk,dv,dg,dbeta (4*2B*K + 4B)
    bwd_bytes = float(T * H) * (9 * 2 * K + 8)
    return fwd_bytes, bwd_bytes, fwd_bytes + bwd_bytes


def rel_rms(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    denom = r.norm().clamp_min(1e-30)
    return float((g - r).norm() / denom)


def max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.detach().double() - ref.detach().double()).abs().max())


def make_inputs(T: int, H: int, *, gate_in_kernel: bool = True, seed: int = 2026, device="cuda"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen)
    q = (r(T, H, 128) * 0.3).bfloat16().to(device)
    k = (r(T, H, 128) * 0.3).bfloat16().to(device)
    v = (r(T, H, 128) * 0.3).bfloat16().to(device)
    beta = r(T, H).sigmoid().to(device)
    if gate_in_kernel:
        g = (r(T, H, 128) * 0.3).bfloat16().to(device)
        a_log = torch.log(1.0 + 15.0 * torch.rand(H, generator=gen)).to(device)
        dt_bias = (r(H * 128) * 0.1).to(device)
    else:
        # fp32 log-decay in [-5, 0)
        g = (-torch.rand(T, H, 128, generator=gen) * 1.5 - 0.05).float().to(device)
        a_log = None
        dt_bias = None
    d_o = (r(T, H, 128) * 0.3).bfloat16().to(device)
    return q, k, v, g, beta, a_log, dt_bias, d_o


def run_verify(args):
    print("=" * 78)
    print("KDA gfx946 Correctness Gate (vs FP64 oracle + determinism)")
    print("Device:", torch.cuda.get_device_name(0), "| flash_train:", ft.__file__)
    print("=" * 78)

    cases = [
        # (name, T, H, cu_seqlens, l2norm, gate_in_kernel, disable_recompute)
        ("dense_1024_H4_k3", 1024, 4, None, True, True, None),
        ("dense_1024_H4_nol2", 1024, 4, None, False, True, None),
        ("dense_1024_H4_fp32g", 1024, 4, None, True, False, None),
        ("dense_1024_H4_recomp", 1024, 4, None, True, True, False),
        ("dense_1024_H4_keeph", 1024, 4, None, True, True, True),
        ("glm_2048_H8_k3", 2048, 8, None, True, True, None),
        ("dense_2048_H12_k3", 2048, 12, None, True, True, None),
        ("varlen_1024_H4_3seg", 1024, 4, [0, 130, 500, 1024], True, True, None),
        ("varlen_2048_H8_2seg", 2048, 8, [0, 1024, 2048], True, True, None),
        ("varlen_1024_H4_nol2", 1024, 4, [0, 200, 777, 1024], False, True, None),
    ]
    if args.full_verify:
        cases.extend([
            ("dense_4096_H24_k3", 4096, 24, None, True, True, None),
            ("dense_2048_H64_wide", 2048, 64, None, True, True, None),
        ])

    # Thresholds matching flash-train KDA contract (PR #556 / docs/usage.md)
    limits = {
        "o": 2e-2, "dq": 4e-2, "dk": 4e-2, "dv": 4e-2,
        "dg": 6e-2, "dbeta": 6e-2, "dA": 6e-2, "ddtb": 6e-2,
    }

    results = []
    all_ok = True
    for idx, (name, T, H, cu_list, l2n, gik, dis_rec) in enumerate(cases):
        q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(T, H, gate_in_kernel=gik, seed=2026 + idx)
        cu = torch.tensor(cu_list, dtype=torch.int32, device="cuda") if cu_list is not None else None

        def run_ft():
            leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]
            kw = dict(
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=l2n,
                disable_recompute=dis_rec,
            )
            if gik:
                al = a_log.detach().clone().requires_grad_(True)
                db = dt_bias.detach().clone().requires_grad_(True)
                leaves.extend([al, db])
                kw["A_log"] = al
                kw["dt_bias"] = db
            o = ft.kimi_delta_attention(*leaves[:5], **kw)
            grads = torch.autograd.grad(o, leaves, d_o)
            return o, grads

        o1, gr1 = run_ft()
        o2, gr2 = run_ft()
        torch.cuda.synchronize()

        # Determinism check (bitwise identical across runs)
        det_diffs = [int((o1 != o2).sum())] + [int((a != b).sum()) for a, b in zip(gr1, gr2)]
        det_ok = all(d == 0 for d in det_diffs)

        # FP64 reference check
        ref_leaves = [t.detach().double().requires_grad_(True) for t in (q, k, v, g, beta)]
        ref_kw = dict(cu_seqlens=cu, use_qk_l2norm_in_kernel=l2n)
        if gik:
            al64 = a_log.detach().double().requires_grad_(True)
            db64 = dt_bias.detach().double().requires_grad_(True)
            ref_leaves.extend([al64, db64])
            ref_kw["A_log"] = al64
            ref_kw["dt_bias"] = db64
        o_ref = ft.kda_reference(*ref_leaves[:5], **ref_kw)
        gr_ref = torch.autograd.grad(o_ref, ref_leaves, d_o.double())

        names = ["o", "dq", "dk", "dv", "dg", "dbeta"] + (["dA", "ddtb"] if gik else [])
        gots = [o1] + list(gr1)
        refs = [o_ref] + list(gr_ref)

        errs = {}
        case_ok = det_ok
        for nm, gt, rf in zip(names, gots, refs):
            fin = bool(torch.isfinite(gt).all())
            rr = rel_rms(gt, rf) if fin else float("inf")
            errs[nm] = rr
            if (not fin) or rr >= limits[nm]:
                case_ok = False

        # Also spot-check chunk_kda Megatron entry wrapper on first case
        if idx == 0:
            c_leaves = [t.detach().clone().unsqueeze(0).requires_grad_(True) for t in (q, k, v, g, beta)]
            al_c = a_log.detach().clone().requires_grad_(True)
            db_c = dt_bias.detach().clone().requires_grad_(True)
            oc, _ = ft.chunk_kda(
                *c_leaves, A_log=al_c, dt_bias=db_c,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                safe_gate=True, lower_bound=-5.0, transpose_state_layout=True,
            )
            if int((oc.squeeze(0) != o1).sum()) != 0:
                case_ok = False
                errs["chunk_kda_wrap"] = 1.0

        all_ok = all_ok and case_ok
        status = "PASS" if case_ok else "FAIL"
        err_str = " ".join(f"{nm}={errs[nm]:.2e}" for nm in names)
        print(f"[{status}] {name:22s} det={'OK' if det_ok else 'DIFF'} | {err_str}")
        results.append({
            "case": name, "T": T, "H": H, "cu_seqlens": cu_list,
            "l2norm": l2n, "gate_in_kernel": gik, "disable_recompute": dis_rec,
            "deterministic": det_ok, "rel_rms": errs, "pass": case_ok,
        })

    print("-" * 78)
    print("OVERALL VERIFY:", "PASS" if all_ok else "FAIL")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(0), "all_pass": all_ok, "cases": results}, f, indent=2)
    sys.exit(0 if all_ok else 1)


def measure_gemm_peak_tflops() -> float:
    """Measure achievable BF16 GEMM TFLOPS on this card (8192^3) as a practical peak reference."""
    n = 8192
    a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        _ = a @ b
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    med_ms = statistics.median(ts)
    return (2.0 * n * n * n) / (med_ms * 1e-3) / 1e12


def gpu_median_ms(fn, warmup: int, reps: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), min(ts)


def parse_shapes(spec: str):
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        t_s, h_s = tok.lower().replace("/", "x").split("x")
        out.append((int(t_s), int(h_s)))
    return out


def run_bench(args):
    props = torch.cuda.get_device_properties(0)
    cus = props.multi_processor_count
    # Note: on some HIP/DTK versions clock_rate may be in kHz or unavailable
    clk_khz = getattr(props, "clock_rate", 0)
    clk_ghz = clk_khz / 1e6 if clk_khz > 0 else 0.0

    # BF16 2-pass 16x16x16 MMAC = 4096 FLOPs/cycle/CU on gfx936/gfx938/gfx946
    auto_peak = (cus * clk_ghz * 4096.0 / 1000.0) if clk_ghz > 0 else 0.0
    gemm_peak = measure_gemm_peak_tflops() if args.measure_gemm_peak else 0.0

    if args.peak_tflops > 0:
        peak_tflops = args.peak_tflops
        peak_src = f"user-specified ({peak_tflops:.1f} TFLOPS)"
    elif auto_peak > 0:
        peak_tflops = auto_peak
        peak_src = f"auto CU*clk*4096 ({cus} CU * {clk_ghz:.3f} GHz -> {peak_tflops:.1f} TFLOPS)"
    elif gemm_peak > 0:
        peak_tflops = gemm_peak
        peak_src = f"measured BF16 GEMM 8192^3 ({peak_tflops:.1f} TFLOPS)"
    else:
        peak_tflops = 0.0
        peak_src = "unknown (pass --peak-tflops to compute MFU)"

    shapes = parse_shapes(args.shapes)
    print("=" * 116)
    print(f"KDA gfx946 Performance Benchmark | Device: {props.name} ({cus} CUs, gcnArch={getattr(props, 'gcnArchName', '?')})")
    print(f"MFU Peak Ref: {peak_src}" + (f" | Measured BF16 GEMM 8192^3: {gemm_peak:.1f} TFLOPS" if gemm_peak > 0 else ""))
    print(f"Settings: l2norm={args.l2norm}, gate_in_kernel=True, warmup={args.warmup}, reps={args.reps}")
    print("=" * 116)
    hdr = (
        f"{'Shape':>10s} | {'Fwd ms':>8s} {'Bwd ms':>8s} {'Tot ms':>8s} | "
        f"{'Fwd TF':>7s} {'Bwd TF':>7s} {'Tot TF':>7s} | "
        f"{'MFU%':>6s} {'vsGEMM%':>7s} | {'IO GB/s':>8s}"
    )
    print(hdr)
    print("-" * 116)

    rows = []
    for T, H in shapes:
        q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(T, H, gate_in_kernel=True, seed=2026)
        leaves = [t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias)]
        kw = dict(A_log=leaves[5], dt_bias=leaves[6], use_qk_l2norm_in_kernel=args.l2norm)

        def fwd_only():
            with torch.no_grad():
                return ft.kimi_delta_attention(q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=args.l2norm)

        def fwd_bwd():
            o = ft.kimi_delta_attention(*leaves[:5], **kw)
            torch.autograd.grad(o, leaves, d_o)

        fwd_ms, fwd_min = gpu_median_ms(fwd_only, args.warmup, args.reps)
        tot_ms, tot_min = gpu_median_ms(fwd_bwd, args.warmup, args.reps)
        bwd_ms = max(tot_ms - fwd_ms, 1e-6)

        fwd_fl, bwd_fl, tot_fl = kda_model_flops(T, H)
        fwd_tf = fwd_fl / (fwd_ms * 1e-3) / 1e12
        bwd_tf = bwd_fl / (bwd_ms * 1e-3) / 1e12
        tot_tf = tot_fl / (tot_ms * 1e-3) / 1e12

        mfu = (tot_tf / peak_tflops * 100.0) if peak_tflops > 0 else 0.0
        vs_gemm = (tot_tf / gemm_peak * 100.0) if gemm_peak > 0 else 0.0
        _, _, tot_bytes = kda_io_bytes(T, H)
        io_gbs = tot_bytes / (tot_ms * 1e-3) / 1e9

        print(
            f"{f'{T}/{H}':>10s} | {fwd_ms:8.3f} {bwd_ms:8.3f} {tot_ms:8.3f} | "
            f"{fwd_tf:7.2f} {bwd_tf:7.2f} {tot_tf:7.2f} | "
            f"{mfu:5.1f}% {vs_gemm:6.1f}% | {io_gbs:8.1f}"
        )
        rows.append({
            "T": T, "H": H,
            "fwd_ms": round(fwd_ms, 4), "bwd_ms": round(bwd_ms, 4), "tot_ms": round(tot_ms, 4),
            "fwd_min_ms": round(fwd_min, 4), "tot_min_ms": round(tot_min, 4),
            "fwd_tflops": round(fwd_tf, 3), "bwd_tflops": round(bwd_tf, 3), "tot_tflops": round(tot_tf, 3),
            "mfu_pct": round(mfu, 2), "vs_gemm_pct": round(vs_gemm, 2),
            "io_lower_bound_gbs": round(io_gbs, 2),
            "model_total_gflops": round(tot_fl / 1e9, 3),
        })

    print("-" * 116)
    print("Note: TFLOPS uses exact chunked-KDA MODEL FLOPs (bwd = 2x fwd, PaLM MFU convention; recompute excluded).")
    print("      IO GB/s is external tensor I/O lower bound (excludes internal workspace hand-offs).")

    if args.out_json:
        payload = {
            "device": props.name,
            "gcn_arch": getattr(props, "gcnArchName", ""),
            "cu_count": cus,
            "clock_ghz": clk_ghz,
            "peak_tflops_used": peak_tflops,
            "peak_tflops_source": peak_src,
            "measured_bf16_gemm_tflops": gemm_peak,
            "l2norm_in_kernel": args.l2norm,
            "rows": rows,
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)


def run_profile(args):
    shapes = parse_shapes(args.shapes)
    T, H = shapes[0]
    q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(T, H, gate_in_kernel=True, seed=2026)
    leaves = [t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias)]
    kw = dict(A_log=leaves[5], dt_bias=leaves[6], use_qk_l2norm_in_kernel=args.l2norm)

    def step():
        o = ft.kimi_delta_attention(*leaves[:5], **kw)
        torch.autograd.grad(o, leaves, d_o)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    for _ in range(args.reps):
        step()
    torch.cuda.synchronize()
    print(f"Profile workload done: T={T} H={H} warmup={args.warmup} reps={args.reps}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["verify", "bench", "profile"], default="bench")
    p.add_argument(
        "--shapes",
        default="2048x8,4096x12,8192x12,8192x24,8192x48,8192x64,16384x12,16384x24,16384x48,32768x12",
        help="Comma-separated TxH shapes",
    )
    p.add_argument("--l2norm", type=lambda x: x.lower() not in ("0", "false", "no"), default=True)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--peak-tflops", type=float, default=float(os.environ.get("PEAK_TFLOPS", "0")))
    p.add_argument("--measure-gemm-peak", action="store_true")
    p.add_argument("--full-verify", action="store_true")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    if args.mode == "verify":
        run_verify(args)
    elif args.mode == "bench":
        run_bench(args)
    else:
        run_profile(args)


if __name__ == "__main__":
    main()
