#!/usr/bin/env python3
"""
Deterministic, Pure-Kernel MFU & MBU Benchmark for Chunked KDA (v2 — Audited 2026-12-21).

Fixes 5 audited discrepancies found in Dec 4 `kda_mfu_mbu_bench.py` while keeping 100%
apples-to-apples FLOPs and `McvNYt` theoretical-BW (`3600 GB/s`) alignment with Feishu
`Pg15w8A0eiHDq0kBxcWc6hXVneh`:
  1. `gfx946_96cu_0p8` `peak_bw_gbs` aligned to `3600.0 GB/s` (matches `McvNYt`/`AUQkuh`)
     and `attainable_bw_gbs` calibrated to `2176.3 GB/s` (full-duplex HBM copy peak).
  2. `KDA_HIP_KERNEL_MODELS` updated for all `gfx946` kernels (`fwd_prep_a` single-pass,
     `wu_946_4cta_fg`, `dav_aform`, `dhu_v8b4w`/`n16`, `wy_s4a_946`, `wy_s4b_946`,
     `wy_s4b_946_w8`, `bwd_tail` with fused dq/dk).
  3. `--save-h-max-h` configurable (default `96` on `gfx946` 144 GB HBM, `64` elsewhere).
  4. Retains Dec 4 exact `kda_model_flops()` (PaLM dense-square convention used across all
     platforms) as primary AND also emits strict lower-triangular FLOPs / MFU (`0.8209x`)
     for ceiling transparency.
  5. Zero-overhead whole-op `hipEvent` timing (supports `flash_train`, `standalone_so`,
     and `fla`) plus native `--pmc-detail-json` ingestion for exact `hipprof --pmc`
     per-kernel timing and DRAM bytes (`RD = TCC_EA_RDREQ * 256`,
     `WR = 64 * WRREQ_64B + 32 * (WRREQ - WRREQ_64B)`).
"""

import argparse
import ctypes
import json
import math
import os
import re
import statistics
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Hardware Specifications (Theoretical Peaks aligned with Feishu `McvNYt`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareSpec:
    key: str
    display_name: str
    peak_tflops_bf16: float
    peak_bw_gbs: float         # Theoretical HBM peak (Feishu `McvNYt` denominator)
    attainable_bw_gbs: float   # Measured full-duplex HBM copy peak on real silicon
    lds_kb_per_cu: int

    @property
    def ridge_point_theo(self) -> float:
        return (self.peak_tflops_bf16 * 1e3) / self.peak_bw_gbs

    @property
    def ridge_point_att(self) -> float:
        return (self.peak_tflops_bf16 * 1e3) / self.attainable_bw_gbs


HARDWARE_SPECS: Dict[str, HardwareSpec] = {
    "gfx936": HardwareSpec(
        key="gfx936",
        display_name="BW1000 (gfx936, 80CU)",
        peak_tflops_bf16=480.0,
        peak_bw_gbs=1843.2,
        attainable_bw_gbs=1520.0,
        lds_kb_per_cu=64,
    ),
    "gfx938": HardwareSpec(
        key="gfx938",
        display_name="BW1102 (gfx938, 72CU)",
        peak_tflops_bf16=430.0,
        peak_bw_gbs=2400.0,
        attainable_bw_gbs=1890.0,
        lds_kb_per_cu=64,
    ),
    "h20-3e": HardwareSpec(
        key="h20-3e",
        display_name="NVIDIA H20-3e (141GB HBM3e)",
        peak_tflops_bf16=148.0,
        peak_bw_gbs=4800.0,
        attainable_bw_gbs=3820.0,
        lds_kb_per_cu=228,
    ),
    "h20": HardwareSpec(
        key="h20",
        display_name="NVIDIA H20 (96GB HBM3)",
        peak_tflops_bf16=148.0,
        peak_bw_gbs=4000.0,
        attainable_bw_gbs=3820.0,
        lds_kb_per_cu=228,
    ),
    "gfx946_96cu_0p8": HardwareSpec(
        key="gfx946_96cu_0p8",
        display_name="Shaobo 96CU @0.80GHz (gfx946)",
        peak_tflops_bf16=314.5728,
        peak_bw_gbs=3600.0,        # Aligned with Feishu `McvNYt` / `AUQkuh` (3.6 TB/s)
        attainable_bw_gbs=2176.3,  # Calibrated full-duplex HBM copy peak @0.80GHz
        lds_kb_per_cu=128,
    ),
    "gfx946_96cu_1p5": HardwareSpec(
        key="gfx946_96cu_1p5",
        display_name="Shaobo 96CU @1.50GHz (gfx946)",
        peak_tflops_bf16=589.824,
        peak_bw_gbs=3600.0,
        attainable_bw_gbs=2836.0,
        lds_kb_per_cu=128,
    ),
}


def detect_hardware_spec(hw_override: str = "auto") -> HardwareSpec:
    if hw_override != "auto":
        if hw_override not in HARDWARE_SPECS:
            raise ValueError(f"Unknown --hw '{hw_override}'. Choices: {sorted(HARDWARE_SPECS)}")
        return HARDWARE_SPECS[hw_override]
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "") or ""
    name = (props.name or "").lower()
    if "gfx936" in arch:
        return HARDWARE_SPECS["gfx936"]
    if "gfx938" in arch:
        return HARDWARE_SPECS["gfx938"]
    if "gfx946" in arch:
        return HARDWARE_SPECS["gfx946_96cu_0p8"]
    if "h20-3e" in name or ("h20" in name and props.total_memory > 120 * (1024 ** 3)):
        return HARDWARE_SPECS["h20-3e"]
    if "h20" in name:
        return HARDWARE_SPECS["h20"]
    raise RuntimeError(f"Cannot auto-detect hardware spec for name={props.name!r}, arch={arch!r}; pass --hw")


# ---------------------------------------------------------------------------
# 2. KDA Model FLOPs (Dec 4 Feishu Convention + Strict Lower-Triangular Ref)
# ---------------------------------------------------------------------------
def kda_model_flops(T: int, H: int, C: int = 64, K: int = 128, V: int = 128) -> Tuple[float, float, float]:
    """Chunked-KDA theoretical Model FLOPs (PaLM convention: bwd = 2x fwd, excludes recompute)."""
    nt = (T + C - 1) // C
    fwd_macs = nt * H * (4 * C * C * K + (C ** 3) / 3.0 + 3 * C * K * V + C * C * V)
    fwd_flops = 2.0 * fwd_macs
    bwd_flops = 2.0 * fwd_flops
    return fwd_flops, bwd_flops, fwd_flops + bwd_flops


def kda_strict_tri_flops(T: int, H: int, C: int = 64, K: int = 128, V: int = 128) -> Tuple[float, float, float]:
    """Strict lower-triangular KDA FLOPs (C^2/2 for causal/triangular ops, 0.8209x PaLM)."""
    nt = (T + C - 1) // C
    fwd_macs = nt * H * (2.5 * C * C * K + (C ** 3) / 3.0 + 3 * C * K * V + 0.5 * C * C * V)
    fwd_flops = 2.0 * fwd_macs
    bwd_flops = 2.0 * fwd_flops
    return fwd_flops, bwd_flops, fwd_flops + bwd_flops


def kda_min_io_bytes(T: int, H: int, K: int = 128, V: int = 128) -> Tuple[float, float, float]:
    """Algorithm minimal external HBM tensor bytes (q,k,v,g bf16 + beta fp32 + o bf16; grads)."""
    fwd_bytes = float(T * H) * (4 * 2 * K + 4 + 2 * V)   # 1284 B/th
    bwd_bytes = float(T * H) * (9 * 2 * K + 8)           # 2312 B/th
    return fwd_bytes, bwd_bytes, fwd_bytes + bwd_bytes


@dataclass(frozen=True)
class KernelModel:
    short: str
    direction: str
    flops_per_th: float        # Executed MMAC FLOPs per (token * head), K=V=128, C=64
    bytes_per_th_l2n: float    # Logical interface R+W bytes per (token * head), l2norm=True
    bytes_per_th_nol2: float   # Logical interface R+W bytes per (token * head), l2norm=False
    role: str


# Updated for gfx946 fused kernels (b3e39b5 / W6_FINAL) + legacy gfx936/gfx938 kernels
KDA_HIP_KERNEL_MODELS: List[Tuple[str, KernelModel]] = [
    (r"g2_fwd_prep_a_kernel",
     KernelModel("fwd_prep_a", "fwd", 43008.0, 2836.0, 2316.0, "VALU/SFU + Fused PrepAB")),
    (r"g2_fwd_prep_b_kernel",
     KernelModel("fwd_prep_b", "fwd", 22528.0, 1732.0, 1732.0, "Memory/Issue (UT+WY)")),
    (r"g2_fwd_h_v8o4w?_kernel|g2_fwd_h_v8o_kernel",
     KernelModel("fwd_h_v8o4", "fwd", 122880.0, 1928.0, 1928.0, "Serial-Recurrence (MMAC+TA)")),
    (r"g2_l2n_apply",
     KernelModel("l2n_apply", "bwd", 0.0, 1032.0, 0.0, "Memory (L2Norm)")),
    (r"g2_gate_kernel",
     KernelModel("bwd_gate", "bwd", 0.0, 768.0, 768.0, "Memory + VALU/SFU")),
    (r"g2_wu_946_4cta_fg_kernel",
     KernelModel("bwd_wu_fg", "bwd", 65536.0, 3460.0, 3460.0, "HBM+TA Saturated (Fused Gate+WU)")),
    (r"g2_wu_946_4cta_kernel|g2_wu_kernel",
     KernelModel("bwd_wu", "bwd", 65536.0, 3204.0, 3204.0, "Memory (WY Recompute)")),
    (r"kda_gn_all",
     KernelModel("kda_gn_all", "bwd", 0.0, 32.0, 32.0, "Helper")),
    (r"g2_dav_aform_kernel",
     KernelModel("bwd_dav", "bwd", 32768.0, 1408.0, 1408.0, "HBM Saturated (dAqk+dV)")),
    (r"g2_dav_kernel",
     KernelModel("bwd_dav", "bwd", 32768.0, 1664.0, 1664.0, "Memory (dAqk+dV)")),
    (r"g2_dhu_v8b4w_kernel",
     KernelModel("bwd_dhu_w", "bwd", 98304.0, 1672.0, 1672.0, "Serial-Recurrence Wide (MMAC+TA)")),
    (r"g2_dhu_v8b4_n16_kernel",
     KernelModel("bwd_dhu_n16", "bwd", 98304.0, 2056.0, 2056.0, "Serial-Recurrence N16 (MMAC+TA)")),
    (r"g2_dhu_v8b",
     KernelModel("bwd_dhu", "bwd", 98304.0, 2056.0, 2056.0, "Serial-Recurrence (MMAC+TA)")),
    (r"p3_wy_s4a_946_kernel|p3_wy_s4a_kernel",
     KernelModel("bwd_wy_s4a", "bwd", 98304.0, 2192.0, 2192.0, "Mixed (MMAC+Mem+LDS)")),
    (r"p3_wy_s4b_946_w8_kernel",
     KernelModel("bwd_wy_s4b_w8", "bwd", 122880.0, 3640.0, 3640.0, "Fused DQ+DK (128KB LDS, 8-wave)")),
    (r"p3_wy_s4b_946_kernel|p3_wy_s4b_kernel",
     KernelModel("bwd_wy_s4b", "bwd", 122880.0, 4632.0, 4504.0, "Memory/Issue (WY+Intra VJP)")),
    (r"g2_bwd_tail_reduce",
     KernelModel("bwd_tail_reduce", "bwd", 0.0, 8.0, 8.0, "Helper (Reduce)")),
    (r"g2_bwd_tail_kernel",
     KernelModel("bwd_tail", "bwd", 0.0, 2060.0, 1024.0, "HBM+TA+VALU Saturated")),
    (r"g2_kda_tables",
     KernelModel("kda_tables", "fwd", 0.0, 0.0, 0.0, "Helper (Varlen Table)")),
]

FLA_KERNEL_MODELS: List[Tuple[str, KernelModel]] = [
    (r"l2norm_fwd_kernel", KernelModel("l2norm_fwd", "fwd", 0.0, 470.0, 0.0, "Memory (L2Norm)")),
    (r"kda_gate_chunk_cumsum", KernelModel("gate_cumsum", "fwd", 0.0, 717.0, 717.0, "Memory + VALU/SFU")),
    (r"chunk_kda_fwd_kernel_intra_sub_chunk", KernelModel("fwd_intra_sub", "fwd", 16384.0, 1119.0, 1119.0, "Mixed (Sub-Chunk Gram)")),
    (r"chunk_kda_fwd_kernel_inter_solve_fused", KernelModel("fwd_inter_solve", "fwd", 26624.0, 1228.0, 1228.0, "Mixed (UT+Inter Gram)")),
    (r"recompute_w_u_fwd_kda_kernel", KernelModel("recompute_wu", "fwd", 32768.0, 2150.0, 2150.0, "Memory/Mixed (WY)")),
    (r"chunk_gated_delta_rule_fwd_kernel_h", KernelModel("fwd_h", "fwd", 65536.0, 1670.0, 1670.0, "Serial-Recurrence")),
    (r"chunk_gla_fwd_kernel_o", KernelModel("fwd_o", "fwd", 49152.0, 1907.0, 1907.0, "Mixed (Output)")),
    (r"chunk_kda_bwd_kernel_dAv", KernelModel("bwd_dAv", "bwd", 32768.0, 1111.0, 1111.0, "Memory (dAqk+dV)")),
    (r"chunk_gated_delta_rule_bwd_kernel_dhu", KernelModel("bwd_dhu", "bwd", 98304.0, 2026.0, 2026.0, "Serial-Recurrence")),
    (r"chunk_kda_bwd_kernel_wy_dqkg_fused|^kernel_kernel$", KernelModel("bwd_wy_dqkg", "bwd", 163840.0, 5291.0, 5291.0, "Mixed (WY+dqkg)")),
    (r"chunk_kda_bwd_kernel_intra", KernelModel("bwd_intra", "bwd", 65536.0, 4604.0, 4604.0, "Mixed (Intra VJP)")),
    (r"chunk_local_cumsum", KernelModel("bwd_cumsum", "bwd", 0.0, 979.0, 979.0, "Memory (Reverse Cumsum)")),
    (r"kda_gate_bwd", KernelModel("bwd_gate", "bwd", 0.0, 1242.0, 1242.0, "Memory + VALU/SFU")),
    (r"l2norm_bwd_kernel", KernelModel("l2norm_bwd", "bwd", 0.0, 1003.0, 0.0, "Memory (L2Norm Bwd)")),
    (r"reduce_kernel", KernelModel("torch_reduce", "bwd", 0.0, 0.0, 0.0, "Helper (Param Grad Reduce)")),
    (r"elementwise_kernel|CatArray|FillFunctor|Memset", KernelModel("torch_elem_misc", "bwd", 0.0, 0.0, 0.0, "Helper (Torch Elem/Copy)")),
]


def match_kernel_model(raw_name: str, impl: str) -> Optional[KernelModel]:
    table = KDA_HIP_KERNEL_MODELS if impl in ("flash_train", "standalone_so") else FLA_KERNEL_MODELS
    for rx, km in table:
        if re.search(rx, raw_name):
            return km
    return None


def short_kernel_name(raw_name: str) -> str:
    s = raw_name.replace("void ", "")
    s = re.sub(r"<.*", "", s)
    s = re.sub(r"\(.*", "", s)
    s = s.split("::")[-1].strip()
    return s[:48]


# ---------------------------------------------------------------------------
# 3. Deterministic Input Setup & Standalone C ABI
# ---------------------------------------------------------------------------
def make_inputs(T: int, H: int, *, l2norm: bool, seed: int = 2026, device: str = "cuda"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen)
    q0 = r(1, T, H, 128) * 0.3
    k0 = r(1, T, H, 128) * 0.3
    if not l2norm:
        q0 = F.normalize(q0, dim=-1)
        k0 = F.normalize(k0, dim=-1)
    q = q0.bfloat16().to(device)
    k = k0.bfloat16().to(device)
    v = (r(1, T, H, 128) * 0.3).bfloat16().to(device)
    g = (r(1, T, H, 128) * 0.3).bfloat16().to(device)
    beta = r(1, T, H).sigmoid().to(device)
    a_log = torch.log(1.0 + 15.0 * torch.rand(H, generator=gen)).to(device)
    dt_bias = (r(H * 128) * 0.1).to(device)
    d_o = (r(1, T, H, 128) * 0.3).bfloat16().to(device)
    return q, k, v, g, beta, a_log, dt_bias, d_o


def parse_shapes(spec: str) -> List[Tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        t_s, h_s = tok.lower().replace("/", "x").split("x")
        out.append((int(t_s), int(h_s)))
    return out


class _KdaFwdCArgs(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_int64), ("H", ctypes.c_int64), ("N", ctypes.c_int64),
        ("has_cu", ctypes.c_int), ("l2norm", ctypes.c_int), ("gate_in_kernel", ctypes.c_int),
        ("scale", ctypes.c_float), ("lower_bound", ctypes.c_float),
        ("q", ctypes.c_void_p), ("k", ctypes.c_void_p), ("v", ctypes.c_void_p),
        ("g", ctypes.c_void_p), ("beta", ctypes.c_void_p), ("a_log", ctypes.c_void_p),
        ("dt_bias", ctypes.c_void_p), ("cu_seqlens", ctypes.c_void_p),
        ("o", ctypes.c_void_p), ("q_rstd", ctypes.c_void_p), ("k_rstd", ctypes.c_void_p),
        ("aqk", ctypes.c_void_p), ("akk", ctypes.c_void_p), ("qn", ctypes.c_void_p),
        ("kn", ctypes.c_void_p), ("saved_h", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p), ("stream", ctypes.c_void_p),
    ]


class _KdaBwdCArgs(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_int64), ("H", ctypes.c_int64), ("N", ctypes.c_int64),
        ("has_cu", ctypes.c_int), ("l2norm", ctypes.c_int), ("gate_in_kernel", ctypes.c_int),
        ("has_saved_h", ctypes.c_int), ("g_in_dqdk", ctypes.c_int),
        ("scale", ctypes.c_float), ("lower_bound", ctypes.c_float),
        ("d_o", ctypes.c_void_p), ("q", ctypes.c_void_p), ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p), ("g", ctypes.c_void_p), ("beta", ctypes.c_void_p),
        ("a_log", ctypes.c_void_p), ("dt_bias", ctypes.c_void_p), ("cu_seqlens", ctypes.c_void_p),
        ("q_rstd", ctypes.c_void_p), ("k_rstd", ctypes.c_void_p),
        ("aqk", ctypes.c_void_p), ("akk", ctypes.c_void_p), ("qn", ctypes.c_void_p),
        ("kn", ctypes.c_void_p), ("saved_h", ctypes.c_void_p),
        ("dq", ctypes.c_void_p), ("dk", ctypes.c_void_p), ("dv", ctypes.c_void_p),
        ("dg", ctypes.c_void_p), ("dbeta", ctypes.c_void_p),
        ("da_log", ctypes.c_void_p), ("ddt_bias", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p), ("stream", ctypes.c_void_p),
    ]


def _load_standalone_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.kda_last_error.restype = ctypes.c_char_p
    lib.kda_saved_h_elems.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    lib.kda_saved_h_elems.restype = ctypes.c_uint64
    lib.kda_fwd_ws_bytes.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.kda_fwd_ws_bytes.restype = ctypes.c_uint64
    lib.kda_bwd_ws_bytes.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.kda_bwd_ws_bytes.restype = ctypes.c_uint64
    lib.kda_forward.argtypes = [ctypes.POINTER(_KdaFwdCArgs)]
    lib.kda_forward.restype = ctypes.c_int
    lib.kda_backward.argtypes = [ctypes.POINTER(_KdaBwdCArgs)]
    lib.kda_backward.restype = ctypes.c_int
    return lib


def _ptr(t) -> int:
    return 0 if t is None else t.data_ptr()


def alloc_standalone_bundle(lib, T: int, H: int, *, l2norm: bool = True, save_h: bool = True, seed: int = 2026):
    """Allocate deterministic inputs/outputs/workspaces and return (fa, ba, keep_refs)."""
    q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(T, H, l2norm=l2norm, seed=seed)
    K = 128
    scale = 1.0 / math.sqrt(K)
    lower_bound = -5.0
    use_save_qkn = bool(l2norm)
    g_in_dqdk = 1 if use_save_qkn else 0
    stream = torch.cuda.current_stream().cuda_stream

    o = torch.empty_like(q)
    q_rstd = torch.empty((T, H), dtype=torch.float32, device="cuda") if l2norm else None
    k_rstd = torch.empty((T, H), dtype=torch.float32, device="cuda") if l2norm else None
    aqk = torch.empty((T, H, 64), dtype=torch.bfloat16, device="cuda")
    akk = torch.empty((T, H, 64), dtype=torch.bfloat16, device="cuda")
    qn = torch.empty_like(q) if use_save_qkn else None
    kn = torch.empty_like(k) if use_save_qkn else None
    saved_h = torch.empty(lib.kda_saved_h_elems(T, H, 1, 0), dtype=torch.bfloat16, device="cuda") if save_h else None
    fws = torch.empty(max(lib.kda_fwd_ws_bytes(T, H, 1, 0, int(l2norm), 1), 1), dtype=torch.uint8, device="cuda")
    bws = torch.empty(max(lib.kda_bwd_ws_bytes(T, H, 1, 0, int(l2norm), 1, int(save_h), g_in_dqdk), 1), dtype=torch.uint8, device="cuda")
    dqdk = torch.empty((2, T, H, K), dtype=torch.bfloat16, device="cuda")
    dq, dk = dqdk[0], dqdk[1]
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    dbeta = torch.empty((T, H), dtype=torch.float32, device="cuda")
    da_log = torch.empty((H,), dtype=torch.float32, device="cuda")
    ddt_bias = torch.empty((H * K,), dtype=torch.float32, device="cuda")

    fa = _KdaFwdCArgs(
        T=T, H=H, N=1, has_cu=0, l2norm=int(l2norm), gate_in_kernel=1,
        scale=scale, lower_bound=lower_bound,
        q=_ptr(q), k=_ptr(k), v=_ptr(v), g=_ptr(g), beta=_ptr(beta),
        a_log=_ptr(a_log), dt_bias=_ptr(dt_bias), cu_seqlens=0,
        o=_ptr(o), q_rstd=_ptr(q_rstd), k_rstd=_ptr(k_rstd), aqk=_ptr(aqk), akk=_ptr(akk),
        qn=_ptr(qn), kn=_ptr(kn), saved_h=_ptr(saved_h), workspace=_ptr(fws), stream=stream,
    )
    ba = _KdaBwdCArgs(
        T=T, H=H, N=1, has_cu=0, l2norm=int(l2norm), gate_in_kernel=1,
        has_saved_h=int(save_h), g_in_dqdk=g_in_dqdk,
        scale=scale, lower_bound=lower_bound,
        d_o=_ptr(d_o), q=_ptr(q), k=_ptr(k), v=_ptr(v), g=_ptr(g), beta=_ptr(beta),
        a_log=_ptr(a_log), dt_bias=_ptr(dt_bias), cu_seqlens=0,
        q_rstd=_ptr(q_rstd), k_rstd=_ptr(k_rstd), aqk=_ptr(aqk), akk=_ptr(akk),
        qn=_ptr(qn), kn=_ptr(kn), saved_h=_ptr(saved_h),
        dq=_ptr(dq), dk=_ptr(dk), dv=_ptr(dv), dg=_ptr(dg), dbeta=_ptr(dbeta),
        da_log=_ptr(da_log), ddt_bias=_ptr(ddt_bias), workspace=_ptr(bws), stream=stream,
    )
    keep = (q, k, v, g, beta, a_log, dt_bias, d_o, o, q_rstd, k_rstd, aqk, akk, qn, kn,
            saved_h, fws, bws, dqdk, dq, dk, dv, dg, dbeta, da_log, ddt_bias)
    return fa, ba, keep


def _measure_whole_op_hipevent(lib, fn, warmup: int, reps: int, rounds: int) -> float:
    for _ in range(warmup):
        rc = fn()
        if rc != 0:
            raise RuntimeError(f"kda kernel failed: {lib.kda_last_error().decode()}")
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    vals = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        e0.record()
        for _ in range(reps):
            assert fn() == 0
        e1.record()
        torch.cuda.synchronize()
        vals.append(e0.elapsed_time(e1) * 1e3 / reps)
    return statistics.median(vals)


def _measure_torch_fwd_bwd_hipevent(kda_fn, q, k, v, g, beta, a_log, dt_bias, d_o, *,
                                    impl: str, l2norm: bool, disable_recompute: Optional[bool],
                                    warmup: int, reps: int, rounds: int) -> Tuple[float, float]:
    """Measure pure GPU forward and backward time (us) using hipEvent/cudaEvent."""
    T = q.shape[1]
    cu_dtype = torch.int32 if impl == "flash_train" else torch.long
    cu = torch.tensor([0, T], dtype=cu_dtype, device="cuda")

    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias)]
    kw = dict(
        A_log=leaves[5],
        dt_bias=leaves[6],
        use_qk_l2norm_in_kernel=l2norm,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        cu_seqlens=cu,
    )
    if disable_recompute is not None:
        kw["disable_recompute"] = disable_recompute

    def zero():
        for t in leaves:
            t.grad = None

    def run_fwd():
        return kda_fn(leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], **kw)[0]

    for _ in range(warmup):
        zero()
        o = run_fwd()
        o.backward(d_o)
    torch.cuda.synchronize()

    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Forward pure GPU timing (no autograd retention)
    fwd_rounds = []
    with torch.no_grad():
        for _ in range(rounds):
            torch.cuda.synchronize()
            e0.record()
            for _ in range(reps):
                _ = run_fwd()
            e1.record()
            torch.cuda.synchronize()
            fwd_rounds.append(e0.elapsed_time(e1) * 1e3 / reps)
    fwd_us = statistics.median(fwd_rounds)

    # Backward pure GPU timing (fresh fwd outside timed window each rep)
    bwd_rounds = []
    for _ in range(rounds):
        rep_ms = []
        for _ in range(reps):
            zero()
            o = run_fwd()
            torch.cuda.synchronize()
            e0.record()
            o.backward(d_o)
            e1.record()
            torch.cuda.synchronize()
            rep_ms.append(e0.elapsed_time(e1))
        bwd_rounds.append(statistics.median(rep_ms) * 1e3)
    bwd_us = statistics.median(bwd_rounds)
    return fwd_us, bwd_us


def run_benchmark(args):
    hw = detect_hardware_spec(args.hw)
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "") or props.name
    is_946 = "gfx946" in arch
    save_h_max_h = args.save_h_max_h if args.save_h_max_h > 0 else (96 if is_946 else 64)

    standalone_lib = None
    kda_fn = None
    if args.impl == "standalone_so":
        if not args.so:
            raise ValueError("--so is required when --impl standalone_so")
        standalone_lib = _load_standalone_lib(args.so)
    elif args.impl == "flash_train":
        import flash_train.torch as ft
        kda_fn = ft.chunk_kda
    elif args.impl == "fla":
        from fla.ops.kda import chunk_kda as kda_fn

    pmc_detail = json.load(open(args.pmc_detail_json)) if args.pmc_detail_json else {}

    shapes = parse_shapes(args.shapes)
    print("=" * 144)
    print(f"KDA Audited Pure-Kernel MFU & MBU Benchmark (v2) | impl={args.impl} | hw={hw.display_name} ({props.name}, arch={arch})")
    print(f"Peaks: BF16={hw.peak_tflops_bf16:.2f} TF | Theo HBM={hw.peak_bw_gbs:.1f} GB/s | Attainable HBM={hw.attainable_bw_gbs:.1f} GB/s | Ridge(theo)={hw.ridge_point_theo:.1f} FLOP/B")
    print(f"Settings: l2norm={args.l2norm}, gate=True, save_h_max_h={save_h_max_h}, warmup={args.warmup}, reps={args.reps}, rounds={args.rounds}, seed={args.seed}")
    print("=" * 144)
    print(f"{'Shape':>9s} | {'Fwd ms':>7s} {'Bwd ms':>7s} {'Tot ms':>7s} | {'FwdTF(MFU)':>14s} {'BwdTF(MFU)':>14s} {'TotTF(MFU)':>14s} | {'MinIO GB/s(MBU)':>16s} | {'ActHBM GB/s(MBU/Att)':>22s}")
    print("-" * 144)

    all_rows = []
    for T, H in shapes:
        TH = T * H
        save_h = (H <= save_h_max_h) if args.disable_recompute is None else bool(args.disable_recompute)

        if args.impl == "standalone_so":
            fa, ba, keep = alloc_standalone_bundle(standalone_lib, T, H, l2norm=args.l2norm, save_h=save_h, seed=args.seed)
            for _ in range(args.warmup):
                assert standalone_lib.kda_forward(ctypes.byref(fa)) == 0
                assert standalone_lib.kda_backward(ctypes.byref(ba)) == 0
            torch.cuda.synchronize()
            fwd_us = _measure_whole_op_hipevent(standalone_lib, lambda: standalone_lib.kda_forward(ctypes.byref(fa)), 2, args.reps, args.rounds)
            assert standalone_lib.kda_forward(ctypes.byref(fa)) == 0
            torch.cuda.synchronize()
            bwd_us = _measure_whole_op_hipevent(standalone_lib, lambda: standalone_lib.kda_backward(ctypes.byref(ba)), 2, args.reps, args.rounds)
            del keep
            torch.cuda.empty_cache()
        else:
            q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(T, H, l2norm=args.l2norm, seed=args.seed)
            fwd_us, bwd_us = _measure_torch_fwd_bwd_hipevent(
                kda_fn, q, k, v, g, beta, a_log, dt_bias, d_o,
                impl=args.impl, l2norm=args.l2norm, disable_recompute=args.disable_recompute,
                warmup=args.warmup, reps=args.reps, rounds=args.rounds,
            )
            del q, k, v, g, beta, a_log, dt_bias, d_o
            torch.cuda.empty_cache()

        tot_us = fwd_us + bwd_us
        fwd_ms, bwd_ms, tot_ms = fwd_us / 1e3, bwd_us / 1e3, tot_us / 1e3
        fwd_fl, bwd_fl, tot_fl = kda_model_flops(T, H)
        fwd_tf = fwd_fl / (fwd_us * 1e-6) / 1e12
        bwd_tf = bwd_fl / (bwd_us * 1e-6) / 1e12
        tot_tf = tot_fl / (tot_us * 1e-6) / 1e12
        fwd_mfu = fwd_tf / hw.peak_tflops_bf16 * 100.0
        bwd_mfu = bwd_tf / hw.peak_tflops_bf16 * 100.0
        tot_mfu = tot_tf / hw.peak_tflops_bf16 * 100.0

        _, _, tri_fl = kda_strict_tri_flops(T, H)
        tot_mfu_tri = (tri_fl / (tot_us * 1e-6) / 1e12) / hw.peak_tflops_bf16 * 100.0

        fwd_min_b, bwd_min_b, tot_min_b = kda_min_io_bytes(T, H)
        min_io_gbs = tot_min_b / (tot_us * 1e-6) / 1e9
        min_io_mbu = min_io_gbs / hw.peak_bw_gbs * 100.0

        sh_key = f"{T}x{H}"
        kerns_out = []
        if sh_key in pmc_detail:
            pm = pmc_detail[sh_key]
            fwd_act_b = float(pm["fwd_bytes"])
            bwd_act_b = float(pm["bwd_bytes"])
            b_src = "pmc"
            for ke in pm.get("kernels", []):
                km = match_kernel_model(ke["raw_name"], args.impl)
                k_flops = (km.flops_per_th * TH) if km else 0.0
                kt_s = ke["time_us"] * 1e-6
                kb = float(ke["bytes"])
                k_tf = (k_flops / kt_s / 1e12) if kt_s > 0 else 0.0
                k_bw = (kb / kt_s / 1e9) if kt_s > 0 else 0.0
                kerns_out.append({
                    "direction": ke["direction"],
                    "short": km.short if km else short_kernel_name(ke["raw_name"]),
                    "raw_name": ke["raw_name"],
                    "time_us": round(ke["time_us"], 2),
                    "share_pct": round(ke["time_us"] / max(1e-9, pm["tot_us"]) * 100.0, 2),
                    "tflops": round(k_tf, 2),
                    "mfu_pct": round(k_tf / hw.peak_tflops_bf16 * 100.0, 2),
                    "rd_mb": round(ke["rd_bytes"] / 1e6, 2),
                    "wr_mb": round(ke["wr_bytes"] / 1e6, 2),
                    "hbm_mb": round(kb / 1e6, 2),
                    "bw_gbs": round(k_bw, 1),
                    "mbu_pct": round(k_bw / hw.peak_bw_gbs * 100.0, 2),
                    "mbu_att_pct": round(k_bw / hw.attainable_bw_gbs * 100.0, 2),
                    "role": km.role if km else "Other",
                })
        else:
            fwd_b_th = 2836.0 + 1928.0
            bwd_b_th = (3460.0 if save_h else 3204.0 + 768.0 + 1928.0) + 1408.0 + 1864.0 + 2192.0 + args.s4b_tail_b_th
            fwd_act_b = fwd_b_th * TH
            bwd_act_b = bwd_b_th * TH
            b_src = "logical_if"

        tot_act_b = fwd_act_b + bwd_act_b
        fwd_act_gbs = fwd_act_b / (fwd_us * 1e-6) / 1e9
        bwd_act_gbs = bwd_act_b / (bwd_us * 1e-6) / 1e9
        act_gbs = tot_act_b / (tot_us * 1e-6) / 1e9
        act_mbu = act_gbs / hw.peak_bw_gbs * 100.0
        act_mbu_att = act_gbs / hw.attainable_bw_gbs * 100.0

        tag = "" if b_src == "pmc" else "*"
        print(
            f"{f'{T}/{H}':>9s} | {fwd_ms:7.3f} {bwd_ms:7.3f} {tot_ms:7.3f} | "
            f"{f'{fwd_tf:.2f} ({fwd_mfu:.2f}%)':>14s} {f'{bwd_tf:.2f} ({bwd_mfu:.2f}%)':>14s} {f'{tot_tf:.2f} ({tot_mfu:.2f}%)':>14s} | "
            f"{f'{min_io_gbs:.1f} ({min_io_mbu:.1f}%)':>16s} | {f'{act_gbs:.1f} ({act_mbu:.1f}%/{act_mbu_att:.1f}%){tag}':>22s}"
        )
        all_rows.append({
            "T": T, "H": H, "save_h": save_h, "bytes_src": b_src,
            "fwd_ms": round(fwd_ms, 4), "bwd_ms": round(bwd_ms, 4), "tot_ms": round(tot_ms, 4),
            "fwd_tflops": round(fwd_tf, 3), "bwd_tflops": round(bwd_tf, 3), "tot_tflops": round(tot_tf, 3),
            "fwd_mfu_pct": round(fwd_mfu, 3), "bwd_mfu_pct": round(bwd_mfu, 3), "tot_mfu_pct": round(tot_mfu, 3),
            "tot_mfu_strict_tri_pct": round(tot_mfu_tri, 3),
            "min_io_gbs": round(min_io_gbs, 2), "min_io_mbu_pct": round(min_io_mbu, 2),
            "fwd_act_hbm_gb": round(fwd_act_b / 1e9, 3), "fwd_act_hbm_gbs": round(fwd_act_gbs, 2),
            "fwd_act_hbm_mbu_pct": round(fwd_act_gbs / hw.peak_bw_gbs * 100.0, 2),
            "bwd_act_hbm_gb": round(bwd_act_b / 1e9, 3), "bwd_act_hbm_gbs": round(bwd_act_gbs, 2),
            "bwd_act_hbm_mbu_pct": round(bwd_act_gbs / hw.peak_bw_gbs * 100.0, 2),
            "act_hbm_gb": round(tot_act_b / 1e9, 3), "act_hbm_gbs": round(act_gbs, 2),
            "act_hbm_mbu_pct": round(act_mbu, 2), "act_hbm_mbu_att_pct": round(act_mbu_att, 2),
            "kernels": kerns_out,
        })

    print("-" * 144)
    print("Note: ActHBM values without '*' use live hardware hipprof --pmc DRAM bytes; '*' uses logical interface bytes.")
    for row in all_rows:
        if not row["kernels"]:
            continue
        print(f"\n>>> Live PMC Per-Kernel Breakdown: {row['T']}/{row['H']} ({hw.display_name}) | "
              f"Fwd={row['fwd_ms']:.3f}ms ({row['fwd_tflops']:.2f} TF, {row['fwd_mfu_pct']:.2f}% MFU, {row['fwd_act_hbm_gbs']:.0f} GB/s, {row['fwd_act_hbm_mbu_pct']:.1f}% MBU) | "
              f"Bwd={row['bwd_ms']:.3f}ms ({row['bwd_tflops']:.2f} TF, {row['bwd_mfu_pct']:.2f}% MFU, {row['bwd_act_hbm_gbs']:.0f} GB/s, {row['bwd_act_hbm_mbu_pct']:.1f}% MBU)")
        print(f"{'Dir':>3s} {'Kernel':20s} | {'Time us':>8s} {'Share%':>6s} | {'TF':>6s} {'MFU%':>6s} | {'RD MB':>7s} {'WR MB':>7s} {'Tot MB':>7s} {'GB/s':>6s} {'MBU%':>6s} {'Att%':>6s} | Role")
        print("-" * 136)
        for k in row["kernels"]:
            print(f"{k['direction']:>3s} {k['short']:20s} | {k['time_us']:8.1f} {k['share_pct']:5.1f}% | "
                  f"{k['tflops']:6.2f} {k['mfu_pct']:5.2f}% | {k['rd_mb']:7.1f} {k['wr_mb']:7.1f} {k['hbm_mb']:7.1f} "
                  f"{k['bw_gbs']:6.0f} {k['mbu_pct']:5.1f}% {k['mbu_att_pct']:5.1f}% | {k['role']}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({
                "version": "v2_audited_20261221",
                "impl": args.impl, "device": props.name, "arch": arch,
                "hardware_spec": asdict(hw),
                "settings": vars(args),
                "rows": all_rows,
            }, f, indent=2)
        print(f"Saved JSON: {args.out_json}")


def main():
    p = argparse.ArgumentParser(description="Audited KDA Pure-Kernel MFU & MBU Benchmark (v2)")
    p.add_argument("--impl", choices=["flash_train", "standalone_so", "fla"], default="flash_train")
    p.add_argument("--so", default="", help="Path to standalone libkda*.so (required for --impl standalone_so)")
    p.add_argument("--hw", default="auto", help="Hardware spec override (auto, gfx946_96cu_0p8, gfx946_96cu_1p5, gfx938, gfx936, h20-3e)")
    p.add_argument(
        "--shapes",
        default="2048x8,4096x12,8192x12,8192x24,8192x48,8192x64,16384x12,16384x24,16384x32,16384x48,16384x64,16384x96,32768x12,32768x16,32768x32,32768x48,65536x8,65536x12",
    )
    p.add_argument("--l2norm", type=lambda x: x.lower() not in ("0", "false", "no"), default=True)
    p.add_argument("--disable-recompute", type=lambda x: x.lower() not in ("0", "false", "no"), default=None)
    p.add_argument("--save-h-max-h", type=int, default=0, help="0=auto (96 on gfx946, 64 elsewhere)")
    p.add_argument("--s4b-tail-b-th", type=float, default=6692.0, help="Logical bytes/th for s4b+tail when PMC not provided")
    p.add_argument("--pmc-detail-json", default="")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-json", default="")
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
