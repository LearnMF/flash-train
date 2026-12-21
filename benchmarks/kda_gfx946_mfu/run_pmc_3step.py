#!/usr/bin/env python3
"""Self-contained 3-step KDA Fwd+Bwd runner for `hipprof --pmc` steady-state profiling."""

import argparse
import ctypes
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kda_mfu_mbu_bench_v2 import _load_standalone_lib, alloc_standalone_bundle, make_inputs


def main():
    p = argparse.ArgumentParser(description="Run 3 warm Fwd+Bwd KDA steps for hipprof --pmc")
    p.add_argument("--impl", choices=["flash_train", "standalone_so"], default="flash_train")
    p.add_argument("--so", default="", help="Path to standalone libkda*.so when --impl standalone_so")
    p.add_argument("--T", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--save-h-max-h", type=int, default=96)
    p.add_argument("--l2norm", type=lambda x: x.lower() not in ("0", "false", "no"), default=True)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    save_h = args.H <= args.save_h_max_h
    if args.impl == "standalone_so":
        if not args.so:
            raise ValueError("--so is required for --impl standalone_so")
        lib = _load_standalone_lib(args.so)
        fa, ba, _keep = alloc_standalone_bundle(lib, args.T, args.H, l2norm=args.l2norm, save_h=save_h, seed=args.seed)
        for _ in range(args.steps):
            assert lib.kda_forward(ctypes.byref(fa)) == 0
            assert lib.kda_backward(ctypes.byref(ba)) == 0
            torch.cuda.synchronize()
    else:
        import flash_train.torch as ft
        q, k, v, g, beta, a_log, dt_bias, d_o = make_inputs(args.T, args.H, l2norm=args.l2norm, seed=args.seed)
        cu = torch.tensor([0, args.T], dtype=torch.int32, device="cuda")
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias)]
        kw = dict(
            A_log=leaves[5], dt_bias=leaves[6],
            use_qk_l2norm_in_kernel=args.l2norm,
            use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0,
            disable_recompute=save_h, cu_seqlens=cu,
        )
        for _ in range(args.steps):
            for t in leaves:
                t.grad = None
            o = ft.chunk_kda(leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], **kw)[0]
            o.backward(d_o)
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
