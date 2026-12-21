#!/usr/bin/env python3
"""Parse `hipprof --pmc` EA counter CSVs into steady-state per-kernel DRAM byte JSON.

Exact gfx946 EA DRAM accounting (verified against 512 MiB copy microbenchmarks):
  RD bytes = TCC_EA_RDREQ_sum * 256
  WR bytes = 64 * TCC_EA_WRREQ_64B_sum + 32 * max(0, TCC_EA_WRREQ_sum - TCC_EA_WRREQ_64B_sum)
"""

import argparse
import csv
import json
import os


def main():
    p = argparse.ArgumentParser(description="Parse hipprof --pmc EA CSVs into pmc_detail.json")
    p.add_argument("--out", required=True, help="Output JSON file path")
    p.add_argument("csvs", nargs="+", help="Input hipprof --pmc CSV files (named like <T>x<H>_ea.csv.csv)")
    args = p.parse_args()

    out = {}
    for path in sorted(args.csvs):
        base = os.path.basename(path).split("_ea")[0]
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        starts = [i for i, r in enumerate(rows) if "fwd_prep_a" in r["KernelName"]]
        if not starts:
            raise RuntimeError(f"No fwd_prep_a kernel found in {path}")
        step = rows[starts[-1]:]
        kerns = []
        fwd_b = bwd_b = fwd_us = bwd_us = 0.0
        for r in step:
            nm = r["KernelName"]
            rd = float(r["TCC_EA_RDREQ_sum"]) * 256.0
            wr64 = float(r["TCC_EA_WRREQ_64B_sum"])
            wr = float(r["TCC_EA_WRREQ_sum"])
            wrb = 64.0 * wr64 + 32.0 * max(0.0, wr - wr64)
            totb = rd + wrb
            tus = (float(r["EndNs"]) - float(r["BeginNs"])) / 1e3
            is_fwd = ("fwd_prep" in nm) or ("fwd_h" in nm)
            direction = "fwd" if is_fwd else "bwd"
            if is_fwd:
                fwd_b += totb
                fwd_us += tus
            else:
                bwd_b += totb
                bwd_us += tus
            hit = float(r["TCC_HIT_sum"])
            miss = float(r["TCC_MISS_sum"])
            kerns.append({
                "direction": direction,
                "raw_name": nm,
                "time_us": tus,
                "rd_bytes": rd,
                "wr_bytes": wrb,
                "bytes": totb,
                "l2_hit_pct": round(hit / max(1.0, hit + miss) * 100.0, 2),
            })
        out[base] = {
            "fwd_bytes": fwd_b,
            "bwd_bytes": bwd_b,
            "tot_bytes": fwd_b + bwd_b,
            "fwd_us": fwd_us,
            "bwd_us": bwd_us,
            "tot_us": fwd_us + bwd_us,
            "kernels": kerns,
        }
        tot_us = fwd_us + bwd_us
        print(
            f"[PMC {base}] nkerns={len(kerns)} "
            f"F={fwd_us/1e3:.3f}ms ({fwd_b/1e9:.3f}GB, {fwd_b/(fwd_us*1e3):.0f}GB/s) "
            f"B={bwd_us/1e3:.3f}ms ({bwd_b/1e9:.3f}GB, {bwd_b/(bwd_us*1e3):.0f}GB/s) "
            f"T={tot_us/1e3:.3f}ms ({(fwd_b+bwd_b)/1e9:.3f}GB, {(fwd_b+bwd_b)/(tot_us*1e3):.0f}GB/s)"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
