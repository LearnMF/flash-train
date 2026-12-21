#!/usr/bin/env bash
# One-click gfx946 KDA MFU & MBU benchmark + live hipprof --pmc EA byte accounting.
#
# Usage:
#   # Against installed flash_train wheel:
#   bash benchmarks/kda_gfx946_mfu/run_gfx946_mfu_mbu.sh
#
#   # Against standalone compiled libkda*.so:
#   IMPL=standalone_so SO=/path/to/libkda_W6_FINAL_3arch.so \
#     bash benchmarks/kda_gfx946_mfu/run_gfx946_mfu_mbu.sh
#
# Optional env vars:
#   HW=gfx946_96cu_0p8|gfx946_96cu_1p5|auto   (default: auto)
#   ANCHOR_SHAPES="8192x64 16384x48 16384x32 65536x12"
#   SHAPES="2048x8,4096x12,...,65536x12"
#   OUT_DIR="./mfu_mbu_out_$(date +%Y%m%d_%H%M%S)"
#   SKIP_PMC=0|1                              (default: 0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMPL="${IMPL:-flash_train}"
SO="${SO:-}"
HW="${HW:-auto}"
ANCHOR_SHAPES="${ANCHOR_SHAPES:-8192x64 16384x48 16384x32 65536x12}"
SHAPES="${SHAPES:-2048x8,4096x12,8192x12,8192x24,8192x48,8192x64,16384x12,16384x24,16384x32,16384x48,16384x64,16384x96,32768x12,32768x16,32768x32,32768x48,65536x8,65536x12}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/out_$(date +%Y%m%d_%H%M%S)}"
SKIP_PMC="${SKIP_PMC:-0}"

mkdir -p "$OUT_DIR/pmc"

EXTRA_ARGS=(--impl "$IMPL")
if [[ "$IMPL" == "standalone_so" ]]; then
  if [[ -z "$SO" ]]; then
    echo "ERROR: SO=/path/to/libkda.so is required when IMPL=standalone_so" >&2
    exit 1
  fi
  EXTRA_ARGS+=(--so "$SO")
fi

PMC_JSON=""
if [[ "$SKIP_PMC" != "1" ]]; then
  for sh in $ANCHOR_SHAPES; do
    T="${sh%x*}"
    H="${sh#*x}"
    echo "=== [hipprof --pmc] ${T}x${H} ==="
    hipprof --pmc -i "$SCRIPT_DIR/pmc_g_ea.txt" \
      -o "$OUT_DIR/pmc/${T}x${H}_ea.csv" \
      python3 "$SCRIPT_DIR/run_pmc_3step.py" "${EXTRA_ARGS[@]}" --T "$T" --H "$H"
  done
  PMC_JSON="$OUT_DIR/pmc_detail.json"
  python3 "$SCRIPT_DIR/parse_pmc_ea.py" --out "$PMC_JSON" "$OUT_DIR"/pmc/*_ea*.csv
fi

BENCH_ARGS=(
  "${EXTRA_ARGS[@]}"
  --hw "$HW"
  --shapes "$SHAPES"
  --out-json "$OUT_DIR/mfu_mbu.json"
)
if [[ -n "$PMC_JSON" ]]; then
  BENCH_ARGS+=(--pmc-detail-json "$PMC_JSON")
fi

python3 "$SCRIPT_DIR/kda_mfu_mbu_bench_v2.py" "${BENCH_ARGS[@]}"
