#!/usr/bin/env bash
# One-click KDA bring-up, correctness gate, TFLOPS/MFU benchmark, and hipprof trace capture for gfx946 (Shaobo).
#
# Usage:
#   bash examples/kda_gfx946_demo/run_gfx946_demo.sh
#
# Optional env vars:
#   ARCH=gfx946               Target arch to build (default: gfx946)
#   PEAK_TFLOPS=0             Manual BF16 peak TFLOPS for MFU (0 = auto from rocminfo/CU*SCLK*4096)
#   G2_946_CONSERVATIVE=0     Set 1 to disable gfx938-style opts (MLS/cvt_pk/swizzles) on gfx946 for bisect
#   G2_946_NO_MLS=0           Set 1 to disable MLS matrix_load_32x32_b16 on gfx946
#   SKIP_BUILD=0              Set 1 if wheel is already installed
#   SKIP_PYTEST=0             Set 1 to skip pytest
#   SKIP_HIPPROF=0            Set 1 to skip hipprof trace/PMC capture
#   SHAPES="2048x8,..."       Override benchmark shapes
#   PROFILE_SHAPES="8192x24 2048x8"   Shapes to capture with hipprof
#   HIP_VISIBLE_DEVICES=0     GPU index to use

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
if [ -f "${DTK_ROOT}/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${DTK_ROOT}/env.sh" >/dev/null 2>&1 || true
fi
[ -d /opt/hyhal/lib ] && export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/hyhal/lib64:${LD_LIBRARY_PATH:-}"

ARCH="${ARCH:-gfx946}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_PYTEST="${SKIP_PYTEST:-0}"
SKIP_HIPPROF="${SKIP_HIPPROF:-0}"
G2_946_CONSERVATIVE="${G2_946_CONSERVATIVE:-0}"
G2_946_NO_MLS="${G2_946_NO_MLS:-0}"
PEAK_TFLOPS="${PEAK_TFLOPS:-0}"
SHAPES="${SHAPES:-2048x8,4096x12,8192x12,8192x24,8192x48,8192x64,16384x12,16384x24,16384x48,32768x12}"
PROFILE_SHAPES="${PROFILE_SHAPES:-8192x24 2048x8}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/kda_${ARCH}_results_${TS}}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "KDA ${ARCH} Demo | Output dir: ${OUT_DIR}"
echo "============================================================"

# ---------------------------------------------------------------------------
# 1. Capture hardware & software environment
# ---------------------------------------------------------------------------
{
  echo "=== DATE ==="
  date
  echo "=== HOSTNAME ==="
  hostname
  echo "=== GIT ==="
  git rev-parse --short HEAD 2>/dev/null || echo "no-git"
  echo "=== HY-SMI ==="
  hy-smi 2>&1 || true
  echo "=== ROCMINFO (GPU agents) ==="
  rocminfo 2>&1 | grep -E "Name:|Marketing Name:|Compute Unit:|Max Clock Freq|Local Memory|Pool|gfx" | head -60 || true
  echo "=== PYTHON / TORCH ==="
  python3 -V 2>&1 || true
  python3 -c "import torch; p=torch.cuda.get_device_properties(0); print('torch', torch.__version__, 'hip', torch.version.hip, 'dev', p.name, 'CU', p.multi_processor_count, 'arch', getattr(p,'gcnArchName','?'))" 2>&1 || true
} > "${OUT_DIR}/env_info.txt"
cat "${OUT_DIR}/env_info.txt" | head -35

# Select HIP compiler (prefer AICC to match develop CI, fallback to dcc / clang++)
AICC_WRAPPER_DIR=""
if [ -z "${HIP_COMPILER:-}" ]; then
  if [ -x "${DTK_ROOT}/bin/aicc" ] || command -v aicc >/dev/null 2>&1; then
    AICC_EXE="${FTRAIN_AICC:-$(command -v aicc || echo "${DTK_ROOT}/bin/aicc")}"
    AICC_WRAPPER_DIR="$(mktemp -d)"
    printf '#!/bin/sh\nexec env -u HIP_CLANG_PATH "%s" "$@"\n' "${AICC_EXE}" > "${AICC_WRAPPER_DIR}/dcc"
    chmod +x "${AICC_WRAPPER_DIR}/dcc"
    ln -sf "${AICC_WRAPPER_DIR}/dcc" "${AICC_WRAPPER_DIR}/clang++"
    HIP_COMPILER="${AICC_WRAPPER_DIR}/dcc"
  elif [ -x "${DTK_ROOT}/llvm/bin/dcc" ]; then
    HIP_COMPILER="${DTK_ROOT}/llvm/bin/dcc"
  elif [ -x "${DTK_ROOT}/llvm/bin/clang++" ]; then
    HIP_COMPILER="${DTK_ROOT}/llvm/bin/clang++"
  else
    HIP_COMPILER="$(command -v hipcc || command -v clang++ || true)"
  fi
fi
echo "HIP_COMPILER=${HIP_COMPILER}" | tee -a "${OUT_DIR}/env_info.txt"
"${HIP_COMPILER}" --version 2>&1 | head -3 | tee -a "${OUT_DIR}/env_info.txt" || true

# ---------------------------------------------------------------------------
# 2. Quick compiler builtin probe on target ARCH (MLS 7-arg vs 8-arg, MMAC)
# ---------------------------------------------------------------------------
EXTRA_HIP_FLAGS=""
EXTRA_CXX_FLAGS=""
if [ "${G2_946_CONSERVATIVE}" = "1" ]; then
  EXTRA_HIP_FLAGS="${EXTRA_HIP_FLAGS} -DG2_946_CONSERVATIVE=1"
  EXTRA_CXX_FLAGS="${EXTRA_CXX_FLAGS} -DG2_946_CONSERVATIVE=1"
fi
if [ "${G2_946_NO_MLS}" = "1" ]; then
  EXTRA_HIP_FLAGS="${EXTRA_HIP_FLAGS} -DG2_946_NO_MLS=1"
fi

if [ "${SKIP_BUILD}" != "1" ] && [ "${ARCH}" = "gfx946" ]; then
  echo ""
  echo "[Probe] Checking gfx946 builtins with ${HIP_COMPILER}..."
  PROBE_DIR="$(mktemp -d)"
  trap 'rm -rf "${PROBE_DIR}" ${AICC_WRAPPER_DIR:+"${AICC_WRAPPER_DIR}"}' EXIT

  cat > "${PROBE_DIR}/probe_mmac.hip" <<'EOF'
#include <hip/hip_runtime.h>
typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
__global__ void k(v4f* out) {
  v4s a = {0,0,0,0}, b = {0,0,0,0};
  v4f c = {0,0,0,0};
  c = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
  c = __builtin_hcu_mmac_16x16x4_f32_vstep_lts(1.f, 1.f, c, 0, false);
  *out = c;
}
EOF
  if "${HIP_COMPILER}" -x hip --offload-arch="${ARCH}" --cuda-device-only -O2 -c "${PROBE_DIR}/probe_mmac.hip" -o "${PROBE_DIR}/probe_mmac.o" >"${OUT_DIR}/probe_mmac.log" 2>&1; then
    echo "[Probe] MMAC builtins (16x16x16_bf16_lit_lts + 16x16x4_f32_vstep_lts): OK"
  else
    echo "[Probe] WARNING: MMAC probe failed (see ${OUT_DIR}/probe_mmac.log); continuing anyway."
    tail -10 "${OUT_DIR}/probe_mmac.log"
  fi

  if [ "${G2_946_CONSERVATIVE}" != "1" ] && [ "${G2_946_NO_MLS}" != "1" ]; then
    cat > "${PROBE_DIR}/probe_mls7.hip" <<'EOF'
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((ext_vector_type(4)));
__global__ void k(const short* g) {
  __shared__ short s[1024];
  v4i r = {0,0,32,0};
  __builtin_hcu_matrix_load_32x32_b16(r, (__attribute__((address_space(3))) short*)s, 0, 0, 0, 0, 0);
}
EOF
    cat > "${PROBE_DIR}/probe_mls8.hip" <<'EOF'
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((ext_vector_type(4)));
__global__ void k(const short* g) {
  __shared__ short s[1024];
  v4i r = {0,0,32,0};
  __builtin_hcu_matrix_load_32x32_b16(r, (__attribute__((address_space(3))) short*)s, 0, 0, 0, 0, 0, 0);
}
EOF
    if "${HIP_COMPILER}" -x hip --offload-arch="${ARCH}" --cuda-device-only -O2 -c "${PROBE_DIR}/probe_mls7.hip" -o "${PROBE_DIR}/mls7.o" >/dev/null 2>&1; then
      echo "[Probe] MLS matrix_load_32x32_b16: 7-arg form OK"
    elif "${HIP_COMPILER}" -x hip --offload-arch="${ARCH}" --cuda-device-only -O2 -c "${PROBE_DIR}/probe_mls8.hip" -o "${PROBE_DIR}/mls8.o" >/dev/null 2>&1; then
      echo "[Probe] MLS matrix_load_32x32_b16: 8-arg (bps) form OK -> adding -DG2_MLS_HAS_BPS=1"
      EXTRA_HIP_FLAGS="${EXTRA_HIP_FLAGS} -DG2_MLS_HAS_BPS=1"
    else
      echo "[Probe] MLS matrix_load_32x32_b16 probe failed -> falling back to -DG2_946_NO_MLS=1"
      EXTRA_HIP_FLAGS="${EXTRA_HIP_FLAGS} -DG2_946_NO_MLS=1"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 3. Build & install wheel for ARCH (KDA + GEMM; skips gdn/gfx938 when ARCH=gfx946)
# ---------------------------------------------------------------------------
if [ "${SKIP_BUILD}" != "1" ]; then
  echo ""
  echo "[Build] Building flash-train wheel for ARCH=${ARCH}..."
  echo "        EXTRA_HIP_FLAGS='${EXTRA_HIP_FLAGS}' EXTRA_CXX_FLAGS='${EXTRA_CXX_FLAGS}'"
  WHEEL_DIR="${OUT_DIR}/wheel"
  mkdir -p "${WHEEL_DIR}"

  PYBIND11_DIR="$(python3 -m pybind11 --cmakedir 2>/dev/null || true)"
  TORCH_DIR="$(python3 -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "share/cmake/Torch")')"

  CMAKE_ARGS=(
    --config-settings="cmake.define.FTRAIN_HYGON_HIP_ARCHS=${ARCH}"
    --config-settings="cmake.define.CMAKE_HIP_COMPILER=${HIP_COMPILER}"
    --config-settings="cmake.define.Torch_DIR=${TORCH_DIR}"
    --config-settings="cmake.define.FTRAIN_BUILD_TESTS=OFF"
    --config-settings="cmake.define.FTRAIN_BUILD_GDN=OFF"
  )
  [ -n "${PYBIND11_DIR}" ] && CMAKE_ARGS+=(--config-settings="cmake.define.pybind11_DIR=${PYBIND11_DIR}")
  [ -n "${EXTRA_HIP_FLAGS}" ] && CMAKE_ARGS+=(--config-settings="cmake.define.CMAKE_HIP_FLAGS=${EXTRA_HIP_FLAGS}")
  [ -n "${EXTRA_CXX_FLAGS}" ] && CMAKE_ARGS+=(--config-settings="cmake.define.CMAKE_CXX_FLAGS=${EXTRA_CXX_FLAGS}")

  export PYTORCH_ROCM_ARCH="${ARCH}"
  rm -rf build
  BUILD_ENV=()
  [ -n "${AICC_WRAPPER_DIR}" ] && BUILD_ENV+=(HIP_CLANG_PATH="${AICC_WRAPPER_DIR}")
  if ! env "${BUILD_ENV[@]}" python3 -m pip wheel . --no-deps --no-build-isolation -w "${WHEEL_DIR}" "${CMAKE_ARGS[@]}" > "${OUT_DIR}/build.log" 2>&1; then
    echo "[Build] FAILED! Last 40 lines of ${OUT_DIR}/build.log:"
    tail -40 "${OUT_DIR}/build.log"
    echo "[Build] Hint: retry with G2_946_CONSERVATIVE=1 bash $0"
    exit 1
  fi
  echo "[Build] Wheel built successfully:"
  ls -lh "${WHEEL_DIR}"/*.whl
  python3 -m pip install --no-deps --force-reinstall "${WHEEL_DIR}"/*.whl >> "${OUT_DIR}/build.log" 2>&1
fi

python3 -c "import flash_train.torch as ft; print('Installed:', ft.__file__, ft.chunk_kda)"

# ---------------------------------------------------------------------------
# 4. Correctness Gate (FP64 reference + determinism + pytest)
# ---------------------------------------------------------------------------
echo ""
echo "[Verify] Running KDA FP64 numerical verification & determinism gate..."
python3 "${SCRIPT_DIR}/kda_gfx946_eval.py" \
  --mode verify --full-verify \
  --out-json "${OUT_DIR}/verify.json" 2>&1 | tee "${OUT_DIR}/verify.log"
VERIFY_RC=${PIPESTATUS[0]}
if [ "${VERIFY_RC}" -ne 0 ]; then
  echo "[Verify] FAILED (rc=${VERIFY_RC})! Check ${OUT_DIR}/verify.log."
  echo "         Tip: retry with G2_946_CONSERVATIVE=1 to isolate gfx938-style optimizations."
  exit "${VERIFY_RC}"
fi

if [ "${SKIP_PYTEST}" != "1" ]; then
  echo ""
  echo "[Pytest] Running tests/python/torch_kda_test.py..."
  python3 -m pytest -q tests/python/torch_kda_test.py 2>&1 | tee "${OUT_DIR}/pytest.log" || true
fi

# ---------------------------------------------------------------------------
# 5. Performance Benchmark (Fwd / Bwd / Total ms, TFLOPS, MFU, Effective IO GB/s)
# ---------------------------------------------------------------------------
echo ""
echo "[Bench] Running performance + TFLOPS + MFU benchmark (l2norm=True)..."
python3 "${SCRIPT_DIR}/kda_gfx946_eval.py" \
  --mode bench \
  --shapes "${SHAPES}" \
  --peak-tflops "${PEAK_TFLOPS}" \
  --measure-gemm-peak \
  --l2norm true \
  --out-json "${OUT_DIR}/bench_l2n1.json" 2>&1 | tee "${OUT_DIR}/bench_l2n1.log"

echo ""
echo "[Bench] Running Megatron K3 mode (l2norm=False)..."
python3 "${SCRIPT_DIR}/kda_gfx946_eval.py" \
  --mode bench \
  --shapes "${SHAPES}" \
  --peak-tflops "${PEAK_TFLOPS}" \
  --l2norm false \
  --out-json "${OUT_DIR}/bench_l2n0.json" 2>&1 | tee "${OUT_DIR}/bench_l2n0.log"

# ---------------------------------------------------------------------------
# 6. hipprof Trace & PMC Capture (for kernel-level bottleneck analysis)
# ---------------------------------------------------------------------------
if [ "${SKIP_HIPPROF}" != "1" ] && command -v hipprof >/dev/null 2>&1; then
  echo ""
  echo "[hipprof] Capturing traces and PMC counters for shapes: ${PROFILE_SHAPES}"
  PMC_FILE="${OUT_DIR}/pmc_kda.txt"
  cat > "${PMC_FILE}" <<'EOF'
pmc : SQ_WAVES SQ_INSTS_VALU SQ_INSTS_LDS SQ_LDS_BANK_CONFLICT SQ_WAIT_INST_LDS SQ_WAIT_INST_VM
EOF
  for shp in ${PROFILE_SHAPES}; do
    tag="${shp//x/_}"
    TRACE_DIR="${OUT_DIR}/hipprof_trace_${tag}"
    PMC_DIR="${OUT_DIR}/hipprof_pmc_${tag}"
    mkdir -p "${TRACE_DIR}" "${PMC_DIR}"
    echo "  -> hip-trace ${shp} -> ${TRACE_DIR}"
    hipprof --hip-trace -d "${TRACE_DIR}" \
      python3 "${SCRIPT_DIR}/kda_gfx946_eval.py" --mode profile --shapes "${shp}" --warmup 2 --reps 3 \
      > "${TRACE_DIR}/run.log" 2>&1 || echo "     (hip-trace failed, see ${TRACE_DIR}/run.log)"

    echo "  -> pmc ${shp} -> ${PMC_DIR}"
    hipprof --pmc -i "${PMC_FILE}" -d "${PMC_DIR}" \
      python3 "${SCRIPT_DIR}/kda_gfx946_eval.py" --mode profile --shapes "${shp}" --warmup 1 --reps 1 \
      > "${PMC_DIR}/run.log" 2>&1 || echo "     (pmc failed — counter names may differ on ${ARCH}, see ${PMC_DIR}/run.log)"
  done
else
  echo ""
  echo "[hipprof] Skipped (SKIP_HIPPROF=${SKIP_HIPPROF} or hipprof not in PATH)."
fi

echo ""
echo "============================================================"
echo "ALL DONE! Results saved under: ${OUT_DIR}"
echo "Pack and send back with:"
echo "  tar -czf kda_${ARCH}_results_${TS}.tar.gz -C \"$(dirname "${OUT_DIR}")\" \"$(basename "${OUT_DIR}")\""
echo "============================================================"
