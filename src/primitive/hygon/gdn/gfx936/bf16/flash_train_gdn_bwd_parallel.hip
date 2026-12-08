// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Chunk-parallel stages of the large-shape GDN backward (chunk = 64, FLA layouts).
//   B1 dv_local: dv_l[s] = sum_{t>=s} scale 2^(gc_t-gc_s) (q_t.k_s) do_t   (within a chunk)
//
// One block per (chunk, b*hv), hv fastest in the 1-D grid, 4 waves.  Wave w owns the rows
// s = 16w..16w+15.  P^T[s][t] = k_s . q_t is computed with bf16 mmac (k from global in
// registers, q tile shared through LDS); the D layout hands a lane the columns
// t = 16ts + hq + 4i, so gate + causal mask are applied in registers and the result is
// used directly as the A operand of P^T.do.  The contraction therefore runs over that
// permuted t order and do^T is staged in LDS with the same permutation.
// All global traffic is 16-byte vectors; every load is issued before the first wait.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../common/flash_train_gdn_bwd.h"
#include "../common/gdn_chunk_mmac.h"

namespace {

using gdn_mmac::f2bf;
using gdn_mmac::u16x4;
using gdn_mmac::v4f;
using gdn_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;
constexpr int kThreads = 256;

__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
template<typename T>
__device__ __forceinline__ T* dga_b(T* base, uint32_t byte_off) {
    using C = typename std::conditional<std::is_const<T>::value, const char*, char*>::type;
    return reinterpret_cast<T*>(reinterpret_cast<C>(base) + byte_off);
}
// 0-conflict across 16-lane sDT write (v=8*lane+r, pt=const) AND 16-lane MMAC b64 read (v=tv*16+fl, pt=ts*16+hq*4)
__device__ __forceinline__ int swz64_dv(int v, int pt) {
    return v * kC + (pt ^ (((v & 15) ^ (v >> 4)) << 2));
}
__device__ __forceinline__ v4f mmac(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }

template<int K, int V>
__global__ __launch_bounds__(kThreads) void gdn_bwd_dv_local_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ dout,
    const float* __restrict__ gc, const float* __restrict__ q_rstd, const float* __restrict__ k_rstd,
    uint16_t* __restrict__ dv, int S, int H, int HV, float scale) {
    constexpr int KS  = K + 4;   // sQ row stride (bf16)
    constexpr int OS  = V + 8;   // output staging stride (16B rows)
    constexpr int QSZ = kC * KS, DSZ = V * kC, OSZ = kC * OS;
    constexpr int BUF = (QSZ > DSZ ? (QSZ > OSZ ? QSZ : OSZ) : (DSZ > OSZ ? DSZ : OSZ));
    // One region, three lifetimes: q tile -> do^T -> output staging.
    __shared__ __align__(16) unsigned short sBuf[BUF];
    __shared__ float sGc[kC], sQr[kC], sKr[kC];
    unsigned short* const sQ  = sBuf;
    unsigned short* const sDT = sBuf;
    unsigned short* const sO  = sBuf;

    constexpr int KT16 = K / 16, VT16 = V / 16;
    constexpr int QPER = K / 8, NQ = kC * QPER / kThreads;  // q tile: 16B items
    constexpr int DPER = V / 8, ND = kC * DPER / kThreads;  // do tile: 16B items
    constexpr int NKC = K / 32;                             // 16B k loads per lane
    static_assert(kC * QPER % kThreads == 0 && kC * DPER % kThreads == 0, "tile mapping");
    static_assert(KT16 == 2 * NKC, "k chunks cover K");

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo = lane & 15, hq = lane >> 4;
    const int NT  = S / kC;
    int id        = blockIdx.x;
    const int hv  = id % HV;
    id           /= HV;
    const int n = id % NT, b = id / NT;
    const int hk            = hv / (HV / H);
    const std::size_t row0  = static_cast<std::size_t>(b) * S + n * kC;
    const std::size_t qkRow = static_cast<std::size_t>(H) * K;
    const std::size_t dRow  = static_cast<std::size_t>(HV) * V;
    const uint16_t* const qB = q + row0 * qkRow + static_cast<std::size_t>(hk) * K;
    const uint16_t* const kB = k + row0 * qkRow + static_cast<std::size_t>(hk) * K;
    const uint16_t* const dB = dout + row0 * dRow + static_cast<std::size_t>(hv) * V;
    const uint32_t qkRow_b   = static_cast<uint32_t>(qkRow * 2);
    const uint32_t dRow_b    = static_cast<uint32_t>(dRow * 2);
    const int tm = wave, tr = tm * 16 + lo;  // this lane's k row (= s)

    // ---- every global load is issued before the first wait (saddr 32b offsets) ----
    u16x8 xq[NQ], xd[ND], xk[NKC];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int e = tid + i * kThreads;
        xq[i]       = *reinterpret_cast<const u16x8*>(dga_b(qB, static_cast<uint32_t>(e / QPER) * qkRow_b + static_cast<uint32_t>((e % QPER) * 16)));
    }
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        const int e = tid + i * kThreads;
        xd[i]       = *reinterpret_cast<const u16x8*>(dga_b(dB, static_cast<uint32_t>(e / DPER) * dRow_b + static_cast<uint32_t>((e % DPER) * 16)));
    }
    const uint32_t k_off0 = static_cast<uint32_t>(tr) * qkRow_b + static_cast<uint32_t>(hq * 16);
#pragma unroll
    for (int c = 0; c < NKC; ++c) xk[c] = *reinterpret_cast<const u16x8*>(dga_b(kB, k_off0 + static_cast<uint32_t>(c * 64)));
    // Wave-split prologue scalar loads (1 global_load_dword per wave)
    const float gcv = (wave == 0) ? gc[(row0 + lane) * HV + hv] : 0.f;
    const float qrv = (wave == 1 && q_rstd) ? q_rstd[(row0 + lane) * H + hk] : 1.f;
    const float krv = (wave == 2 && k_rstd) ? k_rstd[(row0 + lane) * H + hk] : 1.f;

    // ---- stage q tile (LDS rows K+4: 8B stores, conflict-free fragment reads) ----
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int e = tid + i * kThreads, t = e / QPER, c = (e % QPER) * 8;
        *reinterpret_cast<u16x4*>(sQ + t * KS + c)     = u16x4{xq[i][0], xq[i][1], xq[i][2], xq[i][3]};
        *reinterpret_cast<u16x4*>(sQ + t * KS + c + 4) = u16x4{xq[i][4], xq[i][5], xq[i][6], xq[i][7]};
    }
    if (wave == 0) sGc[lane] = gcv;
    if (wave == 1) sQr[lane] = qrv;
    if (wave == 2) sKr[lane] = krv;
    lds_barrier();  // xd global loads keep overlapping with P^T = k q^T!

    // ---- P^T[s][t] = k_s . q_t for the t tiles ts >= tm ----
    v4f pacc[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        pacc[ts] = v4f{0.f, 0.f, 0.f, 0.f};
        if (ts >= tm) {
            const unsigned short* qp = sQ + (ts * 16 + lo) * KS + hq * 8;
#pragma unroll
            for (int c = 0; c < NKC; ++c) {
                const v4s a0 = v4s{static_cast<short>(xk[c][0]), static_cast<short>(xk[c][1]),
                                   static_cast<short>(xk[c][2]), static_cast<short>(xk[c][3])};
                const v4s a1 = v4s{static_cast<short>(xk[c][4]), static_cast<short>(xk[c][5]),
                                   static_cast<short>(xk[c][6]), static_cast<short>(xk[c][7])};
                pacc[ts]     = mmac(a0, *reinterpret_cast<const v4s*>(qp + 32 * c), pacc[ts]);
                pacc[ts]     = mmac(a1, *reinterpret_cast<const v4s*>(qp + 32 * c + 4), pacc[ts]);
            }
        }
    }
    lds_barrier();  // sQ is overwritten by do^T; xd still overlaps!

    // ---- stage do^T[v][perm(t)] with 0-conflict swz64_dv (eliminates 8-way BC: 6.36 -> ~1.0!) ----
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        const int e = tid + i * kThreads, t = e / DPER, c = (e % DPER) * 8;
        const int pt = (t & ~15) | ((t & 3) << 2) | ((t >> 2) & 3);
#pragma unroll
        for (int r = 0; r < 8; ++r) sDT[swz64_dv(c + r, pt)] = xd[i][r];
    }
    lds_barrier();

    // ---- gate + causal mask in registers: P^T becomes the A operand ----
    const float gs  = sGc[tr];
    const float krs = sKr[tr];
    v4s af[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        af[ts] = v4s{0, 0, 0, 0};
        if (ts >= tm) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t   = ts * 16 + hq + 4 * i;
                const float x = (t >= tr) ? pacc[ts][i] * exp2f(sGc[t] - gs) * scale * sQr[t] * krs : 0.0f;
                af[ts][i]     = static_cast<short>(f2bf(x));
            }
        }
    }

    // ---- dv[s][v] = sum_t P^T[s][t] do[t][v]; B-operand column of lane lo is the actual v
    // column 4*(lo&3)+(lo>>2) of its tile, so a lane ends up with 4 consecutive v. ----
    const int fl = 4 * (lo & 3) + (lo >> 2);
    v4f acc[VT16];
#pragma unroll
    for (int tv = 0; tv < VT16; ++tv) {
        acc[tv]      = v4f{0.f, 0.f, 0.f, 0.f};
        const int vr = tv * 16 + fl;
        v4s bfr[4];
#pragma unroll
        for (int ts = 0; ts < 4; ++ts)
            if (ts >= tm) bfr[ts] = *reinterpret_cast<const v4s*>(sDT + swz64_dv(vr, ts * 16 + hq * 4));
#pragma unroll
        for (int ts = 0; ts < 4; ++ts)
            if (ts >= tm) acc[tv] = mmac(af[ts], bfr[ts], acc[tv]);
    }
    lds_barrier();  // everyone is done with do^T

    // ---- output: stage rows in LDS (wave-local rows), then 16B row stores ----
#pragma unroll
    for (int tv = 0; tv < VT16; ++tv)
        *reinterpret_cast<u16x4*>(sO + tr * OS + tv * 16 + hq * 4) =
            u16x4{f2bf(acc[tv][0]), f2bf(acc[tv][1]), f2bf(acc[tv][2]), f2bf(acc[tv][3])};
    __builtin_amdgcn_wave_barrier();
    uint16_t* const oB = dv + (row0 * HV + hv) * V;
#pragma unroll
    for (int e = lane; e < 16 * DPER; e += 64) {
        const int rr = tm * 16 + e / DPER, c = (e % DPER) * 8;
        const u16x4 x0 = *reinterpret_cast<const u16x4*>(sO + rr * OS + c);
        const u16x4 x1 = *reinterpret_cast<const u16x4*>(sO + rr * OS + c + 4);
        *reinterpret_cast<u16x8*>(oB + static_cast<std::size_t>(rr) * dRow + c) =
            u16x8{x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
    }
}

}  // namespace

extern "C" int flash_train_gdn_bwd_dv_local_bf16(const FlashTrainGDNBwdDvLocalArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->do_ || !a->gc || !a->dv_local) return 1;
    if (a->S % kC || a->HV % a->H || a->B <= 0 || a->S <= 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((a->S / kC) * a->B * a->HV));
#define L(KK, VV)                                                                                                     \
    if (a->K == KK && a->V == VV) {                                                                                   \
        hipLaunchKernelGGL((gdn_bwd_dv_local_kernel<KK, VV>), grid, dim3(kThreads), 0, st, a->q, a->k, a->do_, a->gc, \
                           a->q_rstd, a->k_rstd, a->dv_local, a->S, a->H, a->HV, a->scale);                           \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                               \
    }
    L(128, 128)
    L(64, 128)
    L(128, 64)
    L(64, 64)
#undef L
    return 2;
}
