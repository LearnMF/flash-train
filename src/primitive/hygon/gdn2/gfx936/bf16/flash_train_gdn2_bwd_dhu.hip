// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// B2 dhu: serial reverse recursion of the state gradient for the GDN-2 backward
// (FLA: chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64 with gk = per-channel cumulative log2 gate,
//  q = qg, k = kg, w = w_wy, as called from fla/ops/gdn2/chunk_bwd.py).
//
// Adaptive BV in {16, 32, 64} (selected by B*HV for high CU occupancy on TP2/TP4/TP8),
// XOR-swizzled LDS (0 bank conflicts; <= 32 KB at BV=16/32 -> 2 CTAs/CU on gfx936),
// asm s_barrier (no vmcnt(0) drain), and full 64-bit chunk addressing for 64k+ sequences.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../common/flash_train_gdn2_bwd.h"
#include "../common/gdn2_chunk_mmac.h"

namespace {

using gdn2_mmac::bf2f;
using gdn2_mmac::f2bf;
using gdn2_mmac::u16x4;
using gdn2_mmac::v4f;
using gdn2_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;  // chunk length (FLA BT)
constexpr int kNW      = 4;   // waves per block
constexpr int kThreads = 64 * kNW;

// Block barrier waiting for LDS only (global memory is never read back in the loop).
__device__ __forceinline__ void lds_barrier() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0xC07F);
    asm volatile("s_barrier" ::: "memory");
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ int sw64_4(int row, int c4) { return row * 64 + ((c4 ^ (row & 15)) << 2); }
__device__ __forceinline__ int sw64_1(int row, int col) {
    return row * 64 + (((col >> 2) ^ (row & 15)) << 2) + (col & 3);
}

template<int K>
__device__ __forceinline__ int swKg_8(int row, int c8) {
    return row * K + ((c8 ^ (row & 7)) << 3);
}

template<int K, int BV>
__device__ __forceinline__ int swDh_8(int row, int c8) {
    if constexpr (BV >= 32) {
        const int sw = c8 ^ ((row & 1) << 2) ^ ((row >> 3) & 3);
        return row * K + (sw << 3);
    } else {
        const int sw = c8 ^ ((row & 1) << 2) ^ ((row >> 2) & 3);
        return row * K + (sw << 3);
    }
}

template<int K, int BV, bool DH_VK>
__global__ __launch_bounds__(kThreads) void gdn2_bwd_dhu_kernel(
    const uint16_t* __restrict__ qg, const uint16_t* __restrict__ kg, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ dout, const uint16_t* __restrict__ dv, const float* __restrict__ gl,
    const float* __restrict__ dht, uint16_t* __restrict__ dh, uint16_t* __restrict__ dv2, float* __restrict__ dh0,
    int S, int HV, int V, float scale) {
    constexpr int KT16   = K / 16;
    constexpr int VT16   = BV / 16;
    constexpr int KW     = K / kNW;          // state columns (kk) owned by a wave
    constexpr int TKW    = KW / 16;          // 16-column tiles per wave
    constexpr int TPW    = VT16 * TKW;       // dh^T tiles per wave: VT16 v-tiles x TKW
    constexpr int NK8    = KW / 8;           // consecutive t rows per lane of the qg / w load (= lanes per row)
    constexpr int HITEMS = K * (BV / 8);     // u16x8 elements of dh tile
    constexpr int XREG   = 16 * K;           // wave-private X region: 16*K (kg tile) == KW*64 (qg^T / w^T)
    constexpr int NP_V   = (BV >= 32) ? (BV / 32) : 1;
    static_assert(KW % 16 == 0 && NK8 * 8 == KW && XREG == KW * 64, "wave split");
    static_assert(BV == 16 || BV == 32 || BV == 64, "BV must be 16, 32, or 64");

    // Compact XOR-swizzled LDS: BV=64 -> 48 KB, BV=32 -> 32 KB (2 CTAs/CU), BV=16 -> 24 KB (2 CTAs/CU)
    __shared__ __align__(16) unsigned short sDh[BV * K];
    __shared__ __align__(16) unsigned short sX[kNW * XREG];  // wave-private: kg tile, then qg^T, then w^T
    __shared__ __align__(16) unsigned short sDT[BV * 64];
    __shared__ __align__(16) unsigned short sVT[BV * 64];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4;
    const int v0  = blockIdx.x * BV;
    const int bhv = blockIdx.y;
    const int b = bhv / HV, hv = bhv % HV;
    const int NT  = S / kC;
    const int pl  = 4 * (lo & 3) + (lo >> 2);  // mmac row permutation: D column hq+4r <-> index 4hq+r
    const int flp = 8 * (lo & 3) + (lo >> 2);  // 32-wide pair permutation
    const int tw  = wave * 16 + lo;            // GEMM1 row (t) of this lane

    // fp32 state: tile i -> (tv = i / TKW, tk = wave*TKW + i % TKW); lane holds
    // dh^T[tv*16+lo][tk*16+4hq+r], r = 0..3.
    v4f hreg[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int tv = i / TKW, tk = wave * TKW + i % TKW;
        if (dht == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else if (DH_VK) {  // dht[bhv][v][kk]
            hreg[i] = *reinterpret_cast<const v4f*>(dht + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K +
                                                    tk * 16 + 4 * hq);
        } else {  // dht[bhv][kk][v]
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = dht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    // ---- addressing: wave-uniform bases + per-lane 32-bit intra-chunk offsets ----
    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const uint16_t* kB       = kg + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* qB       = qg + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* doB      = dout + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* dvB      = dv + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* dv2B           = dv2 + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const float* glB         = gl + (static_cast<std::size_t>(b) * NT * HV + hv) * K + wave * KW + 4 * hq;

    const unsigned offK = static_cast<unsigned>((wave * 16 + (lane >> 3)) * rowHVK + 8 * (lane & 7));
    const int rt0       = (lane / NK8) * NK8;
    const int xc        = (lane % NK8) * 8;
    const unsigned offQ = static_cast<unsigned>(rt0 * rowHVK + wave * KW + xc);

    constexpr int D_LPR = BV / 8;  // 8 (BV=64), 4 (BV=32), 2 (BV=16)
    const int dt0       = (BV == 64) ? (2 * (tid / D_LPR)) : ((tid & (kC * D_LPR - 1)) / D_LPR);
    const int dv8       = (tid % D_LPR) * 8;
    const unsigned offD = static_cast<unsigned>(dt0 * rowHVV + dv8);
    const unsigned offV = static_cast<unsigned>(tw * rowHVV + (BV >= 32 ? 8 * hq : 4 * hq));

    u16x8 pa[KT16 / 2];
    u16x8 pq[NK8], pw[NK8];
    u16x8 pd[BV == 64 ? 2 : 1];
    u16x8 pv8[NP_V];
    u16x4 pv4;
    v4f pgl[TKW];

    auto prefetch_a = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* kc   = kB + t0 * rowHVK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j)
            pa[j] = *reinterpret_cast<const u16x8*>(kc + offK + static_cast<std::size_t>(j / (K / 64)) * 8 * rowHVK +
                                                    (j % (K / 64)) * 64);
        const uint16_t* qc = qB + t0 * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pq[r] = *reinterpret_cast<const u16x8*>(qc + offQ + static_cast<unsigned>(r * rowHVK));
        const uint16_t* dc = doB + t0 * rowHVV;
        if constexpr (BV == 64) {
            pd[0] = *reinterpret_cast<const u16x8*>(dc + offD);
            pd[1] = *reinterpret_cast<const u16x8*>(dc + offD + static_cast<unsigned>(rowHVV));
        } else {
            // Unconditional load (dt0 masked for BV=16) so SIInsertWaitcnts tracks exact vmcnt (no vmcnt(0)).
            pd[0] = *reinterpret_cast<const u16x8*>(dc + offD);
        }
        const float* gc = glB + static_cast<std::size_t>(n) * rowHVK;
#pragma unroll
        for (int j = 0; j < TKW; ++j) pgl[j] = *reinterpret_cast<const v4f*>(gc + 16 * j);
    };
    auto prefetch_w = [&](int n) {
        const uint16_t* wc = wB + static_cast<std::size_t>(n) * kC * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pw[r] = *reinterpret_cast<const u16x8*>(wc + offQ + static_cast<unsigned>(r * rowHVK));
    };
    auto prefetch_v = [&](int n) {
        const uint16_t* vc = dvB + static_cast<std::size_t>(n) * kC * rowHVV + offV;
        if constexpr (BV >= 32) {
#pragma unroll
            for (int P = 0; P < NP_V; ++P) pv8[P] = *reinterpret_cast<const u16x8*>(vc + 32 * P);
        } else {
            pv4 = *reinterpret_cast<const u16x4*>(vc);
        }
    };
    prefetch_a(NT - 1);
    prefetch_w(NT - 1);
    prefetch_v(NT - 1);

    unsigned short* xw = sX + wave * XREG;  // this wave's transposed-operand region
    auto write_x       = [&](const u16x8* p) {
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            unsigned short* xp = xw + sw64_1(xc + qq, rt0);
            if constexpr (NK8 == 4)
                *reinterpret_cast<u16x4*>(xp) = u16x4{p[0][qq], p[1][qq], p[2][qq], p[3][qq]};
            else
                *reinterpret_cast<unsigned*>(xp) =
                    static_cast<unsigned>(p[0][qq]) | (static_cast<unsigned>(p[1][qq]) << 16);
        }
    };

    for (int n = NT - 1; n >= 0; --n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const int nn         = (n > 0) ? (n - 1) : 0;

        // ---- kg tile -> swizzled wave-private X ----
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) {
            const int r  = 8 * (j / (K / 64)) + (lane >> 3);
            const int c8 = 8 * (j % (K / 64)) + (lane & 7);
            *reinterpret_cast<u16x8*>(xw + swKg_8<K>(r, c8)) = pa[j];
        }

        // ---- stage this chunk: dh bf16 -> swizzled sDh, do^T -> swizzled sDT ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv  = i / TKW, tk = wave * TKW + i % TKW;
            const int row = tv * 16 + lo;
            const int c8  = tk * 2 + (hq >> 1);
            const int sub = (hq & 1) * 4;
            *reinterpret_cast<u16x4*>(sDh + swDh_8<K, BV>(row, c8) + sub) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        if constexpr (BV == 64) {
#pragma unroll
            for (int qq = 0; qq < 8; ++qq)
                *reinterpret_cast<unsigned*>(sDT + sw64_1(dv8 + qq, dt0)) =
                    static_cast<unsigned>(pd[0][qq]) | (static_cast<unsigned>(pd[1][qq]) << 16);
        } else if constexpr (BV == 32) {
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) sDT[sw64_1(dv8 + qq, dt0)] = pd[0][qq];
        } else {
            if (tid < kC * D_LPR) {
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) sDT[sw64_1(dv8 + qq, dt0)] = pd[0][qq];
            }
        }
        v4f cg[TKW];
#pragma unroll
        for (int j = 0; j < TKW; ++j) cg[j] = pgl[j];
        lds_barrier();

        // ---- kg A fragments out of swizzled X ----
        u16x8 ca[KT16 / 2];
        asm volatile("" ::: "memory");
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j)
            ca[j] = *reinterpret_cast<const u16x8*>(xw + swKg_8<K>(lo, 4 * j + hq));
        asm volatile("" ::: "memory");

        // ---- qg^T into swizzled X ----
        write_x(pq);
        prefetch_a(nn);

        // ---- dh rows out of swizzled sDh ----
        {
            if constexpr (DH_VK) {
                uint16_t* hc =
                    dh + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
                if constexpr (HITEMS >= kThreads) {
                    constexpr int NH8 = HITEMS / kThreads;
#pragma unroll
                    for (int r = 0; r < NH8; ++r) {
                        const int e = tid + r * kThreads, vr = e / (K / 8), c8 = e % (K / 8);
                        *reinterpret_cast<u16x8*>(hc + vr * K + c8 * 8) =
                            *reinterpret_cast<const u16x8*>(sDh + swDh_8<K, BV>(vr, c8));
                    }
                } else {
                    if (tid < HITEMS) {
                        const int vr = tid / (K / 8), c8 = tid % (K / 8);
                        *reinterpret_cast<u16x8*>(hc + vr * K + c8 * 8) =
                            *reinterpret_cast<const u16x8*>(sDh + swDh_8<K, BV>(vr, c8));
                    }
                }
            } else {
                uint16_t* hc      = dh + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * K * V + v0;
                constexpr int UPR = BV / 8;
                for (int e = tid; e < HITEMS; e += kThreads) {
                    const int kk = e / UPR, uv8 = (e % UPR) * 8;
                    const int c8 = kk >> 3, sub = kk & 7;
                    u16x8 x;
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) x[qq] = sDh[swDh_8<K, BV>(uv8 + qq, c8) + sub];
                    *reinterpret_cast<u16x8*>(hc + static_cast<unsigned>(kk * V) + uv8) = x;
                }
            }
        }

        // ---- dh = diag(2^gclast) dh + scale qg^T do ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const int ar = tv * 16 + lo;
            const int br = tkl * 16 + pl;
            v4f acc      = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16) {
                const int c4 = (k0 >> 2) + hq;
                acc          = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(sDT + sw64_4(ar, c4)),
                    *reinterpret_cast<const v4s*>(xw + sw64_4(br, c4)), acc);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) hreg[i][r] = hreg[i][r] * __builtin_amdgcn_exp2f(cg[tkl][r]) + acc[r] * scale;
        }

        // ---- w^T into swizzled X (qg^T is dead) ----
        write_x(pw);
        prefetch_w(nn);

        // ---- GEMM1: dv2[t][v] = dv + sum_kk kg[t][kk] dh^T[v][kk] ----
        {
            uint16_t* oc = dv2B + t0 * rowHVV + offV;
            if constexpr (BV >= 32) {
#pragma unroll
                for (int P = 0; P < NP_V; ++P) {
                    const int r0 = 32 * P + flp;
                    const int r1 = r0 + 4;
                    v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int jj = 0; jj < KT16 / 2; ++jj) {
                        const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sDh + swDh_8<K, BV>(r0, 4 * jj + hq));
                        const u16x8 bb1 = *reinterpret_cast<const u16x8*>(sDh + swDh_8<K, BV>(r1, 4 * jj + hq));
                        const v4s alo   = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 0, 1, 2, 3));
                        const v4s ahi   = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 4, 5, 6, 7));
                        acc0            = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                            alo, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 0, 1, 2, 3)), acc0);
                        acc1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                            alo, __builtin_bit_cast(v4s, __builtin_shufflevector(bb1, bb1, 0, 1, 2, 3)), acc1);
                        acc0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                            ahi, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 4, 5, 6, 7)), acc0);
                        acc1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                            ahi, __builtin_bit_cast(v4s, __builtin_shufflevector(bb1, bb1, 4, 5, 6, 7)), acc1);
                    }
                    u16x8 o;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float x                        = bf2f(pv8[P][e]) + (e < 4 ? acc0[e] : acc1[e - 4]);
                        const unsigned short ob              = f2bf(x);
                        o[e]                                 = ob;
                        sVT[sw64_1(32 * P + 8 * hq + e, tw)] = static_cast<unsigned short>(ob ^ 0x8000u);  // -dv2
                    }
                    *reinterpret_cast<u16x8*>(oc + 32 * P) = o;
                }
            } else {
                v4f acc0 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sDh + swDh_8<K, BV>(pl, 4 * jj + hq));
                    const v4s alo   = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 0, 1, 2, 3));
                    const v4s ahi   = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 4, 5, 6, 7));
                    acc0            = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        alo, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 0, 1, 2, 3)), acc0);
                    acc0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        ahi, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 4, 5, 6, 7)), acc0);
                }
                u16x4 o4;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned short ob     = f2bf(bf2f(pv4[e]) + acc0[e]);
                    o4[e]                       = ob;
                    sVT[sw64_1(4 * hq + e, tw)] = static_cast<unsigned short>(ob ^ 0x8000u);
                }
                *reinterpret_cast<u16x4*>(oc) = o4;
            }
        }
        prefetch_v(nn);

        lds_barrier();

        // ---- dh -= w^T dv2 ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const int ar = tv * 16 + lo;
            const int br = tkl * 16 + pl;
            v4f acc      = hreg[i];
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16) {
                const int c4 = (k0 >> 2) + hq;
                acc          = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(sVT + sw64_4(ar, c4)),
                    *reinterpret_cast<const v4s*>(xw + sw64_4(br, c4)), acc);
            }
            hreg[i] = acc;
        }
    }

    if (dh0 != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            if constexpr (DH_VK) {  // dh0[bhv][v][kk]
                *reinterpret_cast<v4f*>(dh0 + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K + tk * 16 +
                                        4 * hq) = hreg[i];
            } else {  // dh0[bhv][kk][v]
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    dh0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] =
                        hreg[i][r];
            }
        }
    }
}

template<int K, int BV, bool DH_VK>
int launch_bv(const FlashTrainGDN2BwdDhuArgs& a, hipStream_t st) {
    dim3 grid(a.V / BV, a.B * a.HV);
    hipLaunchKernelGGL((gdn2_bwd_dhu_kernel<K, BV, DH_VK>), grid, dim3(kThreads), 0, st, a.qg, a.kg, a.w, a.do_,
                       a.dv_local, a.gclast, a.dht, a.dh, a.dv2, a.dh0, a.S, a.HV, a.V, a.scale);
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

template<int K, bool DH_VK>
int launch(const FlashTrainGDN2BwdDhuArgs& a, hipStream_t st) {
    const int bhv = a.B * a.HV;
    int bv        = (bhv <= 8) ? 16 : 32;
    if (const char* env = std::getenv("FTRAIN_GDN2_BV")) {
        const int forced = std::atoi(env);
        if ((forced == 16 || forced == 32 || forced == 64) && a.V % forced == 0) bv = forced;
    }
    if (a.V % bv != 0) bv = (a.V % 32 == 0) ? 32 : 16;
    if (bv == 16) return launch_bv<K, 16, DH_VK>(a, st);
    if (bv == 32) return launch_bv<K, 32, DH_VK>(a, st);
    return launch_bv<K, 64, DH_VK>(a, st);
}

}  // namespace

extern "C" int flash_train_gdn2_bwd_dhu_bf16(const FlashTrainGDN2BwdDhuArgs* a, void* stream) {
    if (a == nullptr || a->qg == nullptr || a->kg == nullptr || a->w == nullptr || a->do_ == nullptr ||
        a->dv_local == nullptr || a->gclast == nullptr || a->dh == nullptr || a->dv2 == nullptr)
        return 1;
    if (a->B <= 0 || a->S <= 0 || a->HV <= 0 || a->S % kC != 0 || a->V % 16 != 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (a->K == 128) return a->dh_vk ? launch<128, true>(*a, st) : launch<128, false>(*a, st);
    if (a->K == 64) return a->dh_vk ? launch<64, true>(*a, st) : launch<64, false>(*a, st);
    return 2;
}
