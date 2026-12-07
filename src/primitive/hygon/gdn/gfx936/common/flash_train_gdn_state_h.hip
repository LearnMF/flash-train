// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Inter-chunk state recursion for GDN forward (gfx936, chunk = 64).
// 1-wave CU-matched adaptive BV in {16, 32, 64} (TP8/TP4 -> BV=16, TP2 -> BV=32, TP1 -> BV=64),
// 4 waves (256 threads), XOR-swizzled LDS (zero padding, low BC/I), register-direct u/v_new (no sU),
// register-held g/k_rstd, paired 32-bit ds_write_b32 for sVT, unconditional clamped-index prefetch
// + inline asm LDS-only barriers (zero in-loop vmcnt(0)).
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "flash_train_gdn_state_h.h"
#include "gdn_chunk_mmac.h"

namespace {

using gdn_mmac::bf2f;
using gdn_mmac::f2bf;
using gdn_mmac::u16x4;
using gdn_mmac::v4f;
using gdn_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;
constexpr int kNW      = 4;
constexpr int kThreads = 64 * kNW;

__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ int h8(int r) { return (r & 7) ^ (((r >> 3) & 3) << 1); }
template<int K>
__device__ __forceinline__ int swzK(int r, int c) {
    return r * K + (c ^ (h8(r) << 3));
}
__device__ __forceinline__ int swz64(int r, int c) { return r * kC + (c ^ ((r & 15) << 2)); }
__device__ __forceinline__ int swz64v(int r, int c) {
    return r * kC + (c ^ (((r & 15) ^ (((r >> 4) & 1) << 2)) << 2));
}

template<int K, int BV>
__global__ __launch_bounds__(kThreads) void gdn_state_h_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ w, const uint16_t* __restrict__ u,
    const float* __restrict__ g, const float* __restrict__ k_rstd, const float* __restrict__ h0,
    uint16_t* __restrict__ h, uint16_t* __restrict__ v_new, float* __restrict__ ht, int S, int H, int HV, int V,
    int h_vk) {
    static_assert(K == 64 || K == 128, "K must be 64 or 128");
    static_assert(BV == 16 || BV == 32 || BV == 64, "BV must be 16, 32, or 64");
    constexpr int KT16  = K / 16;
    constexpr int VT16  = BV / 16;
    constexpr int TPW   = VT16 * KT16 / kNW;
    constexpr int NK8   = kC * K / 8 / kThreads;  // 4 for K=128, 2 for K=64
    constexpr int NP    = BV >= 32 ? (BV / 32) : 1;
    constexpr int H_TOT = K * BV / 8;

    __shared__ __align__(16) unsigned short sKT[K * kC];
    __shared__ __align__(16) unsigned short sHb[BV * K];
    __shared__ __align__(16) unsigned short sVT[BV * kC];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int v0  = blockIdx.x * BV;
    const int bhv = blockIdx.y;
    const int b = bhv / HV, hv = bhv % HV, hk = hv / (HV / H);
    const int NT = S / kC;
    const int pl = 4 * (lo & 3) + (lo >> 2);
    const int tw = wave * 16 + lo;

    v4f hreg[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
        if (h0 == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else {  // h0 is always K-first [B,HV,K,V]
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = h0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const std::size_t rowHK  = static_cast<std::size_t>(H) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* uB       = u + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* vnB            = v_new + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* kB       = k + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const float* gB          = g + static_cast<std::size_t>(b) * S * HV + hv;
    const float* krB         = k_rstd ? (k_rstd + static_cast<std::size_t>(b) * S * H + hk) : nullptr;
    uint16_t* hB             = h + (static_cast<std::size_t>(b) * NT * HV + hv) * K * V + v0;

    const unsigned offW = static_cast<unsigned>(tw * rowHVK + 8 * hq);
    const unsigned offU = static_cast<unsigned>(tw * rowHVV + (BV >= 32 ? 8 * hq : 4 * hq));

    constexpr int KLN = K / 8;
    constexpr int LJ  = 4 < KLN ? 4 : KLN;
    constexpr int WL  = 64 / LJ;
    constexpr int CGN = KLN / LJ;
    const int kslab = wave / CGN, kcg = wave % CGN;
    const int kt0       = kslab * (WL * NK8) + (lane / LJ) * NK8;
    const int kk8       = (kcg * LJ + lane % LJ) * 8;
    const unsigned offK = static_cast<unsigned>(kt0 * rowHK + kk8);

    u16x8 pa[KT16 / 2];
    u16x8 pk[NK8];
    u16x8 pu32[NP];
    u16x4 pu16;
    float pg_tw = 0.0f, pg_last = 0.0f, pkr_tw = 1.0f;

    auto prefetch = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* wc   = wB + t0 * rowHVK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(wc + offW + 32 * j);
        const uint16_t* kc = kB + t0 * rowHK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pk[r] = *reinterpret_cast<const u16x8*>(kc + offK + static_cast<unsigned>(r * rowHK));
        const uint16_t* uc = uB + t0 * rowHVV;
        if constexpr (BV >= 32) {
#pragma unroll
            for (int P = 0; P < NP; ++P) pu32[P] = *reinterpret_cast<const u16x8*>(uc + offU + 32 * P);
        } else {
            pu16 = *reinterpret_cast<const u16x4*>(uc + offU);
        }
        pg_tw   = gB[(t0 + tw) * HV];
        pg_last = gB[(t0 + kC - 1) * HV];
        pkr_tw  = krB ? krB[(t0 + tw) * H] : 1.0f;
    };
    prefetch(0);

    for (int n = 0; n < NT; ++n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;

        // ---- stage h^T bf16 -> sHb ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
            const int vr = tv * 16 + lo, cc = tk * 16 + 4 * hq;
            *reinterpret_cast<u16x4*>(sHb + swzK<K>(vr, cc)) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];
        u16x8 cu32[NP];
        if constexpr (BV >= 32) {
#pragma unroll
            for (int P = 0; P < NP; ++P) cu32[P] = pu32[P];
        }
        const u16x4 cu16    = pu16;
        const float cg_tw   = pg_tw;
        const float cg_last = pg_last;
        const float ckr_tw  = pkr_tw;

        // B1: prev chunk GEMM2 done reading sKT/sVT; this chunk sHb ready.
        lds_barrier();

        // ---- stage k^T -> sKT (swz64) ----
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned short* kp = sKT + swz64(kk8 + q, kt0);
            if constexpr (NK8 == 4) {
                *reinterpret_cast<u16x4*>(kp) = u16x4{pk[0][q], pk[1][q], pk[2][q], pk[3][q]};
            } else {
                *reinterpret_cast<unsigned*>(kp) =
                    static_cast<unsigned>(pk[0][q]) | (static_cast<unsigned>(pk[1][q]) << 16);
            }
        }

        const int next_n = (n + 1 < NT) ? (n + 1) : (NT - 1);
        prefetch(next_n);

        // ---- GEMM1: v_new[t][v] = u - w @ h^T; store v_new directly from registers ----
        {
            const float dec = exp2f(cg_last - cg_tw) * ckr_tw;
            uint16_t* vc    = vnB + t0 * rowHVV + offU;
            if constexpr (BV >= 32) {
#pragma unroll
                for (int P = 0; P < NP; ++P) {
                    const int r0 = 32 * P + 8 * (lo & 3) + (lo >> 2);
                    const int r1 = r0 + 4;
                    v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int jj = 0; jj < KT16 / 2; ++jj) {
                        const int col   = 32 * jj + 8 * hq;
                        const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sHb + swzK<K>(r0, col));
                        const u16x8 bb1 = *reinterpret_cast<const u16x8*>(sHb + swzK<K>(r1, col));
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
                    u16x8 o8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float x        = bf2f(cu32[P][e]) - (e < 4 ? acc0[e] : acc1[e - 4]);
                        o8[e]                = f2bf(x);
                        const unsigned sv    = f2bf(x * dec);
                        const unsigned sv_hi = __shfl_xor(sv, 1, 64);
                        if ((lo & 1) == 0)
                            *reinterpret_cast<unsigned*>(sVT + swz64v(32 * P + 8 * hq + e, tw)) = sv | (sv_hi << 16);
                    }
                    *reinterpret_cast<u16x8*>(vc + 32 * P) = o8;
                }
            } else {
                const int r0 = pl;
                v4f acc0     = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const int col   = 32 * jj + 8 * hq;
                    const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sHb + swzK<K>(r0, col));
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
                    const float x        = bf2f(cu16[e]) - acc0[e];
                    o4[e]                = f2bf(x);
                    const unsigned sv    = f2bf(x * dec);
                    const unsigned sv_hi = __shfl_xor(sv, 1, 64);
                    if ((lo & 1) == 0)
                        *reinterpret_cast<unsigned*>(sVT + swz64v(4 * hq + e, tw)) = sv | (sv_hi << 16);
                }
                *reinterpret_cast<u16x4*>(vc) = o4;
            }
        }

        // ---- store chunk-start state h from sHb ----
        {
            if (h_vk) {
                uint16_t* hc =
                    h + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
#pragma unroll
                for (int e = tid; e < H_TOT; e += kThreads) {
                    const int vr = e / (K / 8), c = (e % (K / 8)) * 8;
                    *reinterpret_cast<u16x8*>(hc + vr * K + c) = *reinterpret_cast<const u16x8*>(sHb + swzK<K>(vr, c));
                }
            } else {
                uint16_t* hc      = hB + static_cast<std::size_t>(n) * HV * K * V;
                constexpr int UPR = BV / 8;
#pragma unroll
                for (int e = tid; e < H_TOT; e += kThreads) {
                    const int kk = e / UPR, uv8 = (e % UPR) * 8;
                    u16x8 x;
#pragma unroll
                    for (int q = 0; q < 8; ++q) x[q] = sHb[swzK<K>(uv8 + q, kk)];
                    *reinterpret_cast<u16x8*>(hc + static_cast<unsigned>(kk * V) + uv8) = x;
                }
            }
        }

        // B2: sKT and sVT ready; everyone done reading sHb.
        lds_barrier();

        // ---- GEMM2: h^T[v][kk] = exp2(g_last) h^T + sum_t vT[v][t] kT[kk][t] ----
        {
            const float decay = exp2f(cg_last);
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
                const int vr = tv * 16 + lo, kr = tk * 16 + pl;
                v4f acc = hreg[i] * decay;
#pragma unroll
                for (int k0 = 0; k0 < kC; k0 += 16)
                    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        *reinterpret_cast<const v4s*>(sVT + swz64v(vr, k0 + hi4)),
                        *reinterpret_cast<const v4s*>(sKT + swz64(kr, k0 + hi4)), acc);
                hreg[i] = acc;
            }
        }
    }

    if (ht != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                ht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] = hreg[i][r];
        }
    }
}

__device__ __forceinline__ int h4(int r) { return (r & 3) ^ ((r >> 2) & 3); }
template<int K>
__device__ __forceinline__ int swzK4(int r, int c) {
    return r * K + (c ^ (h4(r) << 3));
}

template<int K>
__global__ __launch_bounds__(kThreads) void gdn_state_h_bv64_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ w, const uint16_t* __restrict__ u,
    const float* __restrict__ g, const float* __restrict__ k_rstd, const float* __restrict__ h0,
    uint16_t* __restrict__ h, uint16_t* __restrict__ v_new, float* __restrict__ ht, int S, int H, int HV, int V,
    int h_vk) {
    constexpr int BV    = 64;
    constexpr int KT16  = K / 16;
    constexpr int VT16  = BV / 16;
    constexpr int TPW   = VT16 * KT16 / kNW;
    constexpr int NK8   = kC * K / 8 / kThreads;
    constexpr int NU8   = kC * BV / 8 / kThreads;
    constexpr int NH8   = K * BV / 8 / kThreads;
    constexpr int KTSTR = kC + 4;
    constexpr int VTSTR = kC + 4;
    constexpr int USTR  = BV + 8;

    __shared__ __align__(16) unsigned short sKT[K * KTSTR];
    __shared__ __align__(16) unsigned short sHb[BV * K];
    __shared__ __align__(16) unsigned short sVT[BV * VTSTR];
    __shared__ __align__(16) unsigned short sU[2 * kC * USTR];
    __shared__ float sG[kC], sKr[kC];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int v0  = blockIdx.x * BV;
    const int bhv = blockIdx.y;
    const int b = bhv / HV, hv = bhv % HV, hk = hv / (HV / H);
    const int NT = S / kC;
    const int pl = 4 * (lo & 3) + (lo >> 2);
    const int tw = wave * 16 + lo;

    v4f hreg[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
        if (h0 == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = h0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const std::size_t rowHK  = static_cast<std::size_t>(H) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* uB       = u + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* vnB            = v_new + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* kB       = k + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const float* gB          = g + static_cast<std::size_t>(b) * S * HV + hv;
    const float* krB         = k_rstd ? (k_rstd + static_cast<std::size_t>(b) * S * H + hk) : nullptr;
    uint16_t* hB             = h + (static_cast<std::size_t>(b) * NT * HV + hv) * K * V + v0;

    const unsigned offW = static_cast<unsigned>(tw * rowHVK + 8 * hq);
    constexpr int KLN   = K / 8;
    constexpr int LJ    = 4 < KLN ? 4 : KLN;
    constexpr int WL    = 64 / LJ;
    constexpr int CGN   = KLN / LJ;
    const int kslab = wave / CGN, kcg = wave % CGN;
    const int kt0       = kslab * (WL * NK8) + (lane / LJ) * NK8;
    const int kk8       = (kcg * LJ + lane % LJ) * 8;
    const unsigned offK = static_cast<unsigned>(kt0 * rowHK + kk8);
    constexpr int UPR   = BV / 8;
    const int ut = tid / UPR, uv8 = (tid % UPR) * 8;
    constexpr int UTSTEP = kThreads / UPR;
    const int hkk        = tid / UPR;
    constexpr int HKSTEP = kThreads / UPR;
    const int gidx       = tid & 63;

    u16x8 pa[KT16 / 2];
    u16x8 pk[NK8];
    u16x8 pu[NU8];
    float pg = 0.0f, pkr = 1.0f;
    auto prefetch = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* wc   = wB + t0 * rowHVK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(wc + offW + 32 * j);
        const uint16_t* kc = kB + t0 * rowHK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pk[r] = *reinterpret_cast<const u16x8*>(kc + offK + static_cast<unsigned>(r * rowHK));
        const uint16_t* uc = uB + t0 * rowHVV;
#pragma unroll
        for (int r = 0; r < NU8; ++r)
            pu[r] = *reinterpret_cast<const u16x8*>(uc + static_cast<unsigned>((ut + r * UTSTEP) * rowHVV) + uv8);
        pg  = gB[(t0 + gidx) * HV];
        pkr = krB ? krB[(t0 + gidx) * H] : 1.0f;
    };
    prefetch(0);

    for (int n = 0; n < NT; ++n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        unsigned short* sUc  = sU + (n & 1) * (kC * USTR);

#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
            *reinterpret_cast<u16x4*>(sHb + swzK4<K>(tv * 16 + lo, tk * 16 + 4 * hq)) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
#pragma unroll
        for (int r = 0; r < NU8; ++r) *reinterpret_cast<u16x8*>(sUc + (ut + r * UTSTEP) * USTR + uv8) = pu[r];
        if (tid < kC) {
            sG[tid]  = pg;
            sKr[tid] = pkr;
        }
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];
        lds_barrier();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned short* kp = sKT + (kk8 + q) * KTSTR + kt0;
            if constexpr (NK8 == 4) {
                *reinterpret_cast<u16x4*>(kp) = u16x4{pk[0][q], pk[1][q], pk[2][q], pk[3][q]};
            } else {
                *reinterpret_cast<unsigned*>(kp) =
                    static_cast<unsigned>(pk[0][q]) | (static_cast<unsigned>(pk[1][q]) << 16);
            }
        }
        const int next_n = (n + 1 < NT) ? (n + 1) : (NT - 1);
        prefetch(next_n);
        const float g_last = sG[kC - 1];

        {
            const float dec = exp2f(g_last - sG[tw]) * sKr[tw];
#pragma unroll
            for (int tn2 = 0; tn2 < VT16; ++tn2) {
                const unsigned short* bp = sHb + swzK4<K>(tn2 * 16 + pl, 8 * hq);
                v4f acc                  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const u16x8 bb = *reinterpret_cast<const u16x8*>(bp + 32 * jj);
                    acc            = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 0, 1, 2, 3)),
                        __builtin_bit_cast(v4s, __builtin_shufflevector(bb, bb, 0, 1, 2, 3)), acc);
                    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 4, 5, 6, 7)),
                        __builtin_bit_cast(v4s, __builtin_shufflevector(bb, bb, 4, 5, 6, 7)), acc);
                }
                unsigned short* up = sUc + tw * USTR + tn2 * 16 + 4 * hq;
                const u16x4 u4     = *reinterpret_cast<const u16x4*>(up);
                u16x4 o4;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float x                             = bf2f(u4[r]) - acc[r];
                    o4[r]                                     = f2bf(x);
                    sVT[(tn2 * 16 + 4 * hq + r) * VTSTR + tw] = f2bf(x * dec);
                }
                *reinterpret_cast<u16x4*>(up) = o4;
            }
        }
        {
            if (h_vk) {
                uint16_t* hc =
                    h + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int e = tid + r * kThreads, vr = e / (K / 8), c = (e % (K / 8)) * 8;
                    *reinterpret_cast<u16x8*>(hc + vr * K + c) =
                        *reinterpret_cast<const u16x8*>(sHb + swzK4<K>(vr, c));
                }
            } else {
                uint16_t* hc = hB + static_cast<std::size_t>(n) * HV * K * V;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int kk = hkk + r * HKSTEP;
                    u16x8 x;
#pragma unroll
                    for (int q = 0; q < 8; ++q) x[q] = sHb[swzK4<K>(uv8 + q, kk)];
                    *reinterpret_cast<u16x8*>(hc + static_cast<unsigned>(kk * V) + uv8) = x;
                }
            }
        }

        lds_barrier();

        {
            uint16_t* vc = vnB + t0 * rowHVV;
#pragma unroll
            for (int r = 0; r < NU8; ++r) {
                const int t = ut + r * UTSTEP;
                *reinterpret_cast<u16x8*>(vc + static_cast<unsigned>(t * rowHVV) + uv8) =
                    *reinterpret_cast<const u16x8*>(sUc + t * USTR + uv8);
            }
        }
        {
            const float decay = exp2f(g_last);
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
                const unsigned short* ap = sVT + (tv * 16 + lo) * VTSTR + hi4;
                const unsigned short* bp = sKT + (tk * 16 + pl) * KTSTR + hi4;
                v4f acc                  = hreg[i] * decay;
#pragma unroll
                for (int k0 = 0; k0 < kC; k0 += 16)
                    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(*reinterpret_cast<const v4s*>(ap + k0),
                                                                 *reinterpret_cast<const v4s*>(bp + k0), acc);
                hreg[i] = acc;
            }
        }
    }

    if (ht != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave + i * kNW, tv = t / KT16, tk = t % KT16;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                ht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] = hreg[i][r];
        }
    }
}

template<int K, int BV>
int launch(const FlashTrainGDNStateHArgs& a, hipStream_t st) {
    if (a.S % kC != 0 || a.V % BV != 0) return 2;
    dim3 grid(a.V / BV, a.B * a.HV);
    if constexpr (BV == 64) {
        hipLaunchKernelGGL((gdn_state_h_bv64_kernel<K>), grid, dim3(kThreads), 0, st, a.k, a.w, a.u, a.g, a.k_rstd,
                           a.h0, a.h, a.v_new, a.ht, a.S, a.H, a.HV, a.V, a.h_vk);
    } else {
        hipLaunchKernelGGL((gdn_state_h_kernel<K, BV>), grid, dim3(kThreads), 0, st, a.k, a.w, a.u, a.g, a.k_rstd, a.h0,
                           a.h, a.v_new, a.ht, a.S, a.H, a.HV, a.V, a.h_vk);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

}  // namespace

extern "C" int flash_train_gdn_state_h_bf16(const FlashTrainGDNStateHArgs* a, void* stream) {
    if (a == nullptr || a->k == nullptr || a->w == nullptr || a->u == nullptr || a->g == nullptr || a->h == nullptr ||
        a->v_new == nullptr)
        return 1;
    if (a->B <= 0 || a->S <= 0 || a->H <= 0 || a->HV % a->H != 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const long long bhv = static_cast<long long>(a->B) * a->HV;
    int bv              = a->bv;
    if (bv == 0) {
        if (a->V % 16 == 0 && (a->V / 16) * bhv <= 80)
            bv = 16;
        else if (a->V % 32 == 0 && (a->V / 32) * bhv <= 80)
            bv = 32;
        else
            bv = 64;
    }
    if (bv != 16 && bv != 32 && bv != 64) bv = 64;
    if (a->K == 128 && bv == 64) return launch<128, 64>(*a, st);
    if (a->K == 128 && bv == 32) return launch<128, 32>(*a, st);
    if (a->K == 128 && bv == 16) return launch<128, 16>(*a, st);
    if (a->K == 64 && bv == 64) return launch<64, 64>(*a, st);
    if (a->K == 64 && bv == 32) return launch<64, 32>(*a, st);
    if (a->K == 64 && bv == 16) return launch<64, 16>(*a, st);
    return 2;
}
