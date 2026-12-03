// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Chunked (chunk = 64) three-kernel forward for GDN-2 (per-channel decay).
//
//   intra   : gc = chunk-local cumsum(g)/ln2 (per channel), Akk, Akk^-1, w, u,
//             plus the operands the later stages need: kg = k*2^(gc_last-gc),
//             qg = q*2^gc, Aqk (bf16, scale and j<=i mask applied), gc_last.
//   state_h : v_new = u - w h ; h <- diag(2^gc_last) h + kg^T v_new       (serial over chunks)
//   chunk_o : o = scale qg h + Aqk v_new
//
// Per-channel decay as GEMM.  2^(gc_i[k]-gc_j[k]) is split around the first row r
// of the 16-row sub-block tn that holds j:
//     2^(gc_i-gc_r) * 2^(gc_r-gc_j)
// gc is non-increasing in t, so for i >= r the left factor is <= 1, and for j in
// the same sub-block as r the right factor is >= 1 and bounded by 15 steps of
// decay.  Both are safe in fp32/bf16 range for realistic gates (right factor is
// clamped at 2^kExpClamp so a pathological gate cannot make Inf*0 = NaN).  Each
// pair (tm >= tn) of sub-blocks is then a plain 16x16xK mmac GEMM with
//     A[i][k] = (k_i b_i | q_i) * 2^(gc_i-gc_r(tn)),  B[j][k] = k_j * 2^(gc_r(tn)-gc_j).
// The Gram runs on the tf32 matrix core with fp32 operands built in registers: bf16
// operands lose the gate factor's precision and made Aqk/o measurably worse than FLA
// (whose tl.dot also takes fp32 -> tf32).  The w/u products keep bf16 operands.
//
// Layouts follow FLA (chunk = 64; h V-first [B,NT,HV,V,K]).  Full chunks only.
// All global traffic is 8- or 16-byte vector accesses.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "../common/flash_train_gdn2_chunk.h"
#include "../common/gdn2_chunk_mmac.h"

namespace {

using gdn2_mmac::bf2f;
using gdn2_mmac::f2bf;
using gdn2_mmac::u16x4;
using gdn2_mmac::v4f;
using gdn2_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC          = 64;
constexpr int kThreads    = 256;
constexpr float kLog2e    = 1.4426950408889634f;
constexpr float kExpClamp = 120.0f;  // max exponent of the right (>= 1) factor

__device__ __forceinline__ v4f mmac(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }

// ============================================================================ shared helpers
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
__device__ __forceinline__ int sw16_f2(int row, int c2) { return row * 16 + ((c2 ^ (row >> 1)) << 1); }
__device__ __forceinline__ int sw16_f1(int row, int col) {
    return row * 16 + (((col >> 1) ^ (row >> 1)) << 1) + (col & 1);
}

template<int CTRL>
__device__ __forceinline__ float dpp_f(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xF, 0xF, false));
}

__device__ __forceinline__ float row_scan(float x) {
    x += dpp_f<0x111>(x);
    x += dpp_f<0x112>(x);
    x += dpp_f<0x114>(x);
    x += dpp_f<0x118>(x);
    return x;
}

template<bool BF16_GBW>
struct G8Reg {
    v4f lo, hi;
};
template<>
struct G8Reg<true> {
    u16x8 raw;
};

template<bool BF16_GBW>
__device__ __forceinline__ G8Reg<BF16_GBW> load_g8(const void* base, std::size_t off) {
    G8Reg<BF16_GBW> r;
    if constexpr (BF16_GBW) {
        r.raw = *reinterpret_cast<const u16x8*>(static_cast<const uint16_t*>(base) + off);
    } else {
        const float* p = static_cast<const float*>(base) + off;
        r.lo           = *reinterpret_cast<const v4f*>(p);
        r.hi           = *reinterpret_cast<const v4f*>(p + 4);
    }
    return r;
}

template<bool BF16_GBW>
__device__ __forceinline__ float get_g8(const G8Reg<BF16_GBW>& r, int idx) {
    if constexpr (BF16_GBW)
        return bf2f(r.raw[idx]);
    else
        return idx < 4 ? r.lo[idx] : r.hi[idx - 4];
}

// ============================================================================ intra
constexpr int kIT = 256;  // 4 waves, <=32 KB LDS -> 2 CTAs/CU on gfx936

template<bool BF16_GBW>
struct Slice32Regs {
    G8Reg<BF16_GBW> g, b;
    u16x8 q, k;
};

template<int K>
__global__ __launch_bounds__(kThreads) void gdn2_qk_rstd_kernel(const uint16_t* __restrict__ q,
                                                                const uint16_t* __restrict__ k,
                                                                float* __restrict__ q_rstd, float* __restrict__ k_rstd,
                                                                std::size_t rows) {
    constexpr int LPR = K / 8;  // 16 (K=128) or 8 (K=64) lanes per row
    constexpr int RPB = kThreads / LPR;
    const int r_local = threadIdx.x / LPR;
    const int c_lane  = threadIdx.x % LPR;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * RPB + r_local;
    if (row >= rows) return;
    const std::size_t off = row * K + c_lane * 8;
    const u16x8 qv        = *reinterpret_cast<const u16x8*>(q + off);
    const u16x8 kv        = *reinterpret_cast<const u16x8*>(k + off);
    float sq = 0.f, sk = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float qf = bf2f(qv[i]), kf = bf2f(kv[i]);
        sq += qf * qf;
        sk += kf * kf;
    }
#pragma unroll
    for (int d = LPR / 2; d >= 1; d >>= 1) {
        sq += __shfl_xor(sq, d);
        sk += __shfl_xor(sk, d);
    }
    if (c_lane == 0) {
        q_rstd[row] = 1.0f / sqrtf(sq + 1e-6f);
        k_rstd[row] = 1.0f / sqrtf(sk + 1e-6f);
    }
}

template<int K, int V, bool WRITE_AKK, bool BF16_GBW>
__global__ __launch_bounds__(kIT) void gdn2_intra_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                         const uint16_t* __restrict__ v, const void* __restrict__ g,
                                                         const void* __restrict__ bg, const void* __restrict__ wg,
                                                         const float* __restrict__ q_rstd,
                                                         const float* __restrict__ k_rstd, uint16_t* __restrict__ w,
                                                         uint16_t* __restrict__ u, uint16_t* __restrict__ kg,
                                                         uint16_t* __restrict__ qg, uint16_t* __restrict__ aqk,
                                                         float* __restrict__ gclast, float* __restrict__ gc_out,
                                                         uint16_t* __restrict__ akk_inv, int S, int H, int HV,
                                                         float scale) {
    constexpr int NS32 = K / 32;  // 4 (K=128) or 2 (K=64)
    constexpr int VS   = V / 64;  // 2 (V=128) or 1 (V=64)
    constexpr int GS   = 18;      // fp32 64x16 stride (72 B = 18 banks -> 0 bank conflicts on v2f)
    constexpr int QS   = 20;      // bf16 64x16 stride (40 B = 10 banks -> 0 bank conflicts on u32 across 32 lanes)
    constexpr int AS   = 72;      // bf16 64x64 Aqk staging stride
    constexpr int kUB  = 16384;   // union LDS: <=16 KB -> total LDS = 32 KB (K=128) / 24 KB (K=64) = 2 CTAs/CU
    static_assert(kC * GS * 4 * 2 + kC * QS * 2 * 2 + 4 * 32 * 4 + 2 * kC * 4 <= kUB, "gram union");
    static_assert(kC * AS * 2 <= kUB, "aqk staging");
    static_assert((10 + 3 + 3) * 256 * 4 <= kUB, "solver union");
    static_assert(2 * 64 * 64 * 2 <= kUB, "vwt double buffer");

    __shared__ __align__(16) unsigned short sKb2T[K * 64];  // XOR-swizzled sw64_1 / sw64_4
    __shared__ __align__(16) unsigned char sU[kUB];

    // Phase 1 (Gram) views inside sU
    float* const sG           = reinterpret_cast<float*>(sU);
    float* const sKB          = sG + kC * GS;
    unsigned short* const sQ  = reinterpret_cast<unsigned short*>(sU + 2 * kC * GS * 4);
    unsigned short* const sK  = sQ + kC * QS;
    float* const sGT          = reinterpret_cast<float*>(sU + 2 * kC * GS * 4 + 2 * kC * QS * 2);
    float* const sRQ          = sGT + 4 * 32;
    float* const sRK          = sRQ + kC;
    // Phase 2 (Aqk flush) view inside sU
    unsigned short* const sAqS = reinterpret_cast<unsigned short*>(sU);
    // Phase 3 (Triangular solve) views inside sU
    float* const sBlk   = reinterpret_cast<float*>(sU);
    float* const sMkeep = sBlk + 10 * 256;    // read-only copies of M_{2,1}, M_{3,1}, M_{3,2}
    float* const sTmp   = sMkeep + 3 * 256;   // 3 wave-private 16x16 scratch tiles

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo   = lane & 15;
    const int hq   = lane >> 4;
    const int hi4  = hq * 4;
    const int flp  = 8 * (lo & 3) + (lo >> 2);
    const int t    = 16 * wave + lo;

    int id                 = blockIdx.x;
    const int hv           = id % HV;
    id                    /= HV;
    const int NT           = S / kC;
    const int n            = id % NT;
    const int b            = id / NT;
    const int hk           = hv / (HV / H);
    const std::size_t row0 = static_cast<std::size_t>(b) * S + static_cast<std::size_t>(n) * kC;
    const std::size_t sKst = static_cast<std::size_t>(H) * K;
    const std::size_t sGst = static_cast<std::size_t>(HV) * K;
    const std::size_t sVst = static_cast<std::size_t>(HV) * V;

    const uint16_t* qB  = q + (row0 * H + hk) * K;
    const uint16_t* kB  = k + (row0 * H + hk) * K;
    const uint16_t* vB  = v + (row0 * HV + hv) * V;
    const std::size_t gOff0 = (row0 * HV + hv) * K;
    const std::size_t wOff0 = (row0 * HV + hv) * V;
    uint16_t* qgB       = qg + (row0 * HV + hv) * K;
    uint16_t* kgB       = kg + (row0 * HV + hv) * K;
    uint16_t* wB        = w + (row0 * HV + hv) * K;
    uint16_t* uB        = u + (row0 * HV + hv) * V;
    float* glB          = gclast + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * K;
    float* gcB          = gc_out ? (gc_out + (row0 * HV + hv) * K) : nullptr;

    const float rq = q_rstd ? q_rstd[(row0 + t) * H + hk] : 1.0f;
    const float rk = k_rstd ? k_rstd[(row0 + t) * H + hk] : 1.0f;
    if (q_rstd != nullptr && hq == 0) {
        sRQ[t] = rq;
        sRK[t] = rk;
    }

    // 10 lower-triangular 16x16 tiles distributed across 4 waves:
    // p=0: (0,0),(1,0),(1,1),(2,0); p=1: (2,1),(2,2),(3,0),(3,1); p=2 (wave<2): (3,2),(3,3)
    const int pm0 = (wave == 0) ? 0 : ((wave <= 2) ? 1 : 2);
    const int pn0 = (wave == 2) ? 1 : 0;
    const int pm1 = (wave < 2) ? 2 : 3;
    const int pn1 = (wave == 0) ? 1 : ((wave == 1) ? 2 : (wave - 2));
    const int pm2 = 3;
    const int pn2 = 2 + (wave & 1);

    v4f acck0 = {0.f, 0.f, 0.f, 0.f}, accq0 = acck0;
    v4f acck1 = {0.f, 0.f, 0.f, 0.f}, accq1 = acck1;
    v4f acck2 = {0.f, 0.f, 0.f, 0.f}, accq2 = acck2;

    auto load_32 = [&](int s, Slice32Regs<BF16_GBW>& r) {
        const std::size_t offk = static_cast<std::size_t>(t) * sKst + 32 * s + 8 * hq;
        const std::size_t offg = static_cast<std::size_t>(t) * sGst + 32 * s + 8 * hq;
        r.q                    = *reinterpret_cast<const u16x8*>(qB + offk);
        r.k                    = *reinterpret_cast<const u16x8*>(kB + offk);
        r.g                    = load_g8<BF16_GBW>(g, gOff0 + offg);
        r.b                    = load_g8<BF16_GBW>(bg, gOff0 + offg);
    };

    auto gram_tile = [&](int pm, int pn, v4f& acck, v4f& accq) {
        const int irow  = pm * 16 + lo;
        const int jrow  = pn * 16 + lo;
        const float rqi = q_rstd ? sRQ[irow] : 1.0f;
        const float rkj = k_rstd ? sRK[jrow] : 1.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ch0           = 8 * c + 2 * hq;
            const gdn2_mmac::v2f gi = *reinterpret_cast<const gdn2_mmac::v2f*>(sG + irow * GS + ch0);
            const gdn2_mmac::v2f gr = *reinterpret_cast<const gdn2_mmac::v2f*>(sG + (pn * 16) * GS + ch0);
            const gdn2_mmac::v2f gj = *reinterpret_cast<const gdn2_mmac::v2f*>(sG + jrow * GS + ch0);
            const gdn2_mmac::v2f kb = *reinterpret_cast<const gdn2_mmac::v2f*>(sKB + irow * GS + ch0);
            const unsigned q2p      = *reinterpret_cast<const unsigned*>(sQ + irow * QS + ch0);
            const unsigned k2p      = *reinterpret_cast<const unsigned*>(sK + jrow * QS + ch0);
            const float fa0         = __builtin_amdgcn_exp2f(gi[0] - gr[0]);
            const float fa1         = __builtin_amdgcn_exp2f(gi[1] - gr[1]);
            const float fb0         = __builtin_amdgcn_exp2f(fminf(gr[0] - gj[0], kExpClamp));
            const float fb1         = __builtin_amdgcn_exp2f(fminf(gr[1] - gj[1], kExpClamp));
            const gdn2_mmac::v2f ak = {kb[0] * fa0, kb[1] * fa1};
            const gdn2_mmac::v2f aq = {bf2f(static_cast<unsigned short>(q2p)) * (rqi * fa0),
                                       bf2f(static_cast<unsigned short>(q2p >> 16)) * (rqi * fa1)};
            const gdn2_mmac::v2f bk = {bf2f(static_cast<unsigned short>(k2p)) * (rkj * fb0),
                                       bf2f(static_cast<unsigned short>(k2p >> 16)) * (rkj * fb1)};
            acck                    = __builtin_amdgcn_mmac_f32_16x16x8tf32(ak, bk, acck);
            accq                    = __builtin_amdgcn_mmac_f32_16x16x8tf32(aq, bk, accq);
        }
    };

    Slice32Regs<BF16_GBW> cur;
    load_32(0, cur);

#pragma unroll 1
    for (int s = 0; s < NS32; ++s) {
        // ---- DPP row_scan over 16 rows per wave (all 256 threads active) ----
        float sc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[e] = row_scan(get_g8<BF16_GBW>(cur.g, e) * kLog2e);
        if (lo == 15) {
            *reinterpret_cast<v4f*>(sGT + wave * 32 + 8 * hq)     = v4f{sc[0], sc[1], sc[2], sc[3]};
            *reinterpret_cast<v4f*>(sGT + wave * 32 + 8 * hq + 4) = v4f{sc[4], sc[5], sc[6], sc[7]};
        }
        lds_barrier();

        float gcv[8], kbv[8];
        {
            float carry[8], tot[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) carry[e] = tot[e] = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < 4; ++w2) {
                const v4f t0 = *reinterpret_cast<const v4f*>(sGT + w2 * 32 + 8 * hq);
                const v4f t1 = *reinterpret_cast<const v4f*>(sGT + w2 * 32 + 8 * hq + 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (w2 < wave) {
                        carry[e]     += t0[e];
                        carry[4 + e] += t1[e];
                    }
                    tot[e]     += t0[e];
                    tot[4 + e] += t1[e];
                }
            }
            u16x8 qgv, kgv;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gce                        = sc[e] + carry[e];
                const float gne                        = tot[e];
                gcv[e]                                 = gce;
                const float qq                         = bf2f(cur.q[e]) * rq;
                const float kk                         = bf2f(cur.k[e]) * rk;
                const float kbf                        = kk * get_g8<BF16_GBW>(cur.b, e);
                kbv[e]                                 = kbf;
                const float eg                         = __builtin_amdgcn_exp2f(gce);
                qgv[e]                                 = f2bf(qq * eg);
                kgv[e]                                 = f2bf(kk * __builtin_amdgcn_exp2f(gne - gce));
                sKb2T[sw64_1(32 * s + 8 * hq + e, t)] = f2bf(kbf * eg);
            }
            const std::size_t offg                 = static_cast<std::size_t>(t) * sGst + 32 * s + 8 * hq;
            *reinterpret_cast<u16x8*>(qgB + offg)  = qgv;
            *reinterpret_cast<u16x8*>(kgB + offg)  = kgv;
            if (gcB != nullptr) {
                *reinterpret_cast<v4f*>(gcB + offg)     = v4f{gcv[0], gcv[1], gcv[2], gcv[3]};
                *reinterpret_cast<v4f*>(gcB + offg + 4) = v4f{gcv[4], gcv[5], gcv[6], gcv[7]};
            }
            if (t == kC - 1) {
                *reinterpret_cast<v4f*>(glB + 32 * s + 8 * hq)     = v4f{tot[0], tot[1], tot[2], tot[3]};
                *reinterpret_cast<v4f*>(glB + 32 * s + 8 * hq + 4) = v4f{tot[4], tot[5], tot[6], tot[7]};
            }
        }

        // ---- sub16 = 0 (channels 0..15 of slice s, owned by hq < 2) ----
        if (hq < 2) {
            const int c0 = hq * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<gdn2_mmac::v2f*>(sG + t * GS + c0 + 2 * i)  = gdn2_mmac::v2f{gcv[2 * i], gcv[2 * i + 1]};
                *reinterpret_cast<gdn2_mmac::v2f*>(sKB + t * GS + c0 + 2 * i) = gdn2_mmac::v2f{kbv[2 * i], kbv[2 * i + 1]};
                *reinterpret_cast<unsigned*>(sQ + t * QS + c0 + 2 * i) =
                    static_cast<unsigned>(cur.q[2 * i]) | (static_cast<unsigned>(cur.q[2 * i + 1]) << 16);
                *reinterpret_cast<unsigned*>(sK + t * QS + c0 + 2 * i) =
                    static_cast<unsigned>(cur.k[2 * i]) | (static_cast<unsigned>(cur.k[2 * i + 1]) << 16);
            }
        }
        lds_barrier();
        gram_tile(pm0, pn0, acck0, accq0);
        gram_tile(pm1, pn1, acck1, accq1);
        if (wave < 2) gram_tile(pm2, pn2, acck2, accq2);
        lds_barrier();

        // ---- sub16 = 1 (channels 16..31 of slice s, owned by hq >= 2) ----
        if (hq >= 2) {
            const int c0 = (hq - 2) * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<gdn2_mmac::v2f*>(sG + t * GS + c0 + 2 * i)  = gdn2_mmac::v2f{gcv[2 * i], gcv[2 * i + 1]};
                *reinterpret_cast<gdn2_mmac::v2f*>(sKB + t * GS + c0 + 2 * i) = gdn2_mmac::v2f{kbv[2 * i], kbv[2 * i + 1]};
                *reinterpret_cast<unsigned*>(sQ + t * QS + c0 + 2 * i) =
                    static_cast<unsigned>(cur.q[2 * i]) | (static_cast<unsigned>(cur.q[2 * i + 1]) << 16);
                *reinterpret_cast<unsigned*>(sK + t * QS + c0 + 2 * i) =
                    static_cast<unsigned>(cur.k[2 * i]) | (static_cast<unsigned>(cur.k[2 * i + 1]) << 16);
            }
        }
        if (s + 1 < NS32) load_32(s + 1, cur);  // cur is now dead; overlaps sub16=1 Gram
        lds_barrier();
        gram_tile(pm0, pn0, acck0, accq0);
        gram_tile(pm1, pn1, acck1, accq1);
        if (wave < 2) gram_tile(pm2, pn2, acck2, accq2);
    }
    lds_barrier();  // sU is now completely free

    // ---- Phase 2: stage scaled Aqk (j <= i, upper 0) in sAqS -> coalesced 16 B global stores ----
    {
        const u16x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int it = 0; it < (kC * 8) / kIT; ++it) {
            const int e                                                = it * kIT + tid;
            *reinterpret_cast<u16x8*>(sAqS + (e >> 3) * AS + (e & 7) * 8) = z8;
        }
    }
    lds_barrier();
    auto write_aqk_tile = [&](int pm, int pn, const v4f& aq) {
        const int i = pm * 16 + lo;
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) {
            const int j = pn * 16 + hq + 4 * qd;
            if (i >= j) sAqS[i * AS + j] = f2bf(aq[qd] * scale);
        }
    };
    write_aqk_tile(pm0, pn0, accq0);
    write_aqk_tile(pm1, pn1, accq1);
    if (wave < 2) write_aqk_tile(pm2, pn2, accq2);
    lds_barrier();
    {
        uint16_t* aqkB = aqk + (row0 * HV + hv) * kC;
#pragma unroll
        for (int it = 0; it < (kC * 8) / kIT; ++it) {
            const int e   = it * kIT + tid;
            const int row = e >> 3, c8 = (e & 7) * 8;
            *reinterpret_cast<u16x8*>(aqkB + static_cast<std::size_t>(row) * HV * kC + c8) =
                *reinterpret_cast<const u16x8*>(sAqS + row * AS + c8);
        }
    }
    lds_barrier();  // sAqS is dead -> sU becomes sBlk[10*256] + sMkeep[3*256] + sTmp[3*256]

    // ---- Phase 3: store strict_tril(Akk) into 10 lower-triangular swizzled blocks sBlk (+ 3 reused M copies) ----
    auto blk_id = [](int bi, int bj) { return bi * (bi + 1) / 2 + bj; };
    auto write_m_tile = [&](int pm, int pn, const v4f& ak) {
        float* dst   = sBlk + blk_id(pm, pn) * 256;
        float* mkeep = (pn >= 1 && pm > pn) ? (sMkeep + ((pm == 2) ? 0 : pn) * 256) : nullptr;
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) {
            const int jl    = hq + 4 * qd;
            const float val = (pm > pn || lo > jl) ? ak[qd] : 0.0f;
            const int idx   = sw16_f1(lo, jl);
            dst[idx]        = val;
            if (mkeep != nullptr) mkeep[idx] = val;
        }
    };
    write_m_tile(pm0, pn0, acck0);
    write_m_tile(pm1, pn1, acck1);
    if (wave < 2) write_m_tile(pm2, pn2, acck2);
    lds_barrier();

    // ---- Diagonal 16x16 blocks of (I + M)^-1: ALL 4 WAVES IN PARALLEL (wave w owns block w) ----
    if (hq == 0) {
        const int db    = blk_id(wave, wave);
        float* const mb = sBlk + db * 256;
        const int j     = lo;
        float col[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float acc = 0.0f;
#pragma unroll
            for (int m = 0; m < i; ++m) acc += mb[sw16_f1(i, m)] * col[m];
            col[i] = (i > j) ? -acc : (i == j ? 1.0f : 0.0f);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) mb[sw16_f1(j, i)] = col[i];  // Inv_{ww}^T
    }
    lds_barrier();

    // ---- Off-diagonal 16x16 blocks (3 parallel wavefront stages, tf32 mmac, XOR-swizzled LDS) ----
    auto solve_offdiag = [&](int bi, int bj, int slot) {
        v4f acc = {0.f, 0.f, 0.f, 0.f};
        for (int bm = bj; bm < bi; ++bm) {
            const float* m_base = (bm == 0) ? (sBlk + blk_id(bi, 0) * 256) : (sMkeep + ((bi == 2) ? 0 : bm) * 256);
            const float* b_base = sBlk + blk_id(bm, bj) * 256;
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                const int off = sw16_f2(lo, 4 * k2 + hq);
                acc           = __builtin_amdgcn_mmac_f32_16x16x8tf32(*reinterpret_cast<const gdn2_mmac::v2f*>(m_base + off),
                                                                      *reinterpret_cast<const gdn2_mmac::v2f*>(b_base + off), acc);
            }
        }
        float* tmp = sTmp + slot * 256;
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) tmp[sw16_f1(hq + 4 * qd, lo)] = acc[qd];
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        v4f acc2          = {0.f, 0.f, 0.f, 0.f};
        const float* invD = sBlk + blk_id(bi, bi) * 256;  // Inv_{bi,bi}^T[k][n] = Inv_{bi,bi}[n][k]
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
            const int kk           = 8 * k2 + hq * 2;
            const gdn2_mmac::v2f b = {invD[sw16_f1(kk, lo)], invD[sw16_f1(kk + 1, lo)]};
            acc2 = __builtin_amdgcn_mmac_f32_16x16x8tf32(
                *reinterpret_cast<const gdn2_mmac::v2f*>(tmp + sw16_f2(lo, 4 * k2 + hq)), b, acc2);
        }
        float* dst = sBlk + blk_id(bi, bj) * 256;
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) dst[sw16_f1(lo, hq + 4 * qd)] = -acc2[qd];
    };
    if (wave < 3) solve_offdiag(wave + 1, wave, wave);
    lds_barrier();
    if (wave < 2) solve_offdiag(wave + 2, wave, wave);
    lds_barrier();
    if (wave == 0) solve_offdiag(3, 0, 0);
    lds_barrier();

    // ---- Phase 4: Inv A-fragments into registers + optional Akk_inv direct write ----
    v4s afr[4];
#pragma unroll
    for (int bs = 0; bs < 4; ++bs) {
        afr[bs] = v4s{0, 0, 0, 0};
        if (bs <= wave) {
            const float* bptr = sBlk + blk_id(wave, bs) * 256;
#pragma unroll
            for (int e = 0; e < 4; ++e) afr[bs][e] = f2bf(bptr[sw16_f1(hi4 + e, lo)]);
        }
    }
    if constexpr (WRITE_AKK) {
        uint16_t* akkB = akk_inv + ((row0 + t) * HV + hv) * kC;
#pragma unroll
        for (int bs = 0; bs < 4; ++bs) {
            *reinterpret_cast<u16x4*>(akkB + 16 * bs + hi4) = __builtin_bit_cast(u16x4, afr[bs]);
        }
    }

    // ---- Prefetch V-slice 0 (v, wg) while computing w = Inv @ sKb2T ----
    u16x8 vv[2];
    G8Reg<BF16_GBW> ww[2];
    auto load_v64 = [&](int u_s) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const std::size_t offv = static_cast<std::size_t>(t) * sVst + 64 * u_s + 32 * p + 8 * hq;
            vv[p]                  = *reinterpret_cast<const u16x8*>(vB + offv);
            ww[p]                  = load_g8<BF16_GBW>(wg, wOff0 + offv);
        }
    };
    load_v64(0);

    // ---- w = Inv @ kb2 -> direct 16 B register stores (no sKO staging!) ----
    {
        uint16_t* wRow = wB + static_cast<std::size_t>(t) * sGst;
#pragma unroll
        for (int P = 0; P < K / 32; ++P) {
            const int r0 = 32 * P + flp;
            const int r1 = r0 + 4;
            v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int bs = 0; bs < 4; ++bs) {
                if (bs <= wave) {
                    const int c4 = bs * 4 + hq;
                    acc0         = mmac(afr[bs], *reinterpret_cast<const v4s*>(sKb2T + sw64_4(r0, c4)), acc0);
                    acc1         = mmac(afr[bs], *reinterpret_cast<const v4s*>(sKb2T + sw64_4(r1, c4)), acc1);
                }
            }
            u16x8 ow;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ow[e]     = f2bf(acc0[e]);
                ow[4 + e] = f2bf(acc1[e]);
            }
            *reinterpret_cast<u16x8*>(wRow + 32 * P + 8 * hq) = ow;
        }
    }
    lds_barrier();  // sBlk is dead -> sU becomes double-buffered sVWT[2][64*64]

    // ---- u = Inv @ (v * wg) -> double-buffered swizzled sVWT + direct 16 B stores ----
    {
        uint16_t* uRow = uB + static_cast<std::size_t>(t) * sVst;
#pragma unroll
        for (int u_s = 0; u_s < VS; ++u_s) {
            unsigned short* sVWc = reinterpret_cast<unsigned short*>(sU) + (u_s & 1) * 4096;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sVWc[sw64_1(32 * p + 8 * hq + e, t)] = f2bf(bf2f(vv[p][e]) * get_g8<BF16_GBW>(ww[p], e));
            }
            if (u_s + 1 < VS) load_v64(u_s + 1);
            lds_barrier();
#pragma unroll
            for (int P = 0; P < 2; ++P) {
                const int r0 = 32 * P + flp;
                const int r1 = r0 + 4;
                v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int bs = 0; bs < 4; ++bs) {
                    if (bs <= wave) {
                        const int c4 = bs * 4 + hq;
                        acc0         = mmac(afr[bs], *reinterpret_cast<const v4s*>(sVWc + sw64_4(r0, c4)), acc0);
                        acc1         = mmac(afr[bs], *reinterpret_cast<const v4s*>(sVWc + sw64_4(r1, c4)), acc1);
                    }
                }
                u16x8 ou;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ou[e]     = f2bf(acc0[e]);
                    ou[4 + e] = f2bf(acc1[e]);
                }
                *reinterpret_cast<u16x8*>(uRow + 64 * u_s + 32 * P + 8 * hq) = ou;
            }
        }
    }
}

// ============================================================================ state_h
// Inter-chunk recursion, V-first h.  Differences from the scalar-decay kernel:
// the gate is already folded into kg (so v_new is not rescaled), and the state
// decay is a per-channel vector 2^gc_last[kk] applied to the fp32 registers.
// Uses asm s_barrier (no vmcnt(0) drain), XOR-swizzled LDS (0 bank conflicts,
// compact <=32 KB at BV=16/32 for 2 CTAs/CU), and direct register u/v_new I/O
// (no sU staging buffer).

template<int K, int BV>
__device__ __forceinline__ int swH_8(int row, int c8) {
    if constexpr (BV >= 32) {
        const int sw = c8 ^ ((row & 1) << 2) ^ ((row >> 3) & 3);
        return row * K + (sw << 3);
    } else {
        const int sw = c8 ^ ((row & 1) << 2) ^ ((row >> 2) & 3);
        return row * K + (sw << 3);
    }
}

template<int K, int BV, int NW>
__global__ __launch_bounds__(64 * NW) void gdn2_state_h_kernel(const uint16_t* __restrict__ kgp,
                                                               const uint16_t* __restrict__ w,
                                                               const uint16_t* __restrict__ u,
                                                               const float* __restrict__ gl, uint16_t* __restrict__ h,
                                                               uint16_t* __restrict__ v_new, int S, int HV, int V) {
    constexpr int THREADS = 64 * NW;
    constexpr int KT16 = K / 16, VT16 = BV / 16;
    constexpr int TPW    = VT16 * KT16 / NW;
    constexpr int NDT    = KT16 / 4;  // distinct k-tiles per wave: tk = wave + 4 j
    constexpr int NK8    = kC * K / 8 / THREADS;
    constexpr int HITEMS = K * (BV / 8);
    constexpr int NP_V   = (BV >= 32) ? (BV / 32) : 1;
    static_assert(NW == 4 && KT16 % 4 == 0 && (VT16 * KT16) % NW == 0, "wave split");
    static_assert(NK8 == 2 || NK8 == 4, "k packing");
    static_assert(BV == 16 || BV == 32 || BV == 64, "BV must be 16, 32, or 64");

    // Compact XOR-swizzled LDS: BV=64 -> 41.5 KB, BV=32 -> 29.2 KB (2 CTAs/CU), BV=16 -> 23.0 KB (2 CTAs/CU)
    __shared__ __align__(16) unsigned short sKT[K * 64];
    __shared__ __align__(16) unsigned short sHb[BV * K];
    __shared__ __align__(16) unsigned short sVT[BV * 64];
    __shared__ __align__(16) float sGl[K];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4;
    const int v0  = blockIdx.x * BV;
    const int bhv = blockIdx.y;
    const int b = bhv / HV, hv = bhv % HV;
    const int NT  = S / kC;
    const int pl  = 4 * (lo & 3) + (lo >> 2);
    const int flp = 8 * (lo & 3) + (lo >> 2);
    const int tw  = wave * 16 + lo;

    v4f hreg[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};

    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* uB       = u + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* vnB            = v_new + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* kB       = kgp + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const float* glB         = gl + (static_cast<std::size_t>(b) * NT * HV + hv) * K;
    const unsigned offW      = static_cast<unsigned>(tw * rowHVK + 8 * hq);
    constexpr int KTG        = kC / NK8;
    const int kt0 = (tid % KTG) * NK8, kk8 = (tid / KTG) * 8;
    const unsigned offK = static_cast<unsigned>(kt0 * rowHVK + kk8);
    const unsigned offU = static_cast<unsigned>(tw * rowHVV + (BV >= 32 ? 8 * hq : 4 * hq));

    u16x8 pa[KT16 / 2];
    u16x8 pk[NK8];
    u16x8 pu8[NP_V];
    u16x4 pu4;
    float pg          = 0.0f;
    auto prefetch_wkg = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* wc   = wB + t0 * rowHVK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(wc + offW + 32 * j);
        const uint16_t* kc = kB + t0 * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pk[r] = *reinterpret_cast<const u16x8*>(kc + offK + static_cast<unsigned>(r * rowHVK));
        // Unconditional load so SIInsertWaitcnts tracks exact vmcnt across the loop backedge (avoids vmcnt(0)).
        pg = glB[static_cast<std::size_t>(n) * HV * K + (tid & (K - 1))];
    };
    auto prefetch_u = [&](int n) {
        const uint16_t* uc = uB + static_cast<std::size_t>(n) * kC * rowHVV + offU;
        if constexpr (BV >= 32) {
#pragma unroll
            for (int P = 0; P < NP_V; ++P) pu8[P] = *reinterpret_cast<const u16x8*>(uc + 32 * P);
        } else {
            pu4 = *reinterpret_cast<const u16x4*>(uc);
        }
    };
    prefetch_wkg(0);
    prefetch_u(0);

    for (int n = 0; n < NT; ++n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const int nn         = (n + 1 < NT) ? (n + 1) : (NT - 1);

        // ---- stage chunk-start h (bf16) into swizzled sHb ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave + i * NW, tv = t / KT16, tk = t % KT16;
            const int row = tv * 16 + lo;
            const int c8  = tk * 2 + (hq >> 1);
            const int sub = (hq & 1) * 4;
            *reinterpret_cast<u16x4*>(sHb + swH_8<K, BV>(row, c8) + sub) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        if (tid < K) sGl[tid] = pg;
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];
        lds_barrier();

        // ---- transpose kg -> swizzled sKT ----
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned short* kp = sKT + sw64_1(kk8 + q, kt0);
            if constexpr (NK8 == 4) {
                *reinterpret_cast<u16x4*>(kp) = u16x4{pk[0][q], pk[1][q], pk[2][q], pk[3][q]};
            } else {
                *reinterpret_cast<unsigned*>(kp) =
                    static_cast<unsigned>(pk[0][q]) | (static_cast<unsigned>(pk[1][q]) << 16);
            }
        }
        prefetch_wkg(nn);

        // per-channel state decay of this lane's k-tiles
        v4f dv[NDT];
#pragma unroll
        for (int j = 0; j < NDT; ++j) {
            const v4f e = *reinterpret_cast<const v4f*>(sGl + (wave + 4 * j) * 16 + 4 * hq);
            dv[j]       = v4f{__builtin_amdgcn_exp2f(e[0]), __builtin_amdgcn_exp2f(e[1]),
                              __builtin_amdgcn_exp2f(e[2]), __builtin_amdgcn_exp2f(e[3])};
        }

        // ---- GEMM1: v_new[t][v] = u - sum_kk w[t][kk] h^T[v][kk] -> direct store + swizzled sVT ----
        {
            uint16_t* oc = vnB + t0 * rowHVV + offU;
            if constexpr (BV >= 32) {
#pragma unroll
                for (int P = 0; P < NP_V; ++P) {
                    const int r0 = 32 * P + flp;
                    const int r1 = r0 + 4;
                    v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int jj = 0; jj < KT16 / 2; ++jj) {
                        const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sHb + swH_8<K, BV>(r0, 4 * jj + hq));
                        const u16x8 bb1 = *reinterpret_cast<const u16x8*>(sHb + swH_8<K, BV>(r1, 4 * jj + hq));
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
                        const unsigned short xb                    = f2bf(bf2f(pu8[P][e]) - (e < 4 ? acc0[e] : acc1[e - 4]));
                        o[e]                                       = xb;
                        sVT[sw64_1(32 * P + 8 * hq + e, tw)]       = xb;
                    }
                    *reinterpret_cast<u16x8*>(oc + 32 * P) = o;
                }
            } else {
                v4f acc0 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const u16x8 bb = *reinterpret_cast<const u16x8*>(sHb + swH_8<K, BV>(pl, 4 * jj + hq));
                    acc0           = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 0, 1, 2, 3)),
                        __builtin_bit_cast(v4s, __builtin_shufflevector(bb, bb, 0, 1, 2, 3)), acc0);
                    acc0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 4, 5, 6, 7)),
                        __builtin_bit_cast(v4s, __builtin_shufflevector(bb, bb, 4, 5, 6, 7)), acc0);
                }
                u16x4 o4;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned short xb            = f2bf(bf2f(pu4[e]) - acc0[e]);
                    o4[e]                              = xb;
                    sVT[sw64_1(4 * hq + e, tw)]        = xb;
                }
                *reinterpret_cast<u16x4*>(oc) = o4;
            }
        }
        prefetch_u(nn);

        // ---- h (chunk-start state), V-first rows out of swizzled sHb ----
        {
            uint16_t* hc =
                h + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
            if constexpr (HITEMS >= THREADS) {
                constexpr int NH8 = HITEMS / THREADS;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int e = tid + r * THREADS, vr = e / (K / 8), c8 = e % (K / 8);
                    *reinterpret_cast<u16x8*>(hc + vr * K + c8 * 8) =
                        *reinterpret_cast<const u16x8*>(sHb + swH_8<K, BV>(vr, c8));
                }
            } else {
                if (tid < HITEMS) {
                    const int vr = tid / (K / 8), c8 = tid % (K / 8);
                    *reinterpret_cast<u16x8*>(hc + vr * K + c8 * 8) =
                        *reinterpret_cast<const u16x8*>(sHb + swH_8<K, BV>(vr, c8));
                }
            }
        }

        lds_barrier();

        // ---- GEMM2: h^T[v][kk] = 2^gc_last[kk] h^T + sum_t vT[v][t] kgT[kk][t] ----
        {
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                const int t = wave + i * NW, tv = t / KT16, tk = t % KT16;
                const int ar = tv * 16 + lo;
                const int br = tk * 16 + pl;
                v4f acc      = hreg[i] * dv[(i % NDT)];
#pragma unroll
                for (int k0 = 0; k0 < kC; k0 += 16) {
                    const int c4 = (k0 >> 2) + hq;
                    acc          = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        *reinterpret_cast<const v4s*>(sVT + sw64_4(ar, c4)),
                        *reinterpret_cast<const v4s*>(sKT + sw64_4(br, c4)), acc);
                }
                hreg[i] = acc;
            }
        }
    }
}

// ============================================================================ chunk_o
// o = scale qg h + Aqk v_new for one 64-row chunk.  Wave w owns rows 16w..16w+15.
// Aqk (already masked and scaled) is the A operand of Aqk.v_new straight from
// global; qg is the A operand of qg.h.  See the scalar-decay kernel for the
// block-order / staging rationale: hv fastest, whole V per block, h via LDS.
constexpr int kCoVB = 32;
constexpr int kCoNP = 4;
constexpr int kCoOG = 2;

template<int K, int VB, int NP, int OG>
__global__ __launch_bounds__(kThreads) void gdn2_chunk_o_kernel(
    const uint16_t* __restrict__ qgp, const uint16_t* __restrict__ aqk, const uint16_t* __restrict__ vn,
    const uint16_t* __restrict__ h, uint16_t* __restrict__ o, int S, int HV, int V, float scale) {
    constexpr int KT16 = K / 16, VT16 = VB / 16, BV = VB * NP;
    constexpr int VS = kC + 4, HS = K + 4, OS = OG * VB + 4;
    constexpr int HPER = K / 8, NH = (VB * HPER + kThreads - 1) / kThreads;
    constexpr int VPER = VB / 8, NV = (kC * VPER + kThreads - 1) / kThreads;
    constexpr int OPER = OG * VB / 8;
    constexpr int HSZ  = (VB * HS > kC * OS) ? VB * HS : kC * OS;
    static_assert(NP % OG == 0, "output groups tile the passes");
    constexpr int BUF = HSZ + VB * VS;
    __shared__ __align__(16) unsigned short sBuf[BUF];
    unsigned short* const sH  = sBuf;
    unsigned short* const sVT = sBuf + HSZ;
    unsigned short* const sO  = sH;

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int NT = S / kC, nvb = V / BV;
    int id        = blockIdx.x;
    const int hv  = id % HV;
    id           /= HV;
    const int v0  = (id % nvb) * BV;
    id           /= nvb;
    const int n = id % NT, b = id / NT;
    const std::size_t row0 = static_cast<std::size_t>(b) * S + n * kC;
    const int tm = wave, tr = tm * 16 + lo;
    const int fl       = 4 * (lo & 3) + (lo >> 2);
    const uint16_t* qB = qgp + (row0 * HV + hv) * K + hi4;
    const uint16_t* aB = aqk + (row0 * HV + hv) * kC + hi4;
    const uint16_t* hB =
        h + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
    const uint16_t* vB = vn + (row0 * HV + hv) * V + v0;

    // ---- every global load of the prologue is issued before the first wait ----
    u16x8 xh[NP][NH], xv[NP][NV];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            const int e = tid + i * kThreads;
            if (NH * kThreads == VB * HPER || e < VB * HPER)
                xh[j][i] = *reinterpret_cast<const u16x8*>(hB + static_cast<std::size_t>(j * VB + e / HPER) * K +
                                                           (e % HPER) * 8);
        }
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int e = tid + i * kThreads;
            if (NV * kThreads == kC * VPER || e < kC * VPER)
                xv[j][i] = *reinterpret_cast<const u16x8*>(vB + static_cast<std::size_t>(e / VPER) * HV * V + j * VB +
                                                           (e % VPER) * 8);
        }
    }
    v4s qa[KT16];
#pragma unroll
    for (int tk = 0; tk < KT16; ++tk)
        qa[tk] = *reinterpret_cast<const v4s*>(qB + static_cast<std::size_t>(tr) * HV * K + 16 * tk);
    v4s af[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        af[ts] = v4s{0, 0, 0, 0};
        if (ts <= tm) af[ts] = *reinterpret_cast<const v4s*>(aB + static_cast<std::size_t>(tr) * HV * kC + 16 * ts);
    }

    auto store_pass = [&](int j) {
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            const int e = tid + i * kThreads;
            if (NH * kThreads == VB * HPER || e < VB * HPER) {
                const int vr = e / HPER, c = (e % HPER) * 8;
                *reinterpret_cast<u16x4*>(sH + vr * HS + c) = u16x4{xh[j][i][0], xh[j][i][1], xh[j][i][2], xh[j][i][3]};
                *reinterpret_cast<u16x4*>(sH + vr * HS + c + 4) =
                    u16x4{xh[j][i][4], xh[j][i][5], xh[j][i][6], xh[j][i][7]};
            }
        }
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int e = tid + i * kThreads;
            if (NV * kThreads == kC * VPER || e < kC * VPER) {
                const int s = e / VPER, c = (e % VPER) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) sVT[(c + r) * VS + s] = xv[j][i][r];
            }
        }
    };
    store_pass(0);
    __syncthreads();

    uint16_t* oB = o + (row0 * HV + hv) * V + v0;
    v4f og[OG][VT16];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        if (j > 0) {
            store_pass(j);
            __syncthreads();
        }
#pragma unroll
        for (int tv = 0; tv < VT16; ++tv) {
            const unsigned short* hp = sH + (tv * 16 + fl) * HS + hi4;
            v4f acc                  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int tk = 0; tk < KT16; ++tk) acc = mmac(qa[tk], *reinterpret_cast<const v4s*>(hp + 16 * tk), acc);
            og[j % OG][tv] = acc * scale;
        }
#pragma unroll
        for (int tv = 0; tv < VT16; ++tv) {
            const unsigned short* bp = sVT + (tv * 16 + fl) * VS + hi4;
#pragma unroll
            for (int ts = 0; ts < 4; ++ts)
                if (ts <= tm)
                    og[j % OG][tv] = mmac(af[ts], *reinterpret_cast<const v4s*>(bp + ts * 16), og[j % OG][tv]);
        }
        __syncthreads();
        if (j % OG == OG - 1) {
#pragma unroll
            for (int gq = 0; gq < OG; ++gq)
#pragma unroll
                for (int tv = 0; tv < VT16; ++tv)
                    *reinterpret_cast<u16x4*>(sO + tr * OS + gq * VB + tv * 16 + hi4) =
                        u16x4{f2bf(og[gq][tv][0]), f2bf(og[gq][tv][1]), f2bf(og[gq][tv][2]), f2bf(og[gq][tv][3])};
            __builtin_amdgcn_wave_barrier();
#pragma unroll
            for (int e = lane; e < 16 * OPER; e += 64) {
                const int rr = tm * 16 + e / OPER, c = (e % OPER) * 8;
                const u16x4 x0 = *reinterpret_cast<const u16x4*>(sO + rr * OS + c);
                const u16x4 x1 = *reinterpret_cast<const u16x4*>(sO + rr * OS + c + 4);
                *reinterpret_cast<u16x8*>(oB + static_cast<std::size_t>(rr) * HV * V + (j + 1 - OG) * VB + c) =
                    u16x8{x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
            }
            __builtin_amdgcn_wave_barrier();
            if (j + 1 < NP) __syncthreads();
        }
    }
}

constexpr int kMinS = 512;

std::size_t align256(std::size_t x) { return (x + 255) / 256 * 256; }

struct Ws {
    std::size_t w, u, kg, qg, aqk, h, vn, gl, total;
};

Ws layout(int B, int S, int HV, int K, int V) {
    const std::size_t rows = static_cast<std::size_t>(B) * S * HV;
    const std::size_t NT   = S / kC;
    Ws l{};
    std::size_t off = 0;
    auto take       = [&](std::size_t bytes) {
        std::size_t o  = off;
        off           += align256(bytes);
        return o;
    };
    l.w     = take(rows * K * 2);
    l.u     = take(rows * V * 2);
    l.kg    = take(rows * K * 2);
    l.qg    = take(rows * K * 2);
    l.aqk   = take(rows * kC * 2);
    l.h     = take(static_cast<std::size_t>(B) * NT * HV * V * K * 2);
    l.vn    = take(rows * V * 2);
    l.gl    = take(static_cast<std::size_t>(B) * NT * HV * K * 4);
    l.total = off;
    return l;
}

bool kv_ok(int K, int V) { return (K == 64 || K == 128) && (V == 64 || V == 128); }

}  // namespace

extern "C" int flash_train_gdn2_chunk_shape_supported(int S, int H, int HV, int K, int V) {
    return S >= kMinS && S % kC == 0 && H > 0 && HV > 0 && HV % H == 0 && kv_ok(K, V) ? 1 : 0;
}

extern "C" size_t flash_train_gdn2_chunk_workspace_bytes(int B, int S, int HV, int K, int V) {
    if (B <= 0 || S <= 0 || S % kC || HV <= 0 || !kv_ok(K, V)) return 0;
    return layout(B, S, HV, K, V).total;
}

extern "C" int flash_train_gdn2_intra_bf16(const FlashTrainGDN2IntraArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->v || !a->g || !a->b || !a->wg || !a->w || !a->u || !a->kg || !a->qg || !a->aqk ||
        !a->gclast)
        return 1;
    if (a->B <= 0 || a->S % kC || a->S <= 0 || a->HV % a->H || !kv_ok(a->K, a->V)) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((a->S / kC) * a->B * a->HV));
#define L_ONE(KK, VV, WA, BF)                                                                                          \
    hipLaunchKernelGGL((gdn2_intra_kernel<KK, VV, WA, BF>), grid, dim3(kIT), 0, st, a->q, a->k, a->v,                  \
                       static_cast<const void*>(a->g), static_cast<const void*>(a->b),                                 \
                       static_cast<const void*>(a->wg), a->q_rstd, a->k_rstd, a->w, a->u, a->kg, a->qg, a->aqk,        \
                       a->gclast, a->gc, WA ? a->akk_inv : nullptr, a->S, a->H, a->HV, a->scale)
#define L(KK, VV)                                                                                                      \
    if (a->K == KK && a->V == VV) {                                                                                    \
        if (a->akk_inv) {                                                                                              \
            if (a->gbw_bf16)                                                                                           \
                L_ONE(KK, VV, true, true);                                                                             \
            else                                                                                                       \
                L_ONE(KK, VV, true, false);                                                                            \
        } else {                                                                                                       \
            if (a->gbw_bf16)                                                                                           \
                L_ONE(KK, VV, false, true);                                                                            \
            else                                                                                                       \
                L_ONE(KK, VV, false, false);                                                                           \
        }                                                                                                              \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                                \
    }
    L(128, 128)
    L(64, 128)
    L(128, 64)
    L(64, 64)
#undef L
#undef L_ONE
    return 2;
}

extern "C" int flash_train_gdn2_state_h_bf16(const FlashTrainGDN2StateHArgs* a, void* stream) {
    if (!a || !a->kg || !a->w || !a->u || !a->gclast || !a->h || !a->v_new) return 1;
    if (a->B <= 0 || a->S <= 0 || a->S % kC || a->V % 16 || !kv_ok(a->K, a->V)) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int bhv  = a->B * a->HV;
    int bv         = (bhv <= 8) ? 16 : 32;
    if (const char* env = std::getenv("FTRAIN_GDN2_BV")) {
        const int forced = std::atoi(env);
        if ((forced == 16 || forced == 32 || forced == 64) && a->V % forced == 0) bv = forced;
    }
    if (a->V % bv != 0) bv = (a->V % 32 == 0) ? 32 : 16;
    const dim3 grid(a->V / bv, bhv);
#define L_BV(KK, BBV)                                                                                               \
    hipLaunchKernelGGL((gdn2_state_h_kernel<KK, BBV, 4>), grid, dim3(256), 0, st, a->kg, a->w, a->u, a->gclast,     \
                       a->h, a->v_new, a->S, a->HV, a->V)
#define L(KK)                                                                                                       \
    if (a->K == KK) {                                                                                               \
        if (bv == 16)                                                                                               \
            L_BV(KK, 16);                                                                                           \
        else if (bv == 32)                                                                                          \
            L_BV(KK, 32);                                                                                           \
        else                                                                                                        \
            L_BV(KK, 64);                                                                                           \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                             \
    }
    L(128)
    L(64)
#undef L
#undef L_BV
    return 2;
}

extern "C" int flash_train_gdn2_chunk_o_bf16(const FlashTrainGDN2ChunkOArgs* a, void* stream) {
    if (!a || !a->qg || !a->aqk || !a->v_new || !a->h || !a->o) return 1;
    if (a->B <= 0 || a->S <= 0 || a->S % kC || a->V % (kCoVB * 2) || !kv_ok(a->K, a->V)) return 2;
    hipStream_t st  = static_cast<hipStream_t>(stream);
    const bool wide = a->V % (kCoVB * kCoNP) == 0;
    const int bv    = wide ? kCoVB * kCoNP : kCoVB * 2;
    const dim3 grid(static_cast<unsigned>((a->V / bv) * (a->S / kC) * a->B * a->HV));
#define CO_LAUNCH(KK, NPP)                                                                                       \
    hipLaunchKernelGGL((gdn2_chunk_o_kernel<KK, kCoVB, NPP, kCoOG>), grid, dim3(kThreads), 0, st, a->qg, a->aqk, \
                       a->v_new, a->h, a->o, a->S, a->HV, a->V, a->scale)
    if (a->K == 128) {
        if (wide)
            CO_LAUNCH(128, kCoNP);
        else
            CO_LAUNCH(128, 2);
    } else if (a->K == 64) {
        if (wide)
            CO_LAUNCH(64, kCoNP);
        else
            CO_LAUNCH(64, 2);
    } else {
        return 2;
    }
#undef CO_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

extern "C" int flash_train_gdn2_chunk_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                                   const float* g, const float* b, const float* wg, uint16_t* out,
                                                   int B, int S, int H, int HV, int K, int V, float scale,
                                                   void* workspace, size_t workspace_bytes, void* stream) {
    if (!q || !k || !v || !g || !b || !wg || !out || !workspace) return 1;
    if (B <= 0 || !flash_train_gdn2_chunk_shape_supported(S, H, HV, K, V)) return 2;
    const Ws l = layout(B, S, HV, K, V);
    if (workspace_bytes < l.total) return 4;
    char* ws = static_cast<char*>(workspace);
    FlashTrainGDN2IntraArgs ia{};
    ia.q      = q;
    ia.k      = k;
    ia.v      = v;
    ia.g      = g;
    ia.b      = b;
    ia.wg     = wg;
    ia.w      = reinterpret_cast<uint16_t*>(ws + l.w);
    ia.u      = reinterpret_cast<uint16_t*>(ws + l.u);
    ia.kg     = reinterpret_cast<uint16_t*>(ws + l.kg);
    ia.qg     = reinterpret_cast<uint16_t*>(ws + l.qg);
    ia.aqk    = reinterpret_cast<uint16_t*>(ws + l.aqk);
    ia.gclast = reinterpret_cast<float*>(ws + l.gl);
    ia.gc     = nullptr;
    ia.B      = B;
    ia.S      = S;
    ia.H      = H;
    ia.HV     = HV;
    ia.K      = K;
    ia.V      = V;
    ia.scale  = scale;
    int rc    = flash_train_gdn2_intra_bf16(&ia, stream);
    if (rc) return rc;
    FlashTrainGDN2StateHArgs sa{};
    sa.kg     = ia.kg;
    sa.w      = ia.w;
    sa.u      = ia.u;
    sa.gclast = ia.gclast;
    sa.h      = reinterpret_cast<uint16_t*>(ws + l.h);
    sa.v_new  = reinterpret_cast<uint16_t*>(ws + l.vn);
    sa.B      = B;
    sa.S      = S;
    sa.H      = H;
    sa.HV     = HV;
    sa.K      = K;
    sa.V      = V;
    rc        = flash_train_gdn2_state_h_bf16(&sa, stream);
    if (rc) return rc;
    FlashTrainGDN2ChunkOArgs oa{};
    oa.qg    = ia.qg;
    oa.aqk   = ia.aqk;
    oa.v_new = sa.v_new;
    oa.h     = sa.h;
    oa.o     = out;
    oa.B     = B;
    oa.S     = S;
    oa.H     = H;
    oa.HV    = HV;
    oa.K     = K;
    oa.V     = V;
    oa.scale = scale;
    return flash_train_gdn2_chunk_o_bf16(&oa, stream);
}

namespace {

struct WsSave {
    std::size_t w, u, kg, qg, aqk, h, vn, gl, q_rstd, k_rstd, total;
};

WsSave layout_save(int B, int S, int H, int HV, int K, int V, bool save_h, bool save_aqk, bool save_full,
                   bool alloc_rstd) {
    const std::size_t rows  = static_cast<std::size_t>(B) * S * HV;
    const std::size_t rowsh = static_cast<std::size_t>(B) * S * H;
    const std::size_t NT    = S / kC;
    WsSave l{};
    std::size_t off = 0;
    auto take       = [&](std::size_t bytes) {
        std::size_t o  = off;
        off           += align256(bytes);
        return o;
    };
    if (!save_full) l.w = take(rows * K * 2);
    l.u = take(rows * V * 2);
    if (!save_full) {
        l.kg = take(rows * K * 2);
        l.qg = take(rows * K * 2);
        l.vn = take(rows * V * 2);
        l.gl = take(static_cast<std::size_t>(B) * NT * HV * K * 4);
    }
    if (!save_aqk) l.aqk = take(rows * kC * 2);
    if (!save_h) l.h = take(static_cast<std::size_t>(B) * NT * HV * V * K * 2);
    if (alloc_rstd) {
        l.q_rstd = take(rowsh * 4);
        l.k_rstd = take(rowsh * 4);
    }
    l.total = off;
    return l;
}

}  // namespace

extern "C" size_t flash_train_gdn2_chunk_forward_save_workspace_bytes(int B, int S, int H, int HV, int K, int V,
                                                                      int save_h, int save_aqk, int save_full,
                                                                      int alloc_rstd) {
    if (B <= 0 || S <= 0 || S % kC || H <= 0 || HV <= 0 || HV % H || !kv_ok(K, V)) return 0;
    return layout_save(B, S, H, HV, K, V, save_h != 0, save_aqk != 0, save_full != 0, alloc_rstd != 0).total;
}

extern "C" int flash_train_gdn2_chunk_forward_save_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                                        const void* g, const void* b, const void* wg, uint16_t* out,
                                                        uint16_t* h_out, uint16_t* aqk_out, uint16_t* akk_inv_out,
                                                        uint16_t* vn_out, uint16_t* w_out, uint16_t* kg_out,
                                                        uint16_t* qg_out, float* gclast_out, float* q_rstd_out,
                                                        float* k_rstd_out, int B, int S, int H, int HV, int K, int V,
                                                        float scale, int gbw_bf16, int l2norm_qk, void* workspace,
                                                        size_t workspace_bytes, void* stream) {
    if (!q || !k || !v || !g || !b || !wg || !out || !workspace) return 1;
    if (B <= 0 || !flash_train_gdn2_chunk_shape_supported(S, H, HV, K, V)) return 2;
    const bool save_full  = vn_out && w_out && kg_out && qg_out && gclast_out;
    const bool alloc_rstd = (l2norm_qk != 0) && !(q_rstd_out && k_rstd_out);
    const WsSave l = layout_save(B, S, H, HV, K, V, h_out != nullptr, aqk_out != nullptr, save_full, alloc_rstd);
    if (workspace_bytes < l.total) return 4;
    char* ws = static_cast<char*>(workspace);
    auto U16 = [&](std::size_t o) { return reinterpret_cast<uint16_t*>(ws + o); };
    auto F32 = [&](std::size_t o) { return reinterpret_cast<float*>(ws + o); };

    float* qr_ptr = nullptr;
    float* kr_ptr = nullptr;
    if (l2norm_qk != 0) {
        qr_ptr                = q_rstd_out ? q_rstd_out : F32(l.q_rstd);
        kr_ptr                = k_rstd_out ? k_rstd_out : F32(l.k_rstd);
        const std::size_t rsh = static_cast<std::size_t>(B) * S * H;
        hipStream_t st        = static_cast<hipStream_t>(stream);
        if (K == 128) {
            constexpr int RPB = kThreads / 16;
            hipLaunchKernelGGL((gdn2_qk_rstd_kernel<128>),
                               dim3(static_cast<unsigned>((rsh + RPB - 1) / RPB)), dim3(kThreads), 0, st, q, k,
                               qr_ptr, kr_ptr, rsh);
        } else {
            constexpr int RPB = kThreads / 8;
            hipLaunchKernelGGL((gdn2_qk_rstd_kernel<64>),
                               dim3(static_cast<unsigned>((rsh + RPB - 1) / RPB)), dim3(kThreads), 0, st, q, k,
                               qr_ptr, kr_ptr, rsh);
        }
        if (hipGetLastError() != hipSuccess) return 5;
    }

    FlashTrainGDN2IntraArgs ia{};
    ia.q        = q;
    ia.k        = k;
    ia.v        = v;
    ia.g        = static_cast<const float*>(g);
    ia.b        = static_cast<const float*>(b);
    ia.wg       = static_cast<const float*>(wg);
    ia.w        = save_full ? w_out : U16(l.w);
    ia.u        = U16(l.u);
    ia.kg       = save_full ? kg_out : U16(l.kg);
    ia.qg       = save_full ? qg_out : U16(l.qg);
    ia.aqk      = aqk_out ? aqk_out : U16(l.aqk);
    ia.gclast   = save_full ? gclast_out : F32(l.gl);
    ia.gc       = nullptr;
    ia.B        = B;
    ia.S        = S;
    ia.H        = H;
    ia.HV       = HV;
    ia.K        = K;
    ia.V        = V;
    ia.scale    = scale;
    ia.akk_inv  = akk_inv_out;
    ia.gbw_bf16 = gbw_bf16;
    ia.q_rstd   = qr_ptr;
    ia.k_rstd   = kr_ptr;
    int rc      = flash_train_gdn2_intra_bf16(&ia, stream);
    if (rc) return rc;

    FlashTrainGDN2StateHArgs sa{};
    sa.kg     = ia.kg;
    sa.w      = ia.w;
    sa.u      = ia.u;
    sa.gclast = ia.gclast;
    sa.h      = h_out ? h_out : U16(l.h);
    sa.v_new  = save_full ? vn_out : U16(l.vn);
    sa.B      = B;
    sa.S      = S;
    sa.H      = H;
    sa.HV     = HV;
    sa.K      = K;
    sa.V      = V;
    rc        = flash_train_gdn2_state_h_bf16(&sa, stream);
    if (rc) return rc;

    FlashTrainGDN2ChunkOArgs oa{};
    oa.qg    = ia.qg;
    oa.aqk   = ia.aqk;
    oa.v_new = sa.v_new;
    oa.h     = sa.h;
    oa.o     = out;
    oa.B     = B;
    oa.S     = S;
    oa.H     = H;
    oa.HV    = HV;
    oa.K     = K;
    oa.V     = V;
    oa.scale = scale;
    return flash_train_gdn2_chunk_o_bf16(&oa, stream);
}
