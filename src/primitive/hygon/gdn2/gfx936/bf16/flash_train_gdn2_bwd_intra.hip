// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// B4 of the GDN-2 chunked backward: intra-chunk back-propagation + epilogue (FLA chunk_gdn2_bwd_intra +
// chunk_local_cumsum(reverse) + GQA group sum + dtype casts).
//
// Forward intra defines (per v-head, chunk-local rows t,s, channel kk, gc = chunk cumsum of g/ln2):
//     Aqk[t][s] = scale sum_kk q[t,kk] k[s,kk] E[t,s,kk]      (s <= t)
//     Akk[t][s] =       sum_kk (k b)[t,kk] k[s,kk] E[t,s,kk]  (s <  t),   E = 2^(gc_t - gc_s)
// With dAqk (B1, scale included) and dAkk (B3) the gradients through them are
//     dq2[t]  = sum_{s<=t} dAqk[t][s] k[s] E          D2[t] = sum_{s<t} dAkk[t][s] k[s] E
//     dkt[s]  = sum_{t>=s} dAqk[t][s] q[t] E + sum_{t>s} dAkk[t][s] (k b)[t] E
//     dq = dq_in + dq2             dk = dk_in + D2 b + dkt        db = db_in + D2 k
//     dgp = dg_in + q dq2 + (D2 b - dkt) k                        dg[t] = sum_{t' >= t, same chunk} dgp[t']
// dg is the gradient w.r.t. the natural-log g: d/dgc of 2^x carries ln2, gc = log2e * cumsum(g), ln2*log2e = 1,
// so no unit factor appears (FLA does the same: reverse cumsum, no scale).
//
// GQA (HV != H): the kernel is one block per (chunk, v-head); dq,dk are then written in place as fp32 over
// dq_in/dk_in ([B,S,HV,K]) and a second tiny kernel sums the HV/H heads of each key head in a fixed order into
// the bf16 dq,dk [B,S,H,K] (deterministic, no atomics).  With HV == H the first kernel writes the bf16 outputs directly.
//
// Per-channel decay as GEMM (forward intra's decay split, transposed).  The reference row r is the first row of
// the 16-row sub-block of the contracted index, so every applied exponent is <= 0 or bounded by 15 steps of decay
// (the >= 1 factor is clamped at 2^kExpClamp).  tf32 operands (fp32 dA, fp32 products).
//   wave w owns the 16 output rows of sub-block w for BOTH products:
//   dq2/D2 : tiles (w, tn<=w), contraction over s:  mmac(dA[t][s], k[s] 2^(gc_r(tn)-gc_s)), epilogue 2^(gc_t-gc_r(tn))
//   dkt    : tiles (tm>=w, w), contraction over t:  mmac(dA^T[s][t], q[t]/kb[t] 2^(gc_t-gc_r(w))), epilogue 2^(gc_r(w)-gc_s)
// Channels are processed 16 at a time; the mmac B-column n holds channel 4(n&3)+(n>>2), so a lane's D fragment is
// 4 consecutive channels (16 B fp32 global I/O, 4 lanes cover 64 contiguous bytes of a row).
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../common/flash_train_gdn2_bwd.h"
#include "../common/gdn2_chunk_mmac.h"

namespace {

using gdn2_mmac::bf2f;
using gdn2_mmac::f2bf;
using gdn2_mmac::u16x4;
using gdn2_mmac::v2f;
using gdn2_mmac::v4f;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC          = 64;
constexpr int kThreads    = 256;
constexpr int kStr        = 20;  // LDS row stride (floats) of the [64][16] slab tiles
constexpr int kAS         = 68;  // LDS row stride (floats) of the [64][64] dAqk/dAkk transpose tile (0 bank conflicts)
constexpr float kLog2e    = 1.4426950408889634f;
constexpr float kExpClamp = 120.0f;

// Block barrier waiting for LDS only: the __syncthreads builtin makes LLVM drain vmcnt (the prefetch) on gfx936.
__device__ __forceinline__ void lds_barrier() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0xC07F);
    asm volatile("s_barrier" ::: "memory");
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }

template<int CTRL>
__device__ __forceinline__ float dpp_f(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xF, 0xF, false));
}
// Inclusive prefix sum over the 16 lanes of a DPP row.
__device__ __forceinline__ float row_scan(float x) {
    x += dpp_f<0x111>(x);
    x += dpp_f<0x112>(x);
    x += dpp_f<0x114>(x);
    x += dpp_f<0x118>(x);
    return x;
}
// Inclusive suffix sum (sum over lanes >= this lane) over the 16 lanes of a DPP row.
__device__ __forceinline__ float row_scan_rev(float x) {
    x += dpp_f<0x101>(x);
    x += dpp_f<0x102>(x);
    x += dpp_f<0x104>(x);
    x += dpp_f<0x108>(x);
    return x;
}

template<bool BF16_GBW>
struct Slab {
    using GVec = std::conditional_t<BF16_GBW, u16x4, v4f>;
    GVec g, b;
    u16x4 q, k;
};

template<bool BF16_GBW>
struct SlabPair {
    u16x8 g, b, q, k;
};

template<>
struct SlabPair<false> {
    v4f ge, go, be, bo;
    u16x8 q, k;
};

template<bool BF16_GBW>
__device__ __forceinline__ v4f unpack_f4(std::conditional_t<BF16_GBW, u16x4, v4f> x) {
    if constexpr (BF16_GBW)
        return v4f{bf2f(x[0]), bf2f(x[1]), bf2f(x[2]), bf2f(x[3])};
    else
        return x;
}

__device__ __forceinline__ void pack_f4_bf2(v4f v, uint32_t& lo2, uint32_t& hi2) {
    lo2 = static_cast<uint32_t>(f2bf(v[0])) | (static_cast<uint32_t>(f2bf(v[1])) << 16);
    hi2 = static_cast<uint32_t>(f2bf(v[2])) | (static_cast<uint32_t>(f2bf(v[3])) << 16);
}

__device__ __forceinline__ u16x4 unpack_u32x2(uint32_t lo2, uint32_t hi2) {
    return u16x4{static_cast<uint16_t>(lo2), static_cast<uint16_t>(lo2 >> 16), static_cast<uint16_t>(hi2),
                 static_cast<uint16_t>(hi2 >> 16)};
}

// Convergent 2-slab <-> 8-ch u16x8 shuffle across the 4 quarter-waves (hq = 0..3) of the same row (lo = 0..15).
// Input x at lane hq holds channels [8*hq .. 8*hq+7] of a 32-ch pair; outputs hold 4 channels per lane for even/odd
// 16-ch slabs: even_out[hq] = [4*hq..4*hq+3], odd_out[hq] = [16+4*hq..16+4*hq+3].
__device__ __forceinline__ void unpack_pair_u16x8(u16x8 x, int hq, int lo, u16x4& even_out, u16x4& odd_out) {
    const uint32_t a0  = static_cast<uint32_t>(x[0]) | (static_cast<uint32_t>(x[1]) << 16);
    const uint32_t a1  = static_cast<uint32_t>(x[2]) | (static_cast<uint32_t>(x[3]) << 16);
    const uint32_t b0  = static_cast<uint32_t>(x[4]) | (static_cast<uint32_t>(x[5]) << 16);
    const uint32_t b1  = static_cast<uint32_t>(x[6]) | (static_cast<uint32_t>(x[7]) << 16);
    const int src_e    = (hq >> 1) * 16 + lo;
    const int src_o    = (2 + (hq >> 1)) * 16 + lo;
    const uint32_t ea0 = __shfl(a0, src_e);
    const uint32_t ea1 = __shfl(a1, src_e);
    const uint32_t eb0 = __shfl(b0, src_e);
    const uint32_t eb1 = __shfl(b1, src_e);
    const uint32_t oa0 = __shfl(a0, src_o);
    const uint32_t oa1 = __shfl(a1, src_o);
    const uint32_t ob0 = __shfl(b0, src_o);
    const uint32_t ob1 = __shfl(b1, src_o);
    even_out           = unpack_u32x2((hq & 1) ? eb0 : ea0, (hq & 1) ? eb1 : ea1);
    odd_out            = unpack_u32x2((hq & 1) ? ob0 : oa0, (hq & 1) ? ob1 : oa1);
}

// Exact inverse of unpack_pair_u16x8: packs even (e0,e1) and odd (o0,o1) 16-ch slabs into u16x8 at [8*hq .. 8*hq+7].
__device__ __forceinline__ u16x8 pack_pair_u16x8(uint32_t e0, uint32_t e1, uint32_t o0, uint32_t o1, int hq, int lo) {
    const int src_a    = ((hq & 1) * 2) * 16 + lo;
    const int src_b    = ((hq & 1) * 2 + 1) * 16 + lo;
    const uint32_t ea0 = __shfl(e0, src_a);
    const uint32_t ea1 = __shfl(e1, src_a);
    const uint32_t eb0 = __shfl(e0, src_b);
    const uint32_t eb1 = __shfl(e1, src_b);
    const uint32_t oa0 = __shfl(o0, src_a);
    const uint32_t oa1 = __shfl(o1, src_a);
    const uint32_t ob0 = __shfl(o0, src_b);
    const uint32_t ob1 = __shfl(o1, src_b);
    const uint32_t a0  = (hq < 2) ? ea0 : oa0;
    const uint32_t a1  = (hq < 2) ? ea1 : oa1;
    const uint32_t b0  = (hq < 2) ? eb0 : ob0;
    const uint32_t b1  = (hq < 2) ? eb1 : ob1;
    return u16x8{static_cast<uint16_t>(a0), static_cast<uint16_t>(a0 >> 16), static_cast<uint16_t>(a1),
                 static_cast<uint16_t>(a1 >> 16), static_cast<uint16_t>(b0), static_cast<uint16_t>(b0 >> 16),
                 static_cast<uint16_t>(b1), static_cast<uint16_t>(b1 >> 16)};
}

template<bool AS_BF16>
struct P4Reg {
    using Vec = std::conditional_t<AS_BF16, u16x4, v4f>;
    Vec raw;
};

template<bool AS_BF16>
__device__ __forceinline__ P4Reg<AS_BF16> load_p4(const float* base, std::size_t elem_off) {
    P4Reg<AS_BF16> r;
    if constexpr (AS_BF16)
        r.raw = *reinterpret_cast<const u16x4*>(reinterpret_cast<const uint16_t*>(base) + elem_off);
    else
        r.raw = *reinterpret_cast<const v4f*>(base + elem_off);
    return r;
}

template<bool AS_BF16>
__device__ __forceinline__ float get_p4(const P4Reg<AS_BF16>& r, int i) {
    if constexpr (AS_BF16)
        return bf2f(r.raw[i]);
    else
        return r.raw[i];
}

template<int K, bool F32OUT, bool BF16_GBW, bool DG_BF16, bool L2NORM, int PMODE>
__global__ __launch_bounds__(kThreads) void gdn2_bwd_intra_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const void* __restrict__ g,
    const void* __restrict__ bg, const float* __restrict__ dAqk, const float* __restrict__ dAkk,
    const float* __restrict__ q_rstd, const float* __restrict__ k_rstd, float* dq_in, float* dk_in,
    const float* __restrict__ db_in, const float* dg_in, uint16_t* __restrict__ dq, uint16_t* __restrict__ dk,
    uint16_t* __restrict__ db, void* dg, int S, int H, int HV, int lane_order, float* dq_f32, float* dk_f32) {
    constexpr int NS = K / 16;
    constexpr int NP = NS / 2;
    static_assert(NS % 2 == 0, "NS must be even for 32-ch u16x8 pair vectorization");
    static_assert(kC * kAS <= 4 * kC * kStr, "sA fits in main slab LDS");
    __shared__ __align__(16) float sBuf[4 * kC * kStr];  // 20,480 B: prologue sA, main loop sGc/sQ/sK/sKB
    __shared__ __align__(16) float sGr[4 * 16];          // 256 B
    __shared__ __align__(16) float sTotF[4 * 16];        // 256 B (separate from sTotR -> no cross-slab WAR hazard)
    __shared__ __align__(16) float sTotR[4 * 16];        // 256 B
    __shared__ __align__(16) uint32_t sPark[2 * NP * kThreads];  // 8,192 B (K=128): thread-private even-slab dq (0 BC, total 29,440 B <= 32 KB)
    float* const sA  = sBuf;
    float* const sGc = sBuf;
    float* const sQ  = sBuf + kC * kStr;
    float* const sK  = sBuf + 2 * kC * kStr;
    float* const sKB = sBuf + 3 * kC * kStr;

    const int tid = threadIdx.x, lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo = lane & 15, hq = lane >> 4;
    const int cl  = 4 * (lo & 3) + (lo >> 2);  // channel of the B-operand column held by this lane
    int id        = blockIdx.x;
    const int hv  = id % HV;  // v-head fastest: neighbouring blocks share q/k rows of a key head in L2
    id           /= HV;
    const int hk  = hv / (HV / H);
    const int NT  = S / kC;
    const int n = id % NT, bb = id / NT;
    const std::size_t row0 = static_cast<std::size_t>(bb) * S + static_cast<std::size_t>(n) * kC;
    const int r            = 16 * wave + lo;
    const std::size_t grow = row0 + r;
    const float rq         = L2NORM ? q_rstd[grow * H + hk] : 1.0f;
    const float rk         = L2NORM ? k_rstd[grow * H + hk] : 1.0f;
    float dot_q = 0.f, dot_k = 0.f;
    // Plain SSA scalar registers for L2NORM=true dq_odd + dk staging (dq_even lives in thread-private sPark -> 0 spill).
    uint32_t dq0l = 0, dq0h = 0, dq1l = 0, dq1h = 0, dq3l = 0, dq3h = 0;
    uint32_t dq5l = 0, dq5h = 0, dq7l = 0, dq7h = 0;
    uint32_t dk0l = 0, dk0h = 0, dk1l = 0, dk1h = 0, dk2l = 0, dk2h = 0, dk3l = 0, dk3h = 0;
    uint32_t dk4l = 0, dk4h = 0, dk5l = 0, dk5h = 0, dk6l = 0, dk6h = 0, dk7l = 0, dk7h = 0;

    // ---- dA fragments: coalesced v4f global reads -> LDS transpose via sA (eliminates 32 strided global reads) ----
    v4f aq[4], ak[4], tq[4], tk[4];
    // Pass 1: dAqk (lower triangle incl. diagonal)
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
        if (t4 <= wave) {
            const std::size_t o = (grow * HV + hv) * kC + 16 * t4 + 4 * hq;
            v4f v               = *reinterpret_cast<const v4f*>(dAqk + o);
            if (t4 == wave) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (4 * hq + j > lo) v[j] = 0.f;
            }
            aq[t4]                                                  = v;
            *reinterpret_cast<v4f*>(sA + r * kAS + 16 * t4 + 4 * hq) = v;
        } else {
            aq[t4] = v4f{0.f, 0.f, 0.f, 0.f};
        }
    }
    lds_barrier();
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
        if (t4 >= wave) {
            v4f x;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tr = 16 * t4 + 4 * hq + j;
                x[j]         = (tr >= r) ? sA[tr * kAS + r] : 0.f;
            }
            tq[t4] = x;
        } else {
            tq[t4] = v4f{0.f, 0.f, 0.f, 0.f};
        }
    }
    lds_barrier();
    // Pass 2: dAkk (strictly lower triangle)
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
        if (t4 <= wave) {
            const std::size_t o = (grow * HV + hv) * kC + 16 * t4 + 4 * hq;
            v4f v               = *reinterpret_cast<const v4f*>(dAkk + o);
            if (t4 == wave) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (4 * hq + j >= lo) v[j] = 0.f;
            }
            ak[t4]                                                  = v;
            *reinterpret_cast<v4f*>(sA + r * kAS + 16 * t4 + 4 * hq) = v;
        } else {
            ak[t4] = v4f{0.f, 0.f, 0.f, 0.f};
        }
    }
    lds_barrier();
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
        if (t4 >= wave) {
            v4f y;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tr = 16 * t4 + 4 * hq + j;
                y[j]         = (tr > r) ? sA[tr * kAS + r] : 0.f;
            }
            tk[t4] = y;
        } else {
            tk[t4] = v4f{0.f, 0.f, 0.f, 0.f};
        }
    }
    lds_barrier();

    // lane-order partials (B3's store order)
    const std::size_t ptile = (static_cast<std::size_t>(bb) * NT + n) * HV + hv;
    auto lane_idx           = [&](int ks) {
        const int ch0 = ks * 16 + 4 * hq, s64 = ch0 >> 6, rem = ch0 & 63, pp = rem >> 5, rem2 = rem & 31;
        const int hq3 = rem2 >> 3, h2 = (rem2 & 7) >> 2;
        return ((((((ptile * (K / 64) + s64) * 2 + pp) * 2 + h2) * 4 + wave) * 64) + hq3 * 16 + lo) * 4;
    };
    auto load_pair = [&](int p) {
        SlabPair<BF16_GBW> pr;
        const std::size_t okq8 = (grow * H + hk) * K + p * 32 + 8 * hq;
        pr.q                   = *reinterpret_cast<const u16x8*>(q + okq8);
        pr.k                   = *reinterpret_cast<const u16x8*>(k + okq8);
        if constexpr (BF16_GBW) {
            const std::size_t oh8 = (grow * HV + hv) * K + p * 32 + 8 * hq;
            pr.g                  = *reinterpret_cast<const u16x8*>(static_cast<const uint16_t*>(g) + oh8);
            pr.b                  = *reinterpret_cast<const u16x8*>(static_cast<const uint16_t*>(bg) + oh8);
        } else {
            const std::size_t oh_e = (grow * HV + hv) * K + (2 * p) * 16 + 4 * hq;
            const std::size_t oh_o = oh_e + 16;
            pr.ge                  = *reinterpret_cast<const v4f*>(static_cast<const float*>(g) + oh_e);
            pr.go                  = *reinterpret_cast<const v4f*>(static_cast<const float*>(g) + oh_o);
            pr.be                  = *reinterpret_cast<const v4f*>(static_cast<const float*>(bg) + oh_e);
            pr.bo                  = *reinterpret_cast<const v4f*>(static_cast<const float*>(bg) + oh_o);
        }
        return pr;
    };
    auto unpack_pair = [&](const SlabPair<BF16_GBW>& pr, Slab<BF16_GBW>& se, Slab<BF16_GBW>& so) {
        unpack_pair_u16x8(pr.q, hq, lo, se.q, so.q);
        unpack_pair_u16x8(pr.k, hq, lo, se.k, so.k);
        if constexpr (BF16_GBW) {
            unpack_pair_u16x8(pr.g, hq, lo, se.g, so.g);
            unpack_pair_u16x8(pr.b, hq, lo, se.b, so.b);
        } else {
            se.g = pr.ge;
            so.g = pr.go;
            se.b = pr.be;
            so.b = pr.bo;
        }
    };

    uint32_t db_e0 = 0, db_e1 = 0, dg_e0 = 0, dg_e1 = 0;
    SlabPair<BF16_GBW> nxtp{};
    auto run_slab = [&](auto sub_tag, int p, const Slab<BF16_GBW>& cur) {
        constexpr int SUB = decltype(sub_tag)::value;
        const int ks      = 2 * p + SUB;

        // ---- gc: cumsum of g * log2e over the 64 rows of the chunk ----
        const v4f gv = unpack_f4<BF16_GBW>(cur.g);
        const v4f bv = unpack_f4<BF16_GBW>(cur.b);
        v4f gc, qf, kf, kb;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            gc[i] = row_scan(gv[i] * kLog2e);
            qf[i] = bf2f(cur.q[i]) * rq;
            kf[i] = bf2f(cur.k[i]) * rk;
            kb[i] = kf[i] * bv[i];
        }
        if (lo == 15) *reinterpret_cast<v4f*>(sTotF + wave * 16 + 4 * hq) = gc;
        lds_barrier();
#pragma unroll
        for (int w2 = 0; w2 < 4; ++w2)
            if (w2 < wave) gc += *reinterpret_cast<const v4f*>(sTotF + w2 * 16 + 4 * hq);
        *reinterpret_cast<v4f*>(sGc + r * kStr + 4 * hq) = gc;
        *reinterpret_cast<v4f*>(sQ + r * kStr + 4 * hq)  = qf;
        *reinterpret_cast<v4f*>(sK + r * kStr + 4 * hq)  = kf;
        *reinterpret_cast<v4f*>(sKB + r * kStr + 4 * hq) = kb;
        if (lo == 0) *reinterpret_cast<v4f*>(sGr + wave * 16 + 4 * hq) = gc;
        lds_barrier();

        // ---- dq2, D2: output rows of sub-block `wave`, contraction over s in sub-blocks tn <= wave ----
        v4f dq2 = {0.f, 0.f, 0.f, 0.f}, d2 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            if (tn <= wave) {
                const float gr = sGr[tn * 16 + cl];
                float kd[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int s = 16 * tn + 4 * hq + j;
                    kd[j]       = sK[s * kStr + cl] * ex2(fminf(gr - sGc[s * kStr + cl], kExpClamp));
                }
                v4f accq = {0.f, 0.f, 0.f, 0.f}, acck = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const v2f bk = {kd[2 * c], kd[2 * c + 1]};
                    accq = __builtin_amdgcn_mmac_f32_16x16x8tf32(v2f{aq[tn][2 * c], aq[tn][2 * c + 1]}, bk, accq);
                    acck = __builtin_amdgcn_mmac_f32_16x16x8tf32(v2f{ak[tn][2 * c], ak[tn][2 * c + 1]}, bk, acck);
                }
                const v4f grv = *reinterpret_cast<const v4f*>(sGr + tn * 16 + 4 * hq);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float f  = ex2(gc[i] - grv[i]);
                    dq2[i]        += accq[i] * f;
                    d2[i]         += acck[i] * f;
                }
            }
        }

        // ---- dkt: issue partial loads right before dkt mmacs to overlap latency ----
        const std::size_t oh_cur = (grow * HV + hv) * K + ks * 16 + 4 * hq;
        P4Reg<(PMODE >= 1)> p_dqi, p_dki, p_dbi;
        P4Reg<(PMODE >= 2)> p_dgi;
        if constexpr (PMODE == 2) {
            if (lane_order) {
                // Interleaved u16x8 pairs from B3: 2 global_load_dwordx4 instead of 4 global_load_dwordx2
                const std::size_t slot = lane_idx(ks) >> 2;
                const u16x8 p_dqk      = reinterpret_cast<const u16x8*>(dq_in)[slot];
                const u16x8 p_dbg      = reinterpret_cast<const u16x8*>(db_in)[slot];
                p_dqi.raw              = u16x4{p_dqk[0], p_dqk[1], p_dqk[2], p_dqk[3]};
                p_dki.raw              = u16x4{p_dqk[4], p_dqk[5], p_dqk[6], p_dqk[7]};
                p_dbi.raw              = u16x4{p_dbg[0], p_dbg[1], p_dbg[2], p_dbg[3]};
                p_dgi.raw              = u16x4{p_dbg[4], p_dbg[5], p_dbg[6], p_dbg[7]};
            } else {
                p_dqi = load_p4<true>(dq_in, oh_cur);
                p_dki = load_p4<true>(dk_in, oh_cur);
                p_dbi = load_p4<true>(db_in, oh_cur);
                p_dgi = load_p4<true>(dg_in, oh_cur);
            }
        } else {
            const std::size_t op_cur = lane_order ? lane_idx(ks) : oh_cur;
            p_dqi                    = load_p4<(PMODE >= 1)>(dq_in, op_cur);
            p_dki                    = load_p4<(PMODE >= 1)>(dk_in, op_cur);
            p_dbi                    = load_p4<(PMODE >= 1)>(db_in, op_cur);
            p_dgi                    = load_p4<false>(dg_in, op_cur);
        }
        v4f dkt = {0.f, 0.f, 0.f, 0.f};
        {
            const float gw = sGr[wave * 16 + cl];
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                if (tm >= wave) {
                    float qd[4], kbd[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int t   = 16 * tm + 4 * hq + j;
                        const float e = ex2(sGc[t * kStr + cl] - gw);
                        qd[j]         = sQ[t * kStr + cl] * e;
                        kbd[j]        = sKB[t * kStr + cl] * e;
                    }
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        dkt = __builtin_amdgcn_mmac_f32_16x16x8tf32(v2f{tq[tm][2 * c], tq[tm][2 * c + 1]},
                                                                    v2f{qd[2 * c], qd[2 * c + 1]}, dkt);
                        dkt = __builtin_amdgcn_mmac_f32_16x16x8tf32(v2f{tk[tm][2 * c], tk[tm][2 * c + 1]},
                                                                    v2f{kbd[2 * c], kbd[2 * c + 1]}, dkt);
                    }
                }
            }
            const v4f grv = *reinterpret_cast<const v4f*>(sGr + wave * 16 + 4 * hq);
#pragma unroll
            for (int i = 0; i < 4; ++i) dkt[i] *= ex2(fminf(grv[i] - gc[i], kExpClamp));
        }

        // ---- epilogue: emit db/dq/dk + accumulate dot_q/dot_k BEFORE sTotR lds_barrier to minimize live VGPRs ----
        const v4f bve = unpack_f4<BF16_GBW>(cur.b);
        v4f dq_o, dk_o, db_o, dgp;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float d2b = d2[i] * bve[i];
            dq_o[i]         = dq2[i] + get_p4<(PMODE >= 1)>(p_dqi, i);
            dk_o[i]         = d2b + dkt[i] + get_p4<(PMODE >= 1)>(p_dki, i);
            db_o[i]         = d2[i] * kf[i] + get_p4<(PMODE >= 1)>(p_dbi, i);
            dgp[i]          = qf[i] * dq2[i] + (d2b - dkt[i]) * kf[i] + get_p4<(PMODE >= 2)>(p_dgi, i);
            dgp[i]          = row_scan_rev(dgp[i]);
        }
        if constexpr (SUB == 0) {
            pack_f4_bf2(db_o, db_e0, db_e1);
        } else {
            uint32_t db_o0, db_o1;
            pack_f4_bf2(db_o, db_o0, db_o1);
            const std::size_t oh8              = (grow * HV + hv) * K + p * 32 + 8 * hq;
            *reinterpret_cast<u16x8*>(db + oh8) = pack_pair_u16x8(db_e0, db_e1, db_o0, db_o1, hq, lo);
        }
        if constexpr (F32OUT) {
            float* pq                            = dq_f32 ? dq_f32 : dq_in;
            float* pk                            = dk_f32 ? dk_f32 : dk_in;
            *reinterpret_cast<v4f*>(pq + oh_cur) = dq_o;
            *reinterpret_cast<v4f*>(pk + oh_cur) = dk_o;
        } else if constexpr (L2NORM) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot_q += dq_o[i] * qf[i];
                dot_k += dk_o[i] * kf[i];
            }
            uint32_t ql, qh, kl, kh;
            pack_f4_bf2(dq_o, ql, qh);
            pack_f4_bf2(dk_o, kl, kh);
            if constexpr (SUB == 0) {
                sPark[(2 * p) * kThreads + tid]     = ql;
                sPark[(2 * p + 1) * kThreads + tid] = qh;
                dk0l = (p == 0) ? kl : dk0l; dk0h = (p == 0) ? kh : dk0h;
                dk2l = (p == 1) ? kl : dk2l; dk2h = (p == 1) ? kh : dk2h;
                if constexpr (NP > 2) {
                    dk4l = (p == 2) ? kl : dk4l; dk4h = (p == 2) ? kh : dk4h;
                    dk6l = (p == 3) ? kl : dk6l; dk6h = (p == 3) ? kh : dk6h;
                }
            } else {
                dq1l = (p == 0) ? ql : dq1l; dq1h = (p == 0) ? qh : dq1h;
                dk1l = (p == 0) ? kl : dk1l; dk1h = (p == 0) ? kh : dk1h;
                dq3l = (p == 1) ? ql : dq3l; dq3h = (p == 1) ? qh : dq3h;
                dk3l = (p == 1) ? kl : dk3l; dk3h = (p == 1) ? kh : dk3h;
                if constexpr (NP > 2) {
                    dq5l = (p == 2) ? ql : dq5l; dq5h = (p == 2) ? qh : dq5h;
                    dk5l = (p == 2) ? kl : dk5l; dk5h = (p == 2) ? kh : dk5h;
                    dq7l = (p == 3) ? ql : dq7l; dq7h = (p == 3) ? qh : dq7h;
                    dk7l = (p == 3) ? kl : dk7l; dk7h = (p == 3) ? kh : dk7h;
                }
            }
        } else {
            if constexpr (SUB == 0) {
                pack_f4_bf2(dq_o, dq0l, dq0h);
                pack_f4_bf2(dk_o, dk0l, dk0h);
            } else {
                uint32_t ql, qh, kl, kh;
                pack_f4_bf2(dq_o, ql, qh);
                pack_f4_bf2(dk_o, kl, kh);
                const std::size_t okq8              = (grow * H + hk) * K + p * 32 + 8 * hq;
                *reinterpret_cast<u16x8*>(dq + okq8) = pack_pair_u16x8(dq0l, dq0h, ql, qh, hq, lo);
                *reinterpret_cast<u16x8*>(dk + okq8) = pack_pair_u16x8(dk0l, dk0h, kl, kh, hq, lo);
            }
        }

        if (lo == 0) *reinterpret_cast<v4f*>(sTotR + wave * 16 + 4 * hq) = dgp;
        if constexpr (SUB == 1) {
            // Issue next-pair prefetch after dq2/d2/dkt/partials all die (0 peak VGPR cost); overlaps sTotR barrier + dg store.
            const int np = (p + 1 < NP) ? (p + 1) : p;
            nxtp         = load_pair(np);
        }
        lds_barrier();
#pragma unroll
        for (int w2 = 0; w2 < 4; ++w2)
            if (w2 > wave) dgp += *reinterpret_cast<const v4f*>(sTotR + w2 * 16 + 4 * hq);
        if constexpr (DG_BF16) {
            if constexpr (SUB == 0) {
                pack_f4_bf2(dgp, dg_e0, dg_e1);
            } else {
                uint32_t dg_o0, dg_o1;
                pack_f4_bf2(dgp, dg_o0, dg_o1);
                const std::size_t oh8 = (grow * HV + hv) * K + p * 32 + 8 * hq;
                *reinterpret_cast<u16x8*>(static_cast<uint16_t*>(dg) + oh8) =
                    pack_pair_u16x8(dg_e0, dg_e1, dg_o0, dg_o1, hq, lo);
            }
        } else {
            *reinterpret_cast<v4f*>(static_cast<float*>(dg) + oh_cur) = dgp;
        }
    };

    Slab<BF16_GBW> cur_e, cur_o;
    unpack_pair(load_pair(0), cur_e, cur_o);
#pragma unroll 1
    for (int p = 0; p < NP; ++p) {
        run_slab(std::integral_constant<int, 0>{}, p, cur_e);
        run_slab(std::integral_constant<int, 1>{}, p, cur_o);
        unpack_pair(nxtp, cur_e, cur_o);
    }

    if constexpr (!F32OUT && L2NORM) {
        dot_q += __shfl_xor(dot_q, 16);
        dot_q += __shfl_xor(dot_q, 32);
        dot_k += __shfl_xor(dot_k, 16);
        dot_k += __shfl_xor(dot_k, 32);
        const std::size_t base_kq = (grow * H + hk) * K + 8 * hq;
        const u16x8 q0 = *reinterpret_cast<const u16x8*>(q + base_kq + 0);
        const u16x8 k0 = *reinterpret_cast<const u16x8*>(k + base_kq + 0);
        const u16x8 q1 = *reinterpret_cast<const u16x8*>(q + base_kq + 32);
        const u16x8 k1 = *reinterpret_cast<const u16x8*>(k + base_kq + 32);
        u16x8 q2{}, k2{}, q3{}, k3{};
        if constexpr (NP > 2) {
            q2 = *reinterpret_cast<const u16x8*>(q + base_kq + 64);
            k2 = *reinterpret_cast<const u16x8*>(k + base_kq + 64);
            q3 = *reinterpret_cast<const u16x8*>(q + base_kq + 96);
            k3 = *reinterpret_cast<const u16x8*>(k + base_kq + 96);
        }
        auto emit_pair = [&](int p, u16x8 qv, u16x8 kv, uint32_t dq_e0, uint32_t dq_e1, uint32_t dq_o0, uint32_t dq_o1,
                             uint32_t dk_e0, uint32_t dk_e1, uint32_t dk_o0, uint32_t dk_o1) {
            const std::size_t okq8 = base_kq + p * 32;
            const u16x8 dqs        = pack_pair_u16x8(dq_e0, dq_e1, dq_o0, dq_o1, hq, lo);
            const u16x8 dks        = pack_pair_u16x8(dk_e0, dk_e1, dk_o0, dk_o1, hq, lo);
            u16x8 oq, ok;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qf = bf2f(qv[i]) * rq;
                const float kf = bf2f(kv[i]) * rk;
                oq[i]          = f2bf((bf2f(dqs[i]) - dot_q * qf) * rq);
                ok[i]          = f2bf((bf2f(dks[i]) - dot_k * kf) * rk);
            }
            *reinterpret_cast<u16x8*>(dq + okq8) = oq;
            *reinterpret_cast<u16x8*>(dk + okq8) = ok;
        };
        emit_pair(0, q0, k0, sPark[0 * kThreads + tid], sPark[1 * kThreads + tid], dq1l, dq1h, dk0l, dk0h, dk1l, dk1h);
        emit_pair(1, q1, k1, sPark[2 * kThreads + tid], sPark[3 * kThreads + tid], dq3l, dq3h, dk2l, dk2h, dk3l, dk3h);
        if constexpr (NP > 2) {
            emit_pair(2, q2, k2, sPark[4 * kThreads + tid], sPark[5 * kThreads + tid], dq5l, dq5h, dk4l, dk4h, dk5l,
                      dk5h);
            emit_pair(3, q3, k3, sPark[6 * kThreads + tid], sPark[7 * kThreads + tid], dq7l, dq7h, dk6l, dk6h, dk7l,
                      dk7h);
        }
    }
}

// dq[b,s,hk,:] = bf16(sum_{g<G} dq_f32[b,s,hk*G+g,:]), same for dk.  One thread = 8 channels (16 B bf16 store).
// When q_rstd != nullptr, fuses FP32 L2-norm backward projection across the PER=K/8 lanes of each row.
template<int K>
__global__ __launch_bounds__(256) void gdn2_bwd_group_sum_kernel(
    const float* __restrict__ dqf, const float* __restrict__ dkf, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const float* __restrict__ q_rstd, const float* __restrict__ k_rstd,
    uint16_t* __restrict__ dq, uint16_t* __restrict__ dk, std::size_t rows_h, int G, int H) {
    typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));
    constexpr int PER     = K / 8;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows_h * PER) return;
    const std::size_t row  = idx / PER;  // (b*S + s)*H + hk
    const int c            = static_cast<int>(idx % PER) * 8;
    const std::size_t bs   = row / H;
    const int hk           = static_cast<int>(row % H);
    const std::size_t base = ((bs * H + hk) * G) * K + c;
    v4f aq0 = {0.f, 0.f, 0.f, 0.f}, aq1 = aq0, ak0 = aq0, ak1 = aq0;
    for (int gg = 0; gg < G; ++gg) {
        aq0 += *reinterpret_cast<const v4f*>(dqf + base + static_cast<std::size_t>(gg) * K);
        aq1 += *reinterpret_cast<const v4f*>(dqf + base + static_cast<std::size_t>(gg) * K + 4);
        ak0 += *reinterpret_cast<const v4f*>(dkf + base + static_cast<std::size_t>(gg) * K);
        ak1 += *reinterpret_cast<const v4f*>(dkf + base + static_cast<std::size_t>(gg) * K + 4);
    }
    if (q_rstd != nullptr) {
        const float rq  = q_rstd[row];
        const float rk  = k_rstd[row];
        const u16x8 q8  = *reinterpret_cast<const u16x8*>(q + row * K + c);
        const u16x8 k8  = *reinterpret_cast<const u16x8*>(k + row * K + c);
        float dq_dot = 0.f, dk_dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dq_dot += aq0[i] * (bf2f(q8[i]) * rq) + aq1[i] * (bf2f(q8[4 + i]) * rq);
            dk_dot += ak0[i] * (bf2f(k8[i]) * rk) + ak1[i] * (bf2f(k8[4 + i]) * rk);
        }
#pragma unroll
        for (int d = PER / 2; d >= 1; d >>= 1) {
            dq_dot += __shfl_xor(dq_dot, d);
            dk_dot += __shfl_xor(dk_dot, d);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            aq0[i] = (aq0[i] - dq_dot * (bf2f(q8[i]) * rq)) * rq;
            aq1[i] = (aq1[i] - dq_dot * (bf2f(q8[4 + i]) * rq)) * rq;
            ak0[i] = (ak0[i] - dk_dot * (bf2f(k8[i]) * rk)) * rk;
            ak1[i] = (ak1[i] - dk_dot * (bf2f(k8[4 + i]) * rk)) * rk;
        }
    }
    u16x8 oq, ok;
    for (int i = 0; i < 4; ++i) {
        oq[i]     = f2bf(aq0[i]);
        oq[4 + i] = f2bf(aq1[i]);
        ok[i]     = f2bf(ak0[i]);
        ok[4 + i] = f2bf(ak1[i]);
    }
    *reinterpret_cast<u16x8*>(dq + row * K + c) = oq;
    *reinterpret_cast<u16x8*>(dk + row * K + c) = ok;
}

}  // namespace

extern "C" int flash_train_gdn2_bwd_intra_bf16(const FlashTrainGDN2BwdIntraArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->g || !a->b || !a->dAqk || !a->dAkk || !a->dq_in || !a->dk_in || !a->db_in ||
        !a->dg_in || !a->dq || !a->dk || !a->db || !a->dg)
        return 1;
    if (a->B <= 0 || a->S <= 0 || a->S % kC || a->H <= 0 || a->HV <= 0 || a->HV % a->H || (a->K != 64 && a->K != 128))
        return 2;
    if (a->partials_lane_order && a->HV != a->H && (!a->dq_f32 || !a->dk_f32)) return 1;
    if (a->partials_lane_order && a->dg == a->dg_in) return 2;  // lane-order partials cannot be updated in place
    hipStream_t st = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(static_cast<std::size_t>(a->S / kC) * a->B * a->HV));
    const bool gqa   = a->HV != a->H;
    const bool l2n   = a->q_rstd != nullptr && a->k_rstd != nullptr;
#define L_ONE(KK, FF, BF, DGBF, L2, PM)                                                                                \
    hipLaunchKernelGGL((gdn2_bwd_intra_kernel<KK, FF, BF, DGBF, L2, PM>), grid, dim3(kThreads), 0, st, a->q, a->k,     \
                       static_cast<const void*>(a->g), static_cast<const void*>(a->b), a->dAqk, a->dAkk, a->q_rstd,    \
                       a->k_rstd, a->dq_in, a->dk_in, a->db_in, a->dg_in, a->dq, a->dk, a->db,                         \
                       static_cast<void*>(a->dg), a->S, a->H, a->HV, a->partials_lane_order, a->dq_f32, a->dk_f32)
#define L_L2(KK, FF, L2)                                                                                               \
    do {                                                                                                               \
        if (a->partial_bf16 == 2 && a->gbw_bf16 == a->dg_bf16) {                                                       \
            if (a->gbw_bf16)                                                                                           \
                L_ONE(KK, FF, true, true, L2, 2);                                                                      \
            else                                                                                                       \
                L_ONE(KK, FF, false, false, L2, 2);                                                                    \
        } else if (a->partial_bf16 == 1 && a->gbw_bf16 == a->dg_bf16) {                                                \
            if (a->gbw_bf16)                                                                                           \
                L_ONE(KK, FF, true, true, L2, 1);                                                                      \
            else                                                                                                       \
                L_ONE(KK, FF, false, false, L2, 1);                                                                    \
        } else if (a->gbw_bf16 && a->dg_bf16)                                                                          \
            L_ONE(KK, FF, true, true, L2, 0);                                                                          \
        else if (a->gbw_bf16 && !a->dg_bf16)                                                                           \
            L_ONE(KK, FF, true, false, L2, 0);                                                                         \
        else if (!a->gbw_bf16 && a->dg_bf16)                                                                           \
            L_ONE(KK, FF, false, true, L2, 0);                                                                         \
        else                                                                                                           \
            L_ONE(KK, FF, false, false, L2, 0);                                                                        \
    } while (0)
#define L(KK, FF)                                                                                                      \
    if (a->K == KK && gqa == FF) {                                                                                     \
        if (l2n)                                                                                                       \
            L_L2(KK, FF, true);                                                                                        \
        else                                                                                                           \
            L_L2(KK, FF, false);                                                                                       \
        if (hipGetLastError() != hipSuccess) return 5;                                                                 \
        if (FF) {                                                                                                      \
            const std::size_t rows_h = static_cast<std::size_t>(a->B) * a->S * a->H;                                   \
            const std::size_t items  = rows_h * (KK / 8);                                                              \
            hipLaunchKernelGGL((gdn2_bwd_group_sum_kernel<KK>), dim3(static_cast<unsigned>((items + 255) / 256)),      \
                               dim3(256), 0, st, a->dq_f32 ? a->dq_f32 : a->dq_in, a->dk_f32 ? a->dk_f32 : a->dk_in,   \
                               a->q, a->k, a->q_rstd, a->k_rstd, a->dq, a->dk, rows_h, a->HV / a->H, a->H);            \
        }                                                                                                              \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                                \
    }
    L(128, false)
    L(128, true)
    L(64, false)
    L(64, true)
#undef L
#undef L_L2
#undef L_ONE
    return 2;
}
