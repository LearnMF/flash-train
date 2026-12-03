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
    static_assert(kC * kAS <= 4 * kC * kStr, "sA fits in main slab LDS");
    __shared__ __align__(16) float sBuf[4 * kC * kStr];  // 20,480 B: prologue sA, main loop sGc/sQ/sK/sKB
    __shared__ __align__(16) float sGr[4 * 16];
    __shared__ __align__(16) float sTotF[4 * 16];
    __shared__ __align__(16) float sTotR[4 * 16];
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
    // Plain SSA scalar registers for L2NORM=true dq/dk staging (no struct/alloca -> 0 scratch spill).
    uint32_t dq0l = 0, dq0h = 0, dq1l = 0, dq1h = 0, dq2l = 0, dq2h = 0, dq3l = 0, dq3h = 0;
    uint32_t dq4l = 0, dq4h = 0, dq5l = 0, dq5h = 0, dq6l = 0, dq6h = 0, dq7l = 0, dq7h = 0;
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
    using GPtr = std::conditional_t<BF16_GBW, const uint16_t*, const float*>;
    using GVec = typename Slab<BF16_GBW>::GVec;
    auto load_slab = [&](int ks) {
        Slab<BF16_GBW> s;
        const std::size_t oh  = (grow * HV + hv) * K + ks * 16 + 4 * hq;
        const std::size_t okq = (grow * H + hk) * K + ks * 16 + 4 * hq;
        s.g                   = *reinterpret_cast<const GVec*>(static_cast<GPtr>(g) + oh);
        s.b                   = *reinterpret_cast<const GVec*>(static_cast<GPtr>(bg) + oh);
        s.q                   = *reinterpret_cast<const u16x4*>(q + okq);
        s.k                   = *reinterpret_cast<const u16x4*>(k + okq);
        return s;
    };

    Slab<BF16_GBW> cur = load_slab(0);
#pragma unroll 1
    for (int ks = 0; ks < NS; ++ks) {
        Slab<BF16_GBW> nxt;
        if (ks + 1 < NS) nxt = load_slab(ks + 1);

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
        const std::size_t oh_cur            = (grow * HV + hv) * K + ks * 16 + 4 * hq;
        const std::size_t op_cur            = lane_order ? lane_idx(ks) : oh_cur;
        const P4Reg<(PMODE >= 1)> p_dqi     = load_p4<(PMODE >= 1)>(dq_in, op_cur);
        const P4Reg<(PMODE >= 1)> p_dki     = load_p4<(PMODE >= 1)>(dk_in, op_cur);
        const P4Reg<(PMODE >= 1)> p_dbi     = load_p4<(PMODE >= 1)>(db_in, op_cur);
        const P4Reg<(PMODE >= 2)> p_dgi     = load_p4<(PMODE >= 2)>(dg_in, op_cur);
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
        *reinterpret_cast<u16x4*>(db + oh_cur) = u16x4{f2bf(db_o[0]), f2bf(db_o[1]), f2bf(db_o[2]), f2bf(db_o[3])};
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
            if (ks == 0) { dq0l = ql; dq0h = qh; dk0l = kl; dk0h = kh; }
            if (ks == 1) { dq1l = ql; dq1h = qh; dk1l = kl; dk1h = kh; }
            if (ks == 2) { dq2l = ql; dq2h = qh; dk2l = kl; dk2h = kh; }
            if (ks == 3) { dq3l = ql; dq3h = qh; dk3l = kl; dk3h = kh; }
            if constexpr (NS > 4) {
                if (ks == 4) { dq4l = ql; dq4h = qh; dk4l = kl; dk4h = kh; }
                if (ks == 5) { dq5l = ql; dq5h = qh; dk5l = kl; dk5h = kh; }
                if (ks == 6) { dq6l = ql; dq6h = qh; dk6l = kl; dk6h = kh; }
                if (ks == 7) { dq7l = ql; dq7h = qh; dk7l = kl; dk7h = kh; }
            }
        } else {
            const std::size_t okq               = (grow * H + hk) * K + ks * 16 + 4 * hq;
            *reinterpret_cast<u16x4*>(dq + okq) = u16x4{f2bf(dq_o[0]), f2bf(dq_o[1]), f2bf(dq_o[2]), f2bf(dq_o[3])};
            *reinterpret_cast<u16x4*>(dk + okq) = u16x4{f2bf(dk_o[0]), f2bf(dk_o[1]), f2bf(dk_o[2]), f2bf(dk_o[3])};
        }

        if (lo == 0) *reinterpret_cast<v4f*>(sTotR + wave * 16 + 4 * hq) = dgp;
        lds_barrier();
#pragma unroll
        for (int w2 = 0; w2 < 4; ++w2)
            if (w2 > wave) dgp += *reinterpret_cast<const v4f*>(sTotR + w2 * 16 + 4 * hq);
        if constexpr (DG_BF16) {
            *reinterpret_cast<u16x4*>(static_cast<uint16_t*>(dg) + oh_cur) =
                u16x4{f2bf(dgp[0]), f2bf(dgp[1]), f2bf(dgp[2]), f2bf(dgp[3])};
        } else {
            *reinterpret_cast<v4f*>(static_cast<float*>(dg) + oh_cur) = dgp;
        }
        cur = nxt;
    }

    if constexpr (!F32OUT && L2NORM) {
        dot_q += __shfl_xor(dot_q, 16);
        dot_q += __shfl_xor(dot_q, 32);
        dot_k += __shfl_xor(dot_k, 16);
        dot_k += __shfl_xor(dot_k, 32);
        auto emit_slab = [&](int ks, uint32_t ql, uint32_t qh, uint32_t kl, uint32_t kh) {
            const std::size_t okq = (grow * H + hk) * K + ks * 16 + 4 * hq;
            const u16x4 dqs       = unpack_u32x2(ql, qh);
            const u16x4 dks       = unpack_u32x2(kl, kh);
            const u16x4 qs        = *reinterpret_cast<const u16x4*>(q + okq);
            const u16x4 ks_v      = *reinterpret_cast<const u16x4*>(k + okq);
            u16x4 oq, ok;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qf = bf2f(qs[i]) * rq;
                const float kf = bf2f(ks_v[i]) * rk;
                oq[i]          = f2bf((bf2f(dqs[i]) - dot_q * qf) * rq);
                ok[i]          = f2bf((bf2f(dks[i]) - dot_k * kf) * rk);
            }
            *reinterpret_cast<u16x4*>(dq + okq) = oq;
            *reinterpret_cast<u16x4*>(dk + okq) = ok;
        };
        emit_slab(0, dq0l, dq0h, dk0l, dk0h);
        emit_slab(1, dq1l, dq1h, dk1l, dk1h);
        emit_slab(2, dq2l, dq2h, dk2l, dk2h);
        emit_slab(3, dq3l, dq3h, dk3l, dk3h);
        if constexpr (NS > 4) {
            emit_slab(4, dq4l, dq4h, dk4l, dk4h);
            emit_slab(5, dq5l, dq5h, dk5l, dk5h);
            emit_slab(6, dq6l, dq6h, dk6l, dk6h);
            emit_slab(7, dq7l, dq7h, dk7l, dk7h);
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
