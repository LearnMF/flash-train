// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// B3 dqkwg of GDN backward (gfx936, chunk = 64, single-CTA full-K in {64, 128}).
//
// One 4-wave (256-thread) CTA owns (chunk, hv) for ALL K columns:
//   - Reads do, dv2, vn ONCE per (chunk, hv) (halves grid vs KKH=64, eliminates duplicate reads & ds compute).
//   - Emits a single dg plane (flash_train_gdn_bwd_dqkwg_dg_planes(K) == 1).
//   - Fuses dq L2-norm backward projection when fuse_q_l2norm_bwd != 0 (reusing dot_q already computed for dg_t).
//   - Phase 1 LDS = 28,672 B (swz32 + paired 32-bit ds_write_b32 for sHT/sDT, loop-invariant swizzle offset).
//   - Wave-local LDS output staging for dw, dq, dk (zero extra block barriers).
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../common/flash_train_gdn_bwd.h"
#include "../common/gdn_chunk_mmac.h"

namespace {

using gdn_mmac::bf2f;
using gdn_mmac::f2bf;
using gdn_mmac::u16x4;
using gdn_mmac::v4f;
using gdn_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;
constexpr int kThreads = 256;
constexpr int kVB      = 32;  // V columns per pass

__device__ __forceinline__ v4f mmac(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int m = 1; m < 64; m <<= 1) x += __shfl_xor(x, m, 64);
    return x;
}
__device__ __forceinline__ float rsum4(float x) {
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 32, 64);
    return x;
}
// Loop-invariant 0-conflict 32-bf16 (16-dword) swizzle:
//   r*16 dwords toggles bank bit 4 via (r & 1); XORing c4 with ((r>>1)&7) uses bits 1..3 of (r & 15) = lo.
//   Thus swizzle depends ONLY on lo (invariant across all tk/ts/wave -> single base VGPR + immediate offsets),
//   and compute_pass ds_read_b64 across lo=0..15 hits all 32 banks (0.00 BC).
__device__ __forceinline__ int swz32(int r, int c) { return r * kVB + (c ^ (((r >> 1) & 7) << 2)); }

template<int K, int V>
__global__ __launch_bounds__(kThreads) void gdn_bwd_dqkwg_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ vn,
    const uint16_t* __restrict__ dout, const uint16_t* __restrict__ dv2, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ dh, const float* __restrict__ gc, const float* __restrict__ q_rstd,
    const float* __restrict__ k_rstd, uint16_t* __restrict__ dq, uint16_t* __restrict__ dk, uint16_t* __restrict__ dw,
    float* __restrict__ dg, int S, int H, int HV, int B, float scale, int fuse_q_l2norm_bwd) {
    static_assert(K == 64 || K == 128, "K must be 64 or 128");
    static_assert(V == 64 || V == 128, "V must be 64 or 128");
    constexpr int kKT     = K / 16;          // 8 or 4
    constexpr int kHalfK  = K / 64;          // 2 or 1
    constexpr int kCPS    = K / 8;           // 16 or 8 (16B chunks per full K row)
    constexpr int kCPS64  = 64 / 8;          // 8 (16B chunks per 64-col slice)
    constexpr int NP      = V / kVB;         // 4 or 2
    constexpr int NA      = kC * (kVB / 8) / kThreads;  // 1
    constexpr int NHI     = kVB * kCPS / kThreads;      // 2 for K=128, 1 for K=64
    constexpr int NQ64    = kC * kCPS64 / kThreads;     // 2
    constexpr int SHFL_VR = kCPS;                       // 16 for K=128, 8 for K=64
    constexpr int KTS     = kC + 4;                     // 68
    constexpr int OS      = K + 8;                      // 136 or 72 (16B aligned)
    constexpr int P1_SZ   = (2 * K + 3 * kC) * kVB;     // 14,336 shorts (28,672 B) for K=128
    constexpr int R_SL    = kC * KTS;                   // 4,352 shorts
    constexpr int R_OW    = kC * OS;                    // 8,704 shorts for K=128
    constexpr int P2_DS   = 9216;                       // >= 2*R_SL (8704) and >= R_OW (8704)
    constexpr int P2_SZ   = P2_DS + R_SL;               // 13,568 shorts <= 14,336
    constexpr int BUF     = P1_SZ > P2_SZ ? P1_SZ : P2_SZ;

    __shared__ __align__(16) unsigned short sBuf[BUF];
    __shared__ float sGc[kC], sQr[kC], sKr[kC];
    __shared__ float sRed[4];

    unsigned short* const sHT  = sBuf;
    unsigned short* const sDT  = sHT + K * kVB;
    unsigned short* const sDo  = sDT + K * kVB;
    unsigned short* const sDv  = sDo + kC * kVB;
    unsigned short* const sVn  = sDv + kC * kVB;
    unsigned short* const sKT  = sBuf;
    unsigned short* const sQT  = sBuf + 4608;
    unsigned short* const sDSs = sBuf + P2_DS;
    unsigned short* const sOut = sBuf;  // wave-local full-K output staging (R_OW <= 8704 <= P2_DS)

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4;
    const int tr  = wave * 16 + lo;
    const int NT  = S / kC;
    const int hv  = blockIdx.x % HV;
    const int cb  = blockIdx.x / HV;
    const int n = cb % NT, b = cb / NT;
    const int hk            = hv / (HV / H);
    const std::size_t row0  = static_cast<std::size_t>(b) * S + static_cast<std::size_t>(n) * kC;
    const std::size_t qkRow = static_cast<std::size_t>(H) * K;
    const std::size_t dRow  = static_cast<std::size_t>(HV) * V;

    const std::size_t stOff    = (static_cast<std::size_t>(b) * NT + n) * HV + hv;
    const uint16_t* const hB   = h + stOff * V * K;
    const uint16_t* const dhB  = dh + stOff * V * K;
    const std::size_t aBase    = row0 * dRow + static_cast<std::size_t>(hv) * V;
    const uint16_t* const doB  = dout + aBase;
    const uint16_t* const dv2B = dv2 + aBase;
    const uint16_t* const vnB  = vn + aBase;
    const unsigned aElem0      = static_cast<unsigned>((tid >> 2) * static_cast<unsigned>(dRow) + (tid & 3) * 8);

    // Loop-invariant swz32 column offsets for compute_pass (shared by sDo, sDv, sVn, sHT, sDT!).
    const int sw_mask = ((lo >> 1) & 7) << 2;
    const int col0    = (hq * 8) ^ sw_mask;
    const int col1    = (hq * 8 + 4) ^ sw_mask;

    u16x8 xdo[NA], xdv[NA], xvn[NA], xh[NHI], xdh[NHI];
    auto load_pass = [&](int sp) {
        const unsigned oa = aElem0 + static_cast<unsigned>(sp * kVB);
        xdo[0]            = *reinterpret_cast<const u16x8*>(doB + oa);
        xdv[0]            = *reinterpret_cast<const u16x8*>(dv2B + oa);
        xvn[0]            = *reinterpret_cast<const u16x8*>(vnB + oa);
#pragma unroll
        for (int i = 0; i < NHI; ++i) {
            const int e      = tid + i * kThreads;
            const unsigned o = static_cast<unsigned>((sp * kVB + e / kCPS) * K + (e % kCPS) * 8);
            xh[i]            = *reinterpret_cast<const u16x8*>(hB + o);
            xdh[i]           = *reinterpret_cast<const u16x8*>(dhB + o);
        }
    };
    load_pass(0);
    if (tid < kC) {
        sGc[tid] = gc[(row0 + tid) * HV + hv];
        sQr[tid] = q_rstd ? q_rstd[(row0 + tid) * H + hk] : 1.0f;
        sKr[tid] = k_rstd ? k_rstd[(row0 + tid) * H + hk] : 1.0f;
    }

    float s1 = 0.f;
    v4f dsacc[4], dqacc[kKT], dkacc[kKT], dwacc[kKT];
#pragma unroll
    for (int i = 0; i < 4; ++i) dsacc[i] = v4f{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kKT; ++i) {
        dqacc[i] = v4f{0.f, 0.f, 0.f, 0.f};
        dkacc[i] = v4f{0.f, 0.f, 0.f, 0.f};
        dwacc[i] = v4f{0.f, 0.f, 0.f, 0.f};
    }

    auto stage_pass = [&]() {
        {
            const int ar = tid >> 2, ac = (tid & 3) * 8;
            const int off0 = swz32(ar, ac), off1 = swz32(ar, ac + 4);
            *reinterpret_cast<u16x4*>(sDo + off0) = u16x4{xdo[0][0], xdo[0][1], xdo[0][2], xdo[0][3]};
            *reinterpret_cast<u16x4*>(sDo + off1) = u16x4{xdo[0][4], xdo[0][5], xdo[0][6], xdo[0][7]};
            *reinterpret_cast<u16x4*>(sDv + off0) = u16x4{xdv[0][0], xdv[0][1], xdv[0][2], xdv[0][3]};
            *reinterpret_cast<u16x4*>(sDv + off1) = u16x4{xdv[0][4], xdv[0][5], xdv[0][6], xdv[0][7]};
            *reinterpret_cast<u16x4*>(sVn + off0) = u16x4{xvn[0][0], xvn[0][1], xvn[0][2], xvn[0][3]};
            *reinterpret_cast<u16x4*>(sVn + off1) = u16x4{xvn[0][4], xvn[0][5], xvn[0][6], xvn[0][7]};
        }
#pragma unroll
        for (int i = 0; i < NHI; ++i) {
            const int e  = tid + i * kThreads;
            const int vr = e / kCPS, cm = e % kCPS, p = cm >> 2, mm = cm & 3;
            const int rbase = 2 * p * 16 + mm;
            unsigned hp[8];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const unsigned v0 = xh[i][jj];
                s1               += bf2f(static_cast<unsigned short>(v0)) * bf2f(xdh[i][jj]);
                hp[jj]            = v0 | (__shfl_xor(v0, SHFL_VR, 64) << 16);
            }
            asm volatile("" : "+v"(s1));
            if ((vr & 1) == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int off0                                 = swz32(rbase + 4 * j, vr);
                    *reinterpret_cast<unsigned*>(sHT + off0)       = hp[j];
                    *reinterpret_cast<unsigned*>(sHT + off0 + 512) = hp[j + 4];
                }
            }
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const unsigned v0 = xdh[i][jj];
                hp[jj]            = v0 | (__shfl_xor(v0, SHFL_VR, 64) << 16);
            }
            if ((vr & 1) == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int off0                                 = swz32(rbase + 4 * j, vr);
                    *reinterpret_cast<unsigned*>(sDT + off0)       = hp[j];
                    *reinterpret_cast<unsigned*>(sDT + off0 + 512) = hp[j + 4];
                }
            }
        }
    };

    auto compute_pass = [&]() {
        const unsigned short* const do0 = sDo + tr * kVB + col0;
        const unsigned short* const do1 = sDo + tr * kVB + col1;
        const unsigned short* const dv0 = sDv + tr * kVB + col0;
        const unsigned short* const dv1 = sDv + tr * kVB + col1;
        const unsigned short* const vn0 = sVn + tr * kVB + col0;
        const unsigned short* const vn1 = sVn + tr * kVB + col1;
        const unsigned short* const ht0 = sHT + lo * kVB + col0;
        const unsigned short* const ht1 = sHT + lo * kVB + col1;
        const unsigned short* const dt0 = sDT + lo * kVB + col0;
        const unsigned short* const dt1 = sDT + lo * kVB + col1;
        const unsigned short* const vs0 = sVn + lo * kVB + col0;
        const unsigned short* const vs1 = sVn + lo * kVB + col1;

        const v4s ado0 = *reinterpret_cast<const v4s*>(do0);
        const v4s adv0 = *reinterpret_cast<const v4s*>(dv0);
        const v4s avn0 = *reinterpret_cast<const v4s*>(vn0);
        const v4s ado1 = *reinterpret_cast<const v4s*>(do1);
        const v4s adv1 = *reinterpret_cast<const v4s*>(dv1);
        const v4s avn1 = *reinterpret_cast<const v4s*>(vn1);

#pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
            if (ts <= wave) {
                dsacc[ts] = mmac(ado0, *reinterpret_cast<const v4s*>(vs0 + ts * 16 * kVB), dsacc[ts]);
                dsacc[ts] = mmac(ado1, *reinterpret_cast<const v4s*>(vs1 + ts * 16 * kVB), dsacc[ts]);
            }
        }
#pragma unroll
        for (int tk = 0; tk < kKT; ++tk) {
            const int off = tk * 16 * kVB;
            const v4s bh0 = *reinterpret_cast<const v4s*>(ht0 + off);
            const v4s bh1 = *reinterpret_cast<const v4s*>(ht1 + off);
            dqacc[tk]     = mmac(ado0, bh0, dqacc[tk]);
            dqacc[tk]     = mmac(ado1, bh1, dqacc[tk]);
            dwacc[tk]     = mmac(adv0, bh0, dwacc[tk]);
            dwacc[tk]     = mmac(adv1, bh1, dwacc[tk]);
            dkacc[tk]     = mmac(avn0, *reinterpret_cast<const v4s*>(dt0 + off), dkacc[tk]);
            dkacc[tk]     = mmac(avn1, *reinterpret_cast<const v4s*>(dt1 + off), dkacc[tk]);
        }
    };

    u16x8 xk[NQ64], xq[NQ64];
    auto load_qk_half = [&](int ks) {
#pragma unroll
        for (int i = 0; i < NQ64; ++i) {
            const int e         = tid + i * kThreads;
            const std::size_t o =
                (row0 + e / kCPS64) * qkRow + static_cast<std::size_t>(hk) * K + ks * 64 + (e % kCPS64) * 8;
            xk[i] = *reinterpret_cast<const u16x8*>(k + o);
            xq[i] = *reinterpret_cast<const u16x8*>(q + o);
        }
    };

#pragma unroll 1
    for (int sp = 0; sp < NP; ++sp) {
        if (sp > 0) __syncthreads();
        stage_pass();
        asm volatile("" ::: "memory");  // release old x* VGPRs before issuing next pass loads
        if (sp + 1 < NP) load_pass(sp + 1);
        __syncthreads();
        compute_pass();
    }
    __syncthreads();  // Phase 1 tiles dead

    // Issue q/k half 0 loads after Phase 1 dies (overlaps with dw store + ds build, saves 16 VGPRs at peak!).
    load_qk_half(0);

    // ---- Wave-local full-K output staging helper (zero block barriers!) ----
    auto store_full = [&](const v4f* acc, float mul, uint16_t* dst) {
#pragma unroll
        for (int p = 0; p < kKT / 2; ++p) {
            const v4f a = acc[2 * p] * mul, c = acc[2 * p + 1] * mul;
            *reinterpret_cast<u16x8*>(sOut + tr * OS + (hq + 4 * p) * 8) =
                u16x8{f2bf(a[0]), f2bf(a[1]), f2bf(a[2]), f2bf(a[3]), f2bf(c[0]), f2bf(c[1]), f2bf(c[2]), f2bf(c[3])};
        }
        __builtin_amdgcn_wave_barrier();
        constexpr int kStoreIters = (16 * kCPS) / 64;
#pragma unroll
        for (int it = 0; it < kStoreIters; ++it) {
            const int e  = lane + it * 64;
            const int rr = wave * 16 + e / kCPS, cc = (e % kCPS) * 8;
            *reinterpret_cast<u16x8*>(dst + ((row0 + rr) * HV + hv) * K + cc) =
                *reinterpret_cast<const u16x8*>(sOut + rr * OS + cc);
        }
        __builtin_amdgcn_wave_barrier();
    };

    // ---- Store dw and build ds (af + sDSs) ----
    store_full(dwacc, -1.0f, dw);
    const float gt = sGc[tr], gl = sGc[kC - 1];
    const float et = exp2f(gt) * scale, ek = exp2f(gl - gt);
    v4s af[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        af[ts] = v4s{0, 0, 0, 0};
        if (ts <= wave) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int sc            = ts * 16 + hq + 4 * i;
                const float x           = (sc <= tr) ? dsacc[ts][i] * exp2f(gt - sGc[sc]) * scale : 0.0f;
                const unsigned short xb = f2bf(x);
                af[ts][i]               = static_cast<short>(xb);
                sDSs[sc * KTS + tr]     = xb;
            }
        }
    }
#pragma unroll
    for (int tk = 0; tk < kKT; ++tk) {
        dqacc[tk] *= et;
        dkacc[tk] *= ek;
    }
    __syncthreads();  // all waves finished dw store (sOut free) & sDSs written

    auto stage_t64 = [&](unsigned short* dstT, const u16x8* x, const float* rstd_s, bool permuted) {
#pragma unroll
        for (int i = 0; i < NQ64; ++i) {
            const int e    = tid + i * kThreads;
            const int s    = e / kCPS64, cm = e % kCPS64, p = cm >> 2, mm = cm & 3;
            const int col  = permuted ? ((s & ~15) | ((s & 3) << 2) | ((s >> 2) & 3)) : s;
            const float r  = rstd_s ? rstd_s[s] : 1.0f;
            const int shfl = permuted ? 32 : 8;
            const bool wr  = permuted ? ((s & 4) == 0) : ((s & 1) == 0);
            unsigned wp[8];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const unsigned v0 = rstd_s ? static_cast<unsigned>(f2bf(bf2f(x[i][jj]) * r))
                                           : static_cast<unsigned>(x[i][jj]);
                wp[jj]            = v0 | (__shfl_xor(v0, shfl, 64) << 16);
            }
            if (wr) {
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int row = (2 * p + (jj >> 2)) * 16 + mm + 4 * (jj & 3);
                    *reinterpret_cast<unsigned*>(dstT + row * KTS + col) = wp[jj];
                }
            }
        }
    };

    const int pst = (tr & ~15) | ((tr & 3) << 2) | ((tr >> 2) & 3);
    float dgl     = s1 * exp2f(gl);
    float dot_q   = 0.0f;
    float dot_k   = 0.0f;
    // Only save half-0 normalized q in registers (half-1 stays live in sQT after ks loop!).
    unsigned qn_pack0[4][2];

#pragma unroll
    for (int ks = 0; ks < kHalfK; ++ks) {
        stage_t64(sKT, xk, k_rstd ? sKr : nullptr, true);
        stage_t64(sQT, xq, q_rstd ? sQr : nullptr, false);
        if (ks + 1 < kHalfK) load_qk_half(ks + 1);
        __syncthreads();

        const int tk0 = ks * 4;
#pragma unroll
        for (int lt = 0; lt < 4; ++lt) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dgl += dkacc[tk0 + lt][i] * bf2f(sKT[(lt * 16 + hq + 4 * i) * KTS + pst]);
        }
#pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
            if (ts <= wave) {
#pragma unroll
                for (int lt = 0; lt < 4; ++lt)
                    dqacc[tk0 + lt] =
                        mmac(af[ts], *reinterpret_cast<const v4s*>(sKT + (lt * 16 + lo) * KTS + ts * 16 + hq * 4),
                             dqacc[tk0 + lt]);
            }
        }
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            if (tt >= wave) {
                const v4s a = *reinterpret_cast<const v4s*>(sDSs + (wave * 16 + lo) * KTS + tt * 16 + hq * 4);
#pragma unroll
                for (int lt = 0; lt < 4; ++lt)
                    dkacc[tk0 + lt] =
                        mmac(a, *reinterpret_cast<const v4s*>(sQT + (lt * 16 + lo) * KTS + tt * 16 + hq * 4),
                             dkacc[tk0 + lt]);
            }
        }
#pragma unroll
        for (int lt = 0; lt < 4; ++lt) {
            unsigned short qb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = (lt * 16 + hq + 4 * i) * KTS;
                qb[i]        = sQT[rr + tr];
                dot_q       += dqacc[tk0 + lt][i] * bf2f(qb[i]);
                dot_k       += dkacc[tk0 + lt][i] * bf2f(sKT[rr + pst]);
            }
            if (ks == 0 && kHalfK > 1) {
                qn_pack0[lt][0] = static_cast<unsigned>(qb[0]) | (static_cast<unsigned>(qb[1]) << 16);
                qn_pack0[lt][1] = static_cast<unsigned>(qb[2]) | (static_cast<unsigned>(qb[3]) << 16);
            }
        }
        if (ks + 1 < kHalfK) __syncthreads();
    }

    dgl = wave_sum(dgl);
    if (lane == 0) sRed[wave] = dgl;
    dot_q = rsum4(dot_q);
    dot_k = rsum4(dot_k);

    if (fuse_q_l2norm_bwd) {
        const float qrt = sQr[tr];
        if constexpr (kHalfK > 1) {
#pragma unroll
            for (int lt = 0; lt < 4; ++lt) {
                const unsigned p0 = qn_pack0[lt][0], p1 = qn_pack0[lt][1];
                dqacc[lt][0] = qrt * (dqacc[lt][0] - bf2f(static_cast<unsigned short>(p0 & 0xffffu)) * dot_q);
                dqacc[lt][1] = qrt * (dqacc[lt][1] - bf2f(static_cast<unsigned short>(p0 >> 16)) * dot_q);
                dqacc[lt][2] = qrt * (dqacc[lt][2] - bf2f(static_cast<unsigned short>(p1 & 0xffffu)) * dot_q);
                dqacc[lt][3] = qrt * (dqacc[lt][3] - bf2f(static_cast<unsigned short>(p1 >> 16)) * dot_q);
            }
        }
        constexpr int last_tk0 = (kHalfK - 1) * 4;
#pragma unroll
        for (int lt = 0; lt < 4; ++lt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qv         = bf2f(sQT[(lt * 16 + hq + 4 * i) * KTS + tr]);
                dqacc[last_tk0 + lt][i] = qrt * (dqacc[last_tk0 + lt][i] - qv * dot_q);
            }
        }
    }
    __syncthreads();  // sRed ready; all waves done reading sQT -> sOut free

    if (hq == 0) {
        float dgr = dot_q - dot_k;
        if (tr == kC - 1) dgr += (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
        dg[(row0 + tr) * HV + hv] = dgr;
    }

    store_full(dqacc, 1.0f, dq);
    store_full(dkacc, 1.0f, dk);
}

}  // namespace

extern "C" int flash_train_gdn_bwd_dqkwg_dg_planes(int K) {
    (void)K;
    return 1;
}

extern "C" int flash_train_gdn_bwd_dqkwg_bf16(const FlashTrainGDNBwdDqkwgArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->v_new || !a->do_ || !a->dv2 || !a->h || !a->dh || !a->gc || !a->dq || !a->dk ||
        !a->dw || !a->dg)
        return 1;
    if (a->S % kC || a->HV % a->H || a->B <= 0 || a->S <= 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((a->S / kC) * a->B * a->HV));
#define L(KK, VV)                                                                                                      \
    if (a->K == KK && a->V == VV) {                                                                                    \
        hipLaunchKernelGGL((gdn_bwd_dqkwg_kernel<KK, VV>), grid, dim3(kThreads), 0, st, a->q, a->k, a->v_new, a->do_,  \
                           a->dv2, a->h, a->dh, a->gc, a->q_rstd, a->k_rstd, a->dq, a->dk, a->dw, a->dg, a->S, a->H,   \
                           a->HV, a->B, a->scale, a->fuse_q_l2norm_bwd);                                               \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                                \
    }
    L(128, 128)
    L(64, 128)
    L(128, 64)
    L(64, 64)
#undef L
    return 2;
}
