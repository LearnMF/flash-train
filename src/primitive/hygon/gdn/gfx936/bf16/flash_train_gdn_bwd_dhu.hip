// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// B2 dhu: serial reverse state-gradient recursion for GDN backward (gfx936, chunk = 64).
// Unified 1-wave CU-matched adaptive BV in {16, 32, 64} (TP8/TP4 -> BV=16, TP2 -> BV=32, TP1 -> BV=64),
// 4 waves (256 threads), 0-conflict XOR-swizzled LDS (zero padding), wave-split double-buffered scalar
// g/k_rstd/q_rstd loads (up to 8x fewer global_load_dword), CTA-uniform SGPR bases + 32-bit byte
// offsets (saddr global ops), unconditional clamped-index prefetch + inline asm lds_barrier().
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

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
constexpr int kNW      = 4;
constexpr int kThreads = 64 * kNW;

__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template<typename T>
__device__ __forceinline__ T* dga_b(T* base, uint32_t byte_off) {
    using C = typename std::conditional<std::is_const<T>::value, const char*, char*>::type;
    return reinterpret_cast<T*>(reinterpret_cast<C>(base) + byte_off);
}

__device__ __forceinline__ int h8(int r) { return (r & 7) ^ (((r >> 3) & 3) << 1); }
template<int K>
__device__ __forceinline__ int swzK(int r, int c) {
    return r * K + (c ^ (h8(r) << 3));
}
// 0-conflict across sX/sDT/sVT for BV=16/32; for BV=64, tv-invariant swz64_64 keeps all 4 tv tiles
// sharing the exact same 4 base offsets (+tv*2048B immediate in ds_read_b64), avoiding LICM VGPR spill.
template<int BV>
__device__ __forceinline__ int swz64_dv(int r, int c) {
    if constexpr (BV == 64) {
        return r * kC + (c ^ ((r & 15) << 2));
    } else {
        return r * kC + (c ^ (((r & 15) ^ (((r >> 4) & 1) << 2)) << 2));
    }
}
__device__ __forceinline__ int swz64_x(int r, int c) {
    return r * kC + (c ^ (((r & 15) ^ (((r >> 4) & 1) << 2)) << 2));
}

template<int K, int BV, bool DH_VK>
__global__ __launch_bounds__(kThreads) void gdn_bwd_dhu_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ dout, const uint16_t* __restrict__ dv, const float* __restrict__ g,
    const float* __restrict__ q_rstd, const float* __restrict__ k_rstd, const float* __restrict__ dht,
    uint16_t* __restrict__ dh, uint16_t* __restrict__ dv2, float* __restrict__ dh0, int S, int H, int HV, int V,
    float scale) {
    static_assert(K == 64 || K == 128, "K must be 64 or 128");
    static_assert(BV == 16 || BV == 32 || BV == 64, "BV must be 16, 32, or 64");
    constexpr int KT16  = K / 16;
    constexpr int VT16  = BV / 16;
    constexpr int KW    = K / kNW;
    constexpr int TKW   = KW / 16;
    constexpr int TPW   = VT16 * TKW;
    constexpr int NK8   = KW / 8;
    constexpr int NP    = BV >= 32 ? (BV / 32) : 1;
    constexpr int H_TOT = K * BV / 8;

    __shared__ __align__(16) unsigned short sDh[BV * K];
    __shared__ __align__(16) unsigned short sX[kNW * KW * kC];
    __shared__ __align__(16) unsigned short sDT[BV * kC];
    __shared__ __align__(16) unsigned short sVT[BV * kC];
    __shared__ float sG[2][kC], sKr[2][kC], sQr[2][kC];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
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
        const int tv = i / TKW, tk = wave * TKW + i % TKW;
        if (dht == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else if constexpr (DH_VK) {
            hreg[i] = *reinterpret_cast<const v4f*>(dht + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K +
                                                    tk * 16 + 4 * hq);
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = dht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    const std::size_t rowHK  = static_cast<std::size_t>(H) * K;
    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const uint16_t* kB       = k + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* qB       = q + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* doB      = dout + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* dvB      = dv + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* dv2B           = dv2 + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const float* gB          = g + static_cast<std::size_t>(b) * S * HV + hv;
    const std::size_t rkBase = static_cast<std::size_t>(b) * S * H + hk;
    uint16_t* dhB_vk         = dh + (static_cast<std::size_t>(b) * NT * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
    uint16_t* dhB_kv         = dh + (static_cast<std::size_t>(b) * NT * HV + hv) * K * V + v0;
    const std::size_t chunkH = static_cast<std::size_t>(HV) * K * V;

    // Precompute 32-bit byte offsets once for saddr global_load / global_store
    const uint32_t rowHK_b  = static_cast<uint32_t>(rowHK * 2);
    const uint32_t rowHVK_b = static_cast<uint32_t>(rowHVK * 2);
    const uint32_t rowHVV_b = static_cast<uint32_t>(rowHVV * 2);
    const uint32_t offK_b   = static_cast<uint32_t>((tw * rowHK + 8 * hq) * 2);
    const int rt0           = (lane / NK8) * NK8;
    const int xc            = (lane % NK8) * 8;
    const uint32_t offQ_b   = static_cast<uint32_t>((rt0 * rowHK + wave * KW + xc) * 2);
    const uint32_t offW_b   = static_cast<uint32_t>((rt0 * rowHVK + wave * KW + xc) * 2);
    const int dt_64         = 2 * (tid >> 3);
    const int dv_64         = (tid & 7) * 8;
    const int dt_sm         = tid >> 2;
    const int dv_sm         = (tid & 3) * (BV == 32 ? 8 : 4);
    const uint32_t offD_b   = static_cast<uint32_t>(((BV == 64 ? dt_64 : dt_sm) * rowHVV + (BV == 64 ? dv_64 : dv_sm)) * 2);
    const uint32_t offV_b   = static_cast<uint32_t>((tw * rowHVV + (BV >= 32 ? 8 * hq : 4 * hq)) * 2);
    const uint32_t lane_hv_b = static_cast<uint32_t>(lane * HV * 4);
    const uint32_t lane_h_b  = static_cast<uint32_t>(lane * H * 4);

    u16x8 pa[KT16 / 2];
    u16x8 pq[NK8], pw[NK8];
    u16x8 pd32[NP];
    u16x4 pd16;
    u16x8 pv32[NP];
    u16x4 pv16;
    float psc = 1.0f;

    auto prefetch_a = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* kc   = kB + t0 * rowHK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(dga_b(kc, offK_b + 64u * j));
        const uint16_t* qc = qB + t0 * rowHK;
#pragma unroll
        for (int r = 0; r < NK8; ++r) pq[r] = *reinterpret_cast<const u16x8*>(dga_b(qc, offQ_b + r * rowHK_b));
        const uint16_t* dc = doB + t0 * rowHVV;
        if constexpr (BV == 64) {
            pd32[0] = *reinterpret_cast<const u16x8*>(dga_b(dc, offD_b));
            pd32[1] = *reinterpret_cast<const u16x8*>(dga_b(dc, offD_b + rowHVV_b));
        } else if constexpr (BV == 32) {
            pd32[0] = *reinterpret_cast<const u16x8*>(dga_b(dc, offD_b));
        } else {
            pd16 = *reinterpret_cast<const u16x4*>(dga_b(dc, offD_b));
        }
        // Wave-split scalar loads: Wave 0 -> g, Wave 1 -> k_rstd, Wave 2 -> q_rstd, Wave 3 -> none.
        if (wave == 0) {
            psc = *dga_b(gB + t0 * HV, lane_hv_b);
        } else if (wave == 1) {
            psc = k_rstd ? *dga_b(k_rstd + rkBase + t0 * H, lane_h_b) : 1.0f;
        } else if (wave == 2) {
            psc = q_rstd ? *dga_b(q_rstd + rkBase + t0 * H, lane_h_b) : 1.0f;
        }
    };
    auto prefetch_w = [&](int n) {
        const uint16_t* wc = wB + static_cast<std::size_t>(n) * kC * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r) pw[r] = *reinterpret_cast<const u16x8*>(dga_b(wc, offW_b + r * rowHVK_b));
    };
    auto prefetch_v = [&](int n) {
        const uint16_t* vc = dvB + static_cast<std::size_t>(n) * kC * rowHVV;
        if constexpr (BV >= 32) {
#pragma unroll
            for (int P = 0; P < NP; ++P) pv32[P] = *reinterpret_cast<const u16x8*>(dga_b(vc, offV_b + 64u * P));
        } else {
            pv16 = *reinterpret_cast<const u16x4*>(dga_b(vc, offV_b));
        }
    };

    // Prologue: prefetch chunk NT-1; publish scalars to slot ((NT-1)&1) while pw/pv overlap across barrier.
    prefetch_a(NT - 1);
    prefetch_w(NT - 1);
    prefetch_v(NT - 1);
    {
        const int s0 = (NT - 1) & 1;
        if (wave == 0) sG[s0][lane] = psc;
        if (wave == 1) sKr[s0][lane] = psc;
        if (wave == 2) sQr[s0][lane] = psc;
    }
    lds_barrier();

    unsigned short* xw = sX + wave * KW * kC;
    auto write_x       = [&](const u16x8* p) {
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            unsigned short* xp = xw + swz64_x(xc + qq, rt0);
            if constexpr (NK8 == 4) {
                *reinterpret_cast<u16x4*>(xp) = u16x4{p[0][qq], p[1][qq], p[2][qq], p[3][qq]};
            } else {
                *reinterpret_cast<unsigned*>(xp) =
                    static_cast<unsigned>(p[0][qq]) | (static_cast<unsigned>(p[1][qq]) << 16);
            }
        }
    };

    for (int n = NT - 1; n >= 0; --n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const int prev_n     = (n > 0) ? (n - 1) : 0;
        const int cur        = n & 1;
        const int nxt        = prev_n & 1;

        // ---- stage dh bf16 -> sDh and do'^T -> sDT (scalars already in sG[cur]/sQr[cur]) ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            const int vr = tv * 16 + lo, cc = tk * 16 + 4 * hq;
            *reinterpret_cast<u16x4*>(sDh + swzK<K>(vr, cc)) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        if constexpr (BV == 64) {
            const float s0 = exp2f(sG[cur][dt_64]) * sQr[cur][dt_64];
            const float s1 = exp2f(sG[cur][dt_64 + 1]) * sQr[cur][dt_64 + 1];
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
                *reinterpret_cast<unsigned*>(sDT + swz64_dv<BV>(dv_64 + qq, dt_64)) =
                    static_cast<unsigned>(f2bf(bf2f(pd32[0][qq]) * s0)) |
                    (static_cast<unsigned>(f2bf(bf2f(pd32[1][qq]) * s1)) << 16);
            }
        } else if constexpr (BV == 32) {
            const float sc = exp2f(sG[cur][dt_sm]) * sQr[cur][dt_sm];
#pragma unroll
            for (int qq = 0; qq < 8; ++qq)
                sDT[swz64_dv<BV>(dv_sm + qq, dt_sm)] = f2bf(bf2f(pd32[0][qq]) * sc);
        } else {
            const float sc = exp2f(sG[cur][dt_sm]) * sQr[cur][dt_sm];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
                sDT[swz64_dv<BV>(dv_sm + qq, dt_sm)] = f2bf(bf2f(pd16[qq]) * sc);
        }
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];

        // B1: prev chunk GEMM3 done reading sVT; this chunk sDh & sDT ready.
        lds_barrier();

        const float cg_last = sG[cur][kC - 1];
        const float cg_tw   = sG[cur][tw];
        const float ckr_tw  = sKr[cur][tw];
        const float decay   = exp2f(cg_last);

        // ---- q^T -> wave-private sX, then unconditional prefetch_a(prev_n) ----
        write_x(pq);
        prefetch_a(prev_n);

        // ---- store dh from sDh ----
        {
            if constexpr (DH_VK) {
                uint16_t* hc = dhB_vk + static_cast<std::size_t>(n) * chunkH;
#pragma unroll
                for (int e = tid; e < H_TOT; e += kThreads) {
                    const int vr = e / (K / 8), c = (e % (K / 8)) * 8;
                    *reinterpret_cast<u16x8*>(dga_b(hc, static_cast<uint32_t>((vr * K + c) * 2))) =
                        *reinterpret_cast<const u16x8*>(sDh + swzK<K>(vr, c));
                }
            } else {
                uint16_t* hc      = dhB_kv + static_cast<std::size_t>(n) * chunkH;
                constexpr int UPR = BV / 8;
#pragma unroll
                for (int e = tid; e < H_TOT; e += kThreads) {
                    const int kk = e / UPR, uv8 = (e % UPR) * 8;
                    u16x8 x;
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) x[qq] = sDh[swzK<K>(uv8 + qq, kk)];
                    *reinterpret_cast<u16x8*>(dga_b(hc, static_cast<uint32_t>((kk * V + uv8) * 2))) = x;
                }
            }
        }

        // ---- GEMM2: dh = 2^(g_last) dh + scale * q'^T do' ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const int vr = tv * 16 + lo, xr = tkl * 16 + pl;
            v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(sDT + swz64_dv<BV>(vr, k0 + hi4)),
                    *reinterpret_cast<const v4s*>(xw + swz64_x(xr, k0 + hi4)), acc);
#pragma unroll
            for (int r = 0; r < 4; ++r) hreg[i][r] = hreg[i][r] * decay + acc[r] * scale;
        }

        // ---- w^T -> wave-private sX, then unconditional prefetch_w(prev_n) ----
        write_x(pw);
        prefetch_w(prev_n);

        // ---- GEMM1: dv2[t][v] = dv + 2^(g_last-g_t) * k_rstd_t * (k[t] . dh^T[v]) ----
        {
            const float dec = exp2f(cg_last - cg_tw) * ckr_tw;
            uint16_t* oc    = dv2B + t0 * rowHVV;
            if constexpr (BV >= 32) {
#pragma unroll
                for (int P = 0; P < NP; ++P) {
                    const int r0 = 32 * P + 8 * (lo & 3) + (lo >> 2);
                    const int r1 = r0 + 4;
                    v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int jj = 0; jj < KT16 / 2; ++jj) {
                        const int col   = 32 * jj + 8 * hq;
                        const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sDh + swzK<K>(r0, col));
                        const u16x8 bb1 = *reinterpret_cast<const u16x8*>(sDh + swzK<K>(r1, col));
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
                        const float x                        = bf2f(pv32[P][e]) + dec * (e < 4 ? acc0[e] : acc1[e - 4]);
                        const unsigned short ob              = f2bf(x);
                        o8[e]                                = ob;
                        sVT[swz64_dv<BV>(32 * P + 8 * hq + e, tw)]  = static_cast<unsigned short>(ob ^ 0x8000u);
                    }
                    *reinterpret_cast<u16x8*>(dga_b(oc, offV_b + 64u * P)) = o8;
                }
            } else {
                const int r0 = pl;
                v4f acc0     = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const int col   = 32 * jj + 8 * hq;
                    const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sDh + swzK<K>(r0, col));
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
                    const float x              = bf2f(pv16[e]) + dec * acc0[e];
                    const unsigned short ob    = f2bf(x);
                    o4[e]                      = ob;
                    sVT[swz64_dv<BV>(4 * hq + e, tw)] = static_cast<unsigned short>(ob ^ 0x8000u);
                }
                *reinterpret_cast<u16x4*>(dga_b(oc, offV_b)) = o4;
            }
        }
        prefetch_v(prev_n);

        // Publish prev_n's wave-split scalars into double-buffer slot nxt before B2 (zero extra barrier!)
        if (wave == 0) sG[nxt][lane] = psc;
        if (wave == 1) sKr[nxt][lane] = psc;
        if (wave == 2) sQr[nxt][lane] = psc;

        // B2: sVT & next scalars ready; everyone done reading sDh and sDT.
        lds_barrier();

        // ---- GEMM3: dh -= w^T dv2 ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const int vr = tv * 16 + lo, xr = tkl * 16 + pl;
            v4f acc = hreg[i];
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(sVT + swz64_dv<BV>(vr, k0 + hi4)),
                    *reinterpret_cast<const v4s*>(xw + swz64_x(xr, k0 + hi4)), acc);
            hreg[i] = acc;
        }
    }

    if (dh0 != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            if constexpr (DH_VK) {
                *reinterpret_cast<v4f*>(dh0 + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K + tk * 16 +
                                        4 * hq) = hreg[i];
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    dh0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] =
                        hreg[i][r];
            }
        }
    }
}

template<int K, bool DH_VK>
__global__ __launch_bounds__(kThreads) void gdn_bwd_dhu_bv64_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ dout, const uint16_t* __restrict__ dv, const float* __restrict__ g,
    const float* __restrict__ q_rstd, const float* __restrict__ k_rstd, const float* __restrict__ dht,
    uint16_t* __restrict__ dh, uint16_t* __restrict__ dv2, float* __restrict__ dh0, int S, int H, int HV, int V,
    float scale) {
    constexpr int BV    = 64;
    constexpr int KT16  = K / 16;
    constexpr int KW    = K / kNW;
    constexpr int TKW   = KW / 16;
    constexpr int TPW   = 4 * TKW;
    constexpr int NK8   = KW / 8;
    constexpr int NH8   = K * BV / 8 / kThreads;
    constexpr int XSTR  = kC + 4;
    constexpr int DSTR  = kC + 4;
    constexpr int VTSTR = kC + 4;

    __shared__ __align__(16) unsigned short sDh[BV * K];
    __shared__ __align__(16) unsigned short sX[kNW * KW * XSTR];
    __shared__ __align__(16) unsigned short sDT[BV * DSTR];
    __shared__ __align__(16) unsigned short sVT[BV * VTSTR];
    __shared__ float sG[2][kC], sKr[2][kC], sQr[2][kC];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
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
        const int tv = i / TKW, tk = wave * TKW + i % TKW;
        if (dht == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else if constexpr (DH_VK) {
            hreg[i] = *reinterpret_cast<const v4f*>(dht + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K +
                                                    tk * 16 + 4 * hq);
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = dht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    const std::size_t rowHK  = static_cast<std::size_t>(H) * K;
    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const uint16_t* kB       = k + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* qB       = q + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* doB      = dout + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* dvB      = dv + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* dv2B           = dv2 + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const float* gB          = g + static_cast<std::size_t>(b) * S * HV + hv;
    const std::size_t rkBase = static_cast<std::size_t>(b) * S * H + hk;
    uint16_t* dhB_vk         = dh + (static_cast<std::size_t>(b) * NT * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
    uint16_t* dhB_kv         = dh + (static_cast<std::size_t>(b) * NT * HV + hv) * K * V + v0;
    const std::size_t chunkH = static_cast<std::size_t>(HV) * K * V;

    const uint32_t rowHK_b   = static_cast<uint32_t>(rowHK * 2);
    const uint32_t rowHVK_b  = static_cast<uint32_t>(rowHVK * 2);
    const uint32_t rowHVV_b  = static_cast<uint32_t>(rowHVV * 2);
    const uint32_t offK_b    = static_cast<uint32_t>((tw * rowHK + 8 * hq) * 2);
    const int rt0            = (lane / NK8) * NK8;
    const int xc             = (lane % NK8) * 8;
    const uint32_t offQ_b    = static_cast<uint32_t>((rt0 * rowHK + wave * KW + xc) * 2);
    const uint32_t offW_b    = static_cast<uint32_t>((rt0 * rowHVK + wave * KW + xc) * 2);
    const int dt0            = 2 * (tid >> 3), dv8 = (tid & 7) * 8;
    const uint32_t offD_b    = static_cast<uint32_t>((dt0 * rowHVV + dv8) * 2);
    const uint32_t offV_b    = static_cast<uint32_t>((tw * rowHVV + 8 * hq) * 2);
    const uint32_t lane_hv_b = static_cast<uint32_t>(lane * HV * 4);
    const uint32_t lane_h_b  = static_cast<uint32_t>(lane * H * 4);

    u16x8 pa[KT16 / 2];
    u16x8 pq[NK8], pw[NK8], pd[2], pv[2];
    float psc = 1.0f;

    auto prefetch_a = [&](int n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const uint16_t* kc   = kB + t0 * rowHK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(dga_b(kc, offK_b + 64u * j));
        const uint16_t* qc = qB + t0 * rowHK;
#pragma unroll
        for (int r = 0; r < NK8; ++r) pq[r] = *reinterpret_cast<const u16x8*>(dga_b(qc, offQ_b + r * rowHK_b));
        const uint16_t* dc = doB + t0 * rowHVV;
        pd[0]              = *reinterpret_cast<const u16x8*>(dga_b(dc, offD_b));
        pd[1]              = *reinterpret_cast<const u16x8*>(dga_b(dc, offD_b + rowHVV_b));
        if (wave == 0) {
            psc = *dga_b(gB + t0 * HV, lane_hv_b);
        } else if (wave == 1) {
            psc = k_rstd ? *dga_b(k_rstd + rkBase + t0 * H, lane_h_b) : 1.0f;
        } else if (wave == 2) {
            psc = q_rstd ? *dga_b(q_rstd + rkBase + t0 * H, lane_h_b) : 1.0f;
        }
    };
    auto prefetch_w = [&](int n) {
        const uint16_t* wc = wB + static_cast<std::size_t>(n) * kC * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r) pw[r] = *reinterpret_cast<const u16x8*>(dga_b(wc, offW_b + r * rowHVK_b));
    };
    auto prefetch_v = [&](int n) {
        const uint16_t* vc = dvB + static_cast<std::size_t>(n) * kC * rowHVV;
#pragma unroll
        for (int P = 0; P < 2; ++P) pv[P] = *reinterpret_cast<const u16x8*>(dga_b(vc, offV_b + 64u * P));
    };
    prefetch_a(NT - 1);
    prefetch_w(NT - 1);
    prefetch_v(NT - 1);
    {
        const int s0 = (NT - 1) & 1;
        if (wave == 0) sG[s0][lane] = psc;
        if (wave == 1) sKr[s0][lane] = psc;
        if (wave == 2) sQr[s0][lane] = psc;
    }
    lds_barrier();

    unsigned short* xw = sX + wave * KW * XSTR;
    auto write_x       = [&](const u16x8* p) {
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            unsigned short* xp = xw + (xc + qq) * XSTR + rt0;
            if constexpr (NK8 == 4) {
                *reinterpret_cast<u16x4*>(xp) = u16x4{p[0][qq], p[1][qq], p[2][qq], p[3][qq]};
            } else {
                *reinterpret_cast<unsigned*>(xp) =
                    static_cast<unsigned>(p[0][qq]) | (static_cast<unsigned>(p[1][qq]) << 16);
            }
        }
    };

    for (int n = NT - 1; n >= 0; --n) {
        const std::size_t t0 = static_cast<std::size_t>(n) * kC;
        const int prev_n     = (n > 0) ? (n - 1) : 0;
        const int cur        = n & 1;
        const int nxt        = prev_n & 1;

#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            *reinterpret_cast<u16x4*>(sDh + swzK<K>(tv * 16 + lo, tk * 16 + 4 * hq)) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        {
            const float s0 = exp2f(sG[cur][dt0]) * sQr[cur][dt0];
            const float s1 = exp2f(sG[cur][dt0 + 1]) * sQr[cur][dt0 + 1];
#pragma unroll
            for (int qq = 0; qq < 8; ++qq)
                *reinterpret_cast<unsigned*>(sDT + (dv8 + qq) * DSTR + dt0) =
                    static_cast<unsigned>(f2bf(bf2f(pd[0][qq]) * s0)) |
                    (static_cast<unsigned>(f2bf(bf2f(pd[1][qq]) * s1)) << 16);
        }
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];
        lds_barrier();

        const float g_last = sG[cur][kC - 1];
        const float g_tw   = sG[cur][tw];
        const float kr_tw  = sKr[cur][tw];
        const float decay  = exp2f(g_last);

        write_x(pq);
        prefetch_a(prev_n);

        {
            if constexpr (DH_VK) {
                uint16_t* hc = dhB_vk + static_cast<std::size_t>(n) * chunkH;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int e = tid + r * kThreads, vr = e / (K / 8), c = (e % (K / 8)) * 8;
                    *reinterpret_cast<u16x8*>(dga_b(hc, static_cast<uint32_t>((vr * K + c) * 2))) =
                        *reinterpret_cast<const u16x8*>(sDh + swzK<K>(vr, c));
                }
            } else {
                uint16_t* hc      = dhB_kv + static_cast<std::size_t>(n) * chunkH;
                constexpr int UPR = BV / 8, HKSTEP = kThreads / UPR;
                const int hkk = tid / UPR, uv8 = (tid % UPR) * 8;
#pragma unroll 1
                for (int r = 0; r < NH8; ++r) {
                    const int kk = hkk + r * HKSTEP;
                    u16x8 x;
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) x[qq] = sDh[swzK<K>(uv8 + qq, kk)];
                    *reinterpret_cast<u16x8*>(dga_b(hc, static_cast<uint32_t>((kk * V + uv8) * 2))) = x;
                }
            }
        }

#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const unsigned short* ap = sDT + (tv * 16 + lo) * DSTR + hi4;
            const unsigned short* bp = xw + (tkl * 16 + pl) * XSTR + hi4;
            v4f acc                  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(*reinterpret_cast<const v4s*>(ap + k0),
                                                             *reinterpret_cast<const v4s*>(bp + k0), acc);
#pragma unroll
            for (int r = 0; r < 4; ++r) hreg[i][r] = hreg[i][r] * decay + acc[r] * scale;
        }

        write_x(pw);
        prefetch_w(prev_n);

        {
            const float dec = exp2f(g_last - g_tw) * kr_tw;
            uint16_t* oc    = dv2B + t0 * rowHVV;
#pragma unroll
            for (int P = 0; P < 2; ++P) {
                const int r0 = 32 * P + 8 * (lo & 3) + (lo >> 2);
                const int r1 = r0 + 4;
                v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const int col   = 32 * jj + 8 * hq;
                    const u16x8 bb0 = *reinterpret_cast<const u16x8*>(sDh + swzK<K>(r0, col));
                    const u16x8 bb1 = *reinterpret_cast<const u16x8*>(sDh + swzK<K>(r1, col));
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
                    const float x                           = bf2f(pv[P][e]) + dec * (e < 4 ? acc0[e] : acc1[e - 4]);
                    const unsigned short ob                 = f2bf(x);
                    o[e]                                    = ob;
                    sVT[(32 * P + 8 * hq + e) * VTSTR + tw] = static_cast<unsigned short>(ob ^ 0x8000u);
                }
                *reinterpret_cast<u16x8*>(dga_b(oc, offV_b + 64u * P)) = o;
            }
        }
        prefetch_v(prev_n);
        if (wave == 0) sG[nxt][lane] = psc;
        if (wave == 1) sKr[nxt][lane] = psc;
        if (wave == 2) sQr[nxt][lane] = psc;
        lds_barrier();

#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const unsigned short* ap = sVT + (tv * 16 + lo) * VTSTR + hi4;
            const unsigned short* bp = xw + (tkl * 16 + pl) * XSTR + hi4;
            v4f acc                  = hreg[i];
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(*reinterpret_cast<const v4s*>(ap + k0),
                                                             *reinterpret_cast<const v4s*>(bp + k0), acc);
            hreg[i] = acc;
        }
    }

    if (dh0 != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            if constexpr (DH_VK) {
                *reinterpret_cast<v4f*>(dh0 + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K + tk * 16 +
                                        4 * hq) = hreg[i];
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    dh0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] =
                        hreg[i][r];
            }
        }
    }
}

template<int K, int BV, bool DH_VK>
int launch_one(const FlashTrainGDNBwdDhuArgs& a, hipStream_t st) {
    if (a.S % kC != 0 || a.V % BV != 0) return 2;
    dim3 grid(a.V / BV, a.B * a.HV);
    if constexpr (BV == 64) {
        hipLaunchKernelGGL((gdn_bwd_dhu_bv64_kernel<K, DH_VK>), grid, dim3(kThreads), 0, st, a.q, a.k, a.w, a.do_,
                           a.dv_local, a.gc, a.q_rstd, a.k_rstd, a.dht, a.dh, a.dv2, a.dh0, a.S, a.H, a.HV, a.V,
                           a.scale);
    } else {
        hipLaunchKernelGGL((gdn_bwd_dhu_kernel<K, BV, DH_VK>), grid, dim3(kThreads), 0, st, a.q, a.k, a.w, a.do_,
                           a.dv_local, a.gc, a.q_rstd, a.k_rstd, a.dht, a.dh, a.dv2, a.dh0, a.S, a.H, a.HV, a.V,
                           a.scale);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

template<int K, int BV>
int launch(const FlashTrainGDNBwdDhuArgs& a, hipStream_t st) {
    return a.dh_vk ? launch_one<K, BV, true>(a, st) : launch_one<K, BV, false>(a, st);
}

}  // namespace

extern "C" int flash_train_gdn_bwd_dhu_bf16(const FlashTrainGDNBwdDhuArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->w || !a->do_ || !a->dv_local || !a->gc || !a->dh || !a->dv2) return 1;
    if (a->B <= 0 || a->S <= 0 || a->H <= 0 || a->HV % a->H != 0) return 2;
    hipStream_t st      = static_cast<hipStream_t>(stream);
    const long long bhv = static_cast<long long>(a->B) * a->HV;
    int bv = 64;
    if (a->V % 16 == 0 && (a->V / 16) * bhv <= 80)
        bv = 16;
    else if (a->V % 32 == 0 && (a->V / 32) * bhv <= 80)
        bv = 32;
    if (a->K == 128 && bv == 64) return launch<128, 64>(*a, st);
    if (a->K == 128 && bv == 32) return launch<128, 32>(*a, st);
    if (a->K == 128 && bv == 16) return launch<128, 16>(*a, st);
    if (a->K == 64 && bv == 64) return launch<64, 64>(*a, st);
    if (a->K == 64 && bv == 32) return launch<64, 32>(*a, st);
    if (a->K == 64 && bv == 16) return launch<64, 16>(*a, st);
    return 2;
}
