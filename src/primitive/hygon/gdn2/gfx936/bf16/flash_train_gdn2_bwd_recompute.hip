// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Chunk-parallel backward recompute of (qg, kg, gclast, w, v_new) from saved (h, akk_inv).
// Replaces BOTH R1 (intra Gram + triangular solve) and R2 (serial state_h) in backward while
// keeping forward->backward activation memory equal to FLA's default (h + aqk + akk_inv = 201 MB @ 8k/TP1).
//
// Per (chunk, hv), 256 threads (4 waves), <= 28 KB LDS (2 CTAs/CU on gfx936):
//   1. Coalesced 16B load of akk_inv [64x64] -> LDS -> per-wave register A-fragments afr[0..wave].
//   2. K-side (KS=64 slices): DPP row_scan for gc -> store qg, kg, gclast -> stage kb2^T[64][68] ->
//      mmac w = akk_inv @ kb2 with flp B-row permutation -> 16B store w + keep full w[t, 0..K-1] in wreg[].
//   3. V-side (BV=64 slices): compute vw = bf16(v * wg) -> stage vw^T[64][68] & XOR-swizzled h[64][K]
//      (0 bank conflicts) -> mmac u = akk_inv @ vw -> bf16 round -> mmac wh = wreg @ h^T (same 32j+8hq
//      contraction order as state_h) -> 16B store v_new = bf16(u - wh).  u never touches HBM.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../common/flash_train_gdn2_bwd.h"
#include "../common/gdn2_chunk_mmac.h"

namespace {

using gdn2_mmac::bf2f;
using gdn2_mmac::f2bf;
using gdn2_mmac::u16x4;
using gdn2_mmac::v4f;
using gdn2_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;
constexpr int kNW      = 4;
constexpr int kThreads = 64 * kNW;
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kBS      = kC + 4;  // 68 bf16 = 136 B, bank-conflict-free ds_read_b64

__device__ __forceinline__ v4s half_lo(u16x8 x) {
    return __builtin_bit_cast(v4s, __builtin_shufflevector(x, x, 0, 1, 2, 3));
}
__device__ __forceinline__ v4s half_hi(u16x8 x) {
    return __builtin_bit_cast(v4s, __builtin_shufflevector(x, x, 4, 5, 6, 7));
}
__device__ __forceinline__ v4f mmac(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }
__device__ __forceinline__ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }

__device__ __forceinline__ void lds_barrier() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0xC07F);
    asm volatile("s_barrier" ::: "memory");
    asm volatile("" ::: "memory");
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

template<int K>
__device__ __forceinline__ int sw_h_off(int row, int c8) {
    const int sw = c8 ^ ((row & 1) << 2) ^ ((row >> 3) & 3);
    return row * K + sw * 8;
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
        const float* fp = static_cast<const float*>(base) + off;
        r.lo            = *reinterpret_cast<const v4f*>(fp);
        r.hi            = *reinterpret_cast<const v4f*>(fp + 4);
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

template<int K, int V, bool BF16_GBW>
__global__ __launch_bounds__(kThreads) void gdn2_bwd_recompute_wu_vnew_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const void* __restrict__ g, const void* __restrict__ bg, const void* __restrict__ wg,
    const uint16_t* __restrict__ akk_inv, const uint16_t* __restrict__ hst, const float* __restrict__ q_rstd,
    const float* __restrict__ k_rstd, uint16_t* __restrict__ w_out, uint16_t* __restrict__ kg_out,
    uint16_t* __restrict__ qg_out, uint16_t* __restrict__ vn_out, float* __restrict__ gl_out, int S, int H, int HV) {
    constexpr int KS  = K / 64;
    constexpr int VS  = V / 64;
    constexpr int K32 = K / 32;  // 2 (K=64) or 4 (K=128)
    constexpr int NH8 = (64 * K / 8) / kThreads;

    // 8704 B (sT) + 16384 B (sH, K=128) + 1024 B (sGT) = 26112 B < 32 KB -> 2 CTAs/CU
    __shared__ __align__(16) unsigned short sT[64 * kBS];
    __shared__ __align__(16) unsigned short sH[64 * K];
    __shared__ __align__(16) float sGT[kNW * 64];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo   = lane & 15;
    const int hq   = lane >> 4;
    const int hi4  = hq * 4;
    const int flp  = 8 * (lo & 3) + (lo >> 2);  // B-row permutation inside a 32-col pair -> 8 consecutive D cols
    const int t    = 16 * wave + lo;

    int id        = blockIdx.x;
    const int hv  = id % HV;
    id           /= HV;
    const int NT  = S / kC;
    const int n   = id % NT;
    const int bb  = id / NT;
    const int hk  = hv / (HV / H);

    const std::size_t row0 = static_cast<std::size_t>(bb) * S + static_cast<std::size_t>(n) * kC;
    const std::size_t sK   = static_cast<std::size_t>(H) * K;
    const std::size_t sG   = static_cast<std::size_t>(HV) * K;
    const std::size_t sV   = static_cast<std::size_t>(HV) * V;
    const std::size_t sA   = static_cast<std::size_t>(HV) * kC;
    const std::size_t blk  = (static_cast<std::size_t>(bb) * NT + n) * HV + hv;

    const uint16_t* qB  = q + (row0 * H + hk) * K;
    const uint16_t* kB  = k + (row0 * H + hk) * K;
    const uint16_t* vB  = v + (row0 * HV + hv) * V;
    const uint16_t* akB = akk_inv + (row0 * HV + hv) * kC;
    const uint16_t* hB  = hst + blk * V * K;

    const std::size_t gOff0 = (row0 * HV + hv) * K;
    const std::size_t wOff0 = (row0 * HV + hv) * V;

    uint16_t* wB  = w_out + (row0 * HV + hv) * K;
    uint16_t* kgB = kg_out + (row0 * HV + hv) * K;
    uint16_t* qgB = qg_out + (row0 * HV + hv) * K;
    uint16_t* vnB = vn_out + (row0 * HV + hv) * V;
    float* glB    = gl_out + blk * K;
    const float rq = q_rstd ? q_rstd[(row0 + t) * H + hk] : 1.0f;
    const float rk = k_rstd ? k_rstd[(row0 + t) * H + hk] : 1.0f;

    // ---- Prefetch helpers (overlap global loads with akk_inv setup & MMACs to hide wait_vm stalls) ----
    u16x8 qr[2], kr[2];
    G8Reg<BF16_GBW> gr[2], br[2];
    auto load_k64 = [&](int s) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const std::size_t offk = static_cast<std::size_t>(t) * sK + 64 * s + 32 * p + 8 * hq;
            const std::size_t offg = static_cast<std::size_t>(t) * sG + 64 * s + 32 * p + 8 * hq;
            qr[p]                  = *reinterpret_cast<const u16x8*>(qB + offk);
            kr[p]                  = *reinterpret_cast<const u16x8*>(kB + offk);
            gr[p]                  = load_g8<BF16_GBW>(g, gOff0 + offg);
            br[p]                  = load_g8<BF16_GBW>(bg, gOff0 + offg);
        }
    };
    u16x8 vr[2], ph[NH8];
    G8Reg<BF16_GBW> wr[2];
    auto load_v64 = [&](int u) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const std::size_t offv = static_cast<std::size_t>(t) * sV + 64 * u + 32 * p + 8 * hq;
            vr[p]                  = *reinterpret_cast<const u16x8*>(vB + offv);
            wr[p]                  = load_g8<BF16_GBW>(wg, wOff0 + offv);
        }
        const uint16_t* hc = hB + static_cast<std::size_t>(64 * u) * K;
#pragma unroll
        for (int r = 0; r < NH8; ++r) {
            const int e  = tid + r * kThreads;
            const int vrow = e / (K / 8);
            const int c8   = e % (K / 8);
            ph[r]          = *reinterpret_cast<const u16x8*>(hc + static_cast<std::size_t>(vrow) * K + c8 * 8);
        }
    };

    // ---- 1. Coalesced 16B load of akk_inv [64x64] into sT -> register A-fragments afr[0..wave] ----
    {
        const int rp = tid >> 3, pc = tid & 7;
        *reinterpret_cast<u16x8*>(sT + (2 * rp) * kBS + 8 * pc) =
            *reinterpret_cast<const u16x8*>(akB + static_cast<std::size_t>(2 * rp) * sA + 8 * pc);
        *reinterpret_cast<u16x8*>(sT + (2 * rp + 1) * kBS + 8 * pc) =
            *reinterpret_cast<const u16x8*>(akB + static_cast<std::size_t>(2 * rp + 1) * sA + 8 * pc);
    }
    load_k64(0);  // overlaps akk_inv -> sT -> afr
    lds_barrier();
    v4s afr[4];
#pragma unroll
    for (int bs = 0; bs < 4; ++bs) {
        if (bs <= wave)
            afr[bs] = *reinterpret_cast<const v4s*>(sT + t * kBS + 16 * bs + hi4);
        else
            afr[bs] = v4s{0, 0, 0, 0};
    }
    lds_barrier();  // sT is now free for sKB2T

    // ---- 2. K-side: gc scan, qg/kg/gclast stores, w = akk_inv @ kb2, keep w in wreg[K32] ----
    u16x8 wreg[K32];
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        float sc[2][8];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[p][e] = row_scan(get_g8<BF16_GBW>(gr[p], e) * kLog2e);
            if (lo == 15) {
                *reinterpret_cast<v4f*>(sGT + wave * 64 + 32 * p + 8 * hq) =
                    v4f{sc[p][0], sc[p][1], sc[p][2], sc[p][3]};
                *reinterpret_cast<v4f*>(sGT + wave * 64 + 32 * p + 8 * hq + 4) =
                    v4f{sc[p][4], sc[p][5], sc[p][6], sc[p][7]};
            }
        }
        lds_barrier();

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float carry[8], tot[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) carry[e] = tot[e] = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < kNW; ++w2) {
                const v4f t0 = *reinterpret_cast<const v4f*>(sGT + w2 * 64 + 32 * p + 8 * hq);
                const v4f t1 = *reinterpret_cast<const v4f*>(sGT + w2 * 64 + 32 * p + 8 * hq + 4);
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
                const float gce = sc[p][e] + carry[e];
                const float gne = tot[e];
                const float qf  = bf2f(qr[p][e]) * rq;
                const float kf  = bf2f(kr[p][e]) * rk;
                const float bv  = get_g8<BF16_GBW>(br[p], e);
                const float eg  = ex2(gce);
                qgv[e]          = f2bf(qf * eg);
                kgv[e]          = f2bf(kf * ex2(gne - gce));
                sT[(32 * p + 8 * hq + e) * kBS + t] = f2bf(kf * bv * eg);
            }
            const std::size_t offg                = static_cast<std::size_t>(t) * sG + 64 * s + 32 * p + 8 * hq;
            *reinterpret_cast<u16x8*>(qgB + offg) = qgv;
            *reinterpret_cast<u16x8*>(kgB + offg) = kgv;
            if (wave == kNW - 1 && lo == 15) {
                *reinterpret_cast<v4f*>(glB + 64 * s + 32 * p + 8 * hq)     = v4f{tot[0], tot[1], tot[2], tot[3]};
                *reinterpret_cast<v4f*>(glB + 64 * s + 32 * p + 8 * hq + 4) = v4f{tot[4], tot[5], tot[6], tot[7]};
            }
        }
        // qr/kr/gr/br are now dead; prefetch next K-slice (or first V-slice) to overlap w = akk_inv @ kb2 MMACs.
        if (s + 1 < KS)
            load_k64(s + 1);
        else
            load_v64(0);
        lds_barrier();

        // w_slice = akk_inv @ kb2, using flp B-row permutation -> 8 consecutive K cols per lane
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            v4f w0 = {0.f, 0.f, 0.f, 0.f}, w1 = {0.f, 0.f, 0.f, 0.f};
            const unsigned short* bp0 = sT + (32 * p + flp) * kBS + hi4;
            const unsigned short* bp1 = sT + (32 * p + flp + 4) * kBS + hi4;
#pragma unroll
            for (int bs = 0; bs < 4; ++bs) {
                if (bs <= wave) {
                    w0 = mmac(afr[bs], *reinterpret_cast<const v4s*>(bp0 + 16 * bs), w0);
                    w1 = mmac(afr[bs], *reinterpret_cast<const v4s*>(bp1 + 16 * bs), w1);
                }
            }
            u16x8 w8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                w8[e]     = f2bf(w0[e]);
                w8[4 + e] = f2bf(w1[e]);
            }
            wreg[2 * s + p]                      = w8;
            const std::size_t offg               = static_cast<std::size_t>(t) * sG + 64 * s + 32 * p + 8 * hq;
            *reinterpret_cast<u16x8*>(wB + offg) = w8;
        }
        lds_barrier();
    }

    // ---- 3. V-side: u = akk_inv @ (v * wg), v_new = bf16(bf16(u) - w @ h^T) ----
#pragma unroll
    for (int u = 0; u < VS; ++u) {
        // Stage prefetched v, wg -> sT and h -> sH (XOR-swizzled)
        {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sT[(32 * p + 8 * hq + e) * kBS + t] = f2bf(bf2f(vr[p][e]) * get_g8<BF16_GBW>(wr[p], e));
            }
#pragma unroll
            for (int r = 0; r < NH8; ++r) {
                const int e    = tid + r * kThreads;
                const int vrow = e / (K / 8);
                const int c8   = e % (K / 8);
                *reinterpret_cast<u16x8*>(sH + sw_h_off<K>(vrow, c8)) = ph[r];
            }
        }
        if (u + 1 < VS) load_v64(u + 1);  // overlaps u = akk_inv @ vw + w @ h^T MMACs
        lds_barrier();

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            // u_tile = akk_inv @ vw
            v4f u0 = {0.f, 0.f, 0.f, 0.f}, u1 = {0.f, 0.f, 0.f, 0.f};
            const unsigned short* bp0 = sT + (32 * p + flp) * kBS + hi4;
            const unsigned short* bp1 = sT + (32 * p + flp + 4) * kBS + hi4;
#pragma unroll
            for (int bs = 0; bs < 4; ++bs) {
                if (bs <= wave) {
                    u0 = mmac(afr[bs], *reinterpret_cast<const v4s*>(bp0 + 16 * bs), u0);
                    u1 = mmac(afr[bs], *reinterpret_cast<const v4s*>(bp1 + 16 * bs), u1);
                }
            }
            // wh = wreg @ h^T (same 32j + 8hq contraction order as state_h GEMM1)
            v4f wh0 = {0.f, 0.f, 0.f, 0.f}, wh1 = {0.f, 0.f, 0.f, 0.f};
            const int r0 = 32 * p + flp;
            const int r1 = r0 + 4;
#pragma unroll
            for (int j = 0; j < K32; ++j) {
                const int c8     = 4 * j + hq;
                const u16x8 bh0  = *reinterpret_cast<const u16x8*>(sH + sw_h_off<K>(r0, c8));
                const u16x8 bh1  = *reinterpret_cast<const u16x8*>(sH + sw_h_off<K>(r1, c8));
                const v4s aw_lo  = half_lo(wreg[j]);
                const v4s aw_hi  = half_hi(wreg[j]);
                wh0              = mmac(aw_lo, half_lo(bh0), wh0);
                wh0              = mmac(aw_hi, half_hi(bh0), wh0);
                wh1              = mmac(aw_lo, half_lo(bh1), wh1);
                wh1              = mmac(aw_hi, half_hi(bh1), wh1);
            }
            u16x8 vn8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                // Match forward state_h bf16 rounding of u before subtracting w @ h
                vn8[e]     = f2bf(bf2f(f2bf(u0[e])) - wh0[e]);
                vn8[4 + e] = f2bf(bf2f(f2bf(u1[e])) - wh1[e]);
            }
            const std::size_t offv = static_cast<std::size_t>(t) * sV + 64 * u + 32 * p + 8 * hq;
            *reinterpret_cast<u16x8*>(vnB + offv) = vn8;
        }
        if (u + 1 < VS) lds_barrier();
    }
}

template<int K, int V>
int launch(const FlashTrainGDN2BwdRecomputeArgs& a, hipStream_t st) {
    const dim3 grid(static_cast<unsigned>(static_cast<std::size_t>(a.S / kC) * a.B * a.HV));
    if (a.gbw_bf16) {
        hipLaunchKernelGGL((gdn2_bwd_recompute_wu_vnew_kernel<K, V, true>), grid, dim3(kThreads), 0, st, a.q, a.k,
                           a.v, a.g, a.b, a.wg, a.akk_inv, a.h, a.q_rstd, a.k_rstd, a.w, a.kg, a.qg, a.v_new, a.gclast,
                           a.S, a.H, a.HV);
    } else {
        hipLaunchKernelGGL((gdn2_bwd_recompute_wu_vnew_kernel<K, V, false>), grid, dim3(kThreads), 0, st, a.q, a.k,
                           a.v, a.g, a.b, a.wg, a.akk_inv, a.h, a.q_rstd, a.k_rstd, a.w, a.kg, a.qg, a.v_new, a.gclast,
                           a.S, a.H, a.HV);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

}  // namespace

extern "C" int flash_train_gdn2_bwd_recompute_wu_vnew_bf16(const FlashTrainGDN2BwdRecomputeArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->v || !a->g || !a->b || !a->wg || !a->akk_inv || !a->h || !a->w || !a->kg ||
        !a->qg || !a->v_new || !a->gclast)
        return 1;
    if (a->B <= 0 || a->S <= 0 || a->S % kC != 0 || a->H <= 0 || a->HV <= 0 || a->HV % a->H != 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (a->K == 128 && a->V == 128) return launch<128, 128>(*a, st);
    if (a->K == 64 && a->V == 128) return launch<64, 128>(*a, st);
    if (a->K == 128 && a->V == 64) return launch<128, 64>(*a, st);
    if (a->K == 64 && a->V == 64) return launch<64, 64>(*a, st);
    return 2;
}
