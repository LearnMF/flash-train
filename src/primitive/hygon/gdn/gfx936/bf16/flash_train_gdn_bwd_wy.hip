// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// GDN backward, stage B4 (phase P3): wy_bwd + epilogue.
//
// Per (chunk n, b, hv) -- 1-D grid, hv fastest, 4 waves.  With A the chunk's (I+L)^-1 (rows t,
// columns a, lower triangular, bf16 from the intra kernel), e_t = 2^gc_t, dw/dv2 the gradients of
// w = A (beta e k) and u = A (beta v) (dw from dqkwg carries the sign), the block computes
//   Dk = A^T dw, Dv = A^T dv2                        (A^T[a][t] = A[t][a])
//   dk2_a = beta_a e_a Dk_a ;  dv_a = beta_a Dv_a
//   dA[i][j] = beta_j e_j (dw_i . k_j) + beta_j (dv2_i . v_j)           (strict lower i > j, bf16)
//   Y = dA A^T (bf16),  Z = A^T Y,  dA'[i][j] = -Z[i][j] 2^(gc_i - gc_j)  (strict lower, bf16)
//   G = k k^T (Gram)
//   dk_j = dk(dqkwg)_j + dk2_j + beta_j sum_x dA'[j][x] k_x + sum_i beta_i dA'[i][j] k_i
//   dbeta_a = e_a (Dk_a . k_a) + Dv_a . v_a + sum_x dA'[a][x] G[a][x]
//   dg2_a = beta_a e_a (Dk_a . k_a) + beta_a sum_x dA'[a][x] G[a][x] - sum_i dA'[i][a] beta_i G[i][a]
//   dg = reverse in-chunk cumsum( planes(dqkwg) + dg2 )
// There is no ln2 anywhere: gc = g / ln2 and d 2^gc / dg = 2^gc, exactly as in FLA's kernels.
// The second sum in dk_j and dbeta use dA' k = dA' @ k and its Gram form, which removes the dkb
// product of FLA's kernel.
//
// Data flow: K and V are consumed in 64-column slices.  dw/du and k/v are read once in the
// "wave row" layout (lane = row 16*wave + lo, 16B chunks hq + 4c) and used as A operands of
// dA = dw k^T straight from registers; k (K slices) is also kept for the final dk product.
// A^T lives in LDS for the whole block; A^T's A-fragments live in registers.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "../common/flash_train_gdn_bwd.h"
#include "../common/gdn_chunk_mmac.h"

namespace {
using namespace gdn_mmac;

constexpr int ST   = 68;  // LDS tile row stride (elements); 64 rows
constexpr int TILE = 64 * ST;

struct Sl {
    uint4 a[2];  // k or v, wave-row layout
    uint4 b[2];  // dw or dv2
};

__device__ __forceinline__ v4s pk4(unsigned a, unsigned b) {
    const unsigned long long x = (static_cast<unsigned long long>(b) << 32) | a;
    v4s r;
    __builtin_memcpy(&r, &x, 8);
    return r;
}
__device__ __forceinline__ v4s frag(uint4 q, int h2) { return h2 == 0 ? pk4(q.x, q.y) : pk4(q.z, q.w); }
__device__ __forceinline__ unsigned elem(uint4 q, int e) {  // bf16 bits of element e
    const unsigned w = (e >> 1) == 0 ? q.x : (e >> 1) == 1 ? q.y : (e >> 1) == 2 ? q.z : q.w;
    return (w >> (16 * (e & 1))) & 0xffffu;
}
__device__ __forceinline__ unsigned pack2(unsigned lo, unsigned hi) { return lo | (hi << 16); }
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
template<typename T>
__device__ __forceinline__ T* dga_b(T* base, uint32_t byte_off) {
    using C = typename std::conditional<std::is_const<T>::value, const char*, char*>::type;
    return reinterpret_cast<T*>(reinterpret_cast<C>(base) + byte_off);
}
__device__ __forceinline__ v4f mma(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }
// 16B -> two 8B LDS stores (row stride 68 is only 8B aligned)
__device__ __forceinline__ void put8(uint16_t* dst, uint4 q) {
    *reinterpret_cast<uint2*>(dst)     = make_uint2(q.x, q.y);
    *reinterpret_cast<uint2*>(dst + 4) = make_uint2(q.z, q.w);
}
// transposed store: base[(col0 + e) * ST + row] = element e (plain ds_write_b16: zero ds_bpermute_b32!)
__device__ __forceinline__ void put_T(uint16_t* base, int col0, int row, uint4 q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) base[(col0 + e) * ST + row] = static_cast<uint16_t>(elem(q, e));
}
// Permuted row-major A store ONCE in prologue (4 shuffles -> kills 64 ds_read_u16 + 48 pack VALU in Y = X A^T!).
__device__ __forceinline__ void put_A_perm(uint16_t* sAp, int r, int hq, const uint4 aq[2]) {
    const int is_hi = hq & 1;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const unsigned p0 = pack2(elem(aq[c], 0), elem(aq[c], 4));
        const unsigned p1 = pack2(elem(aq[c], 1), elem(aq[c], 5));
        const unsigned p2 = pack2(elem(aq[c], 2), elem(aq[c], 6));
        const unsigned p3 = pack2(elem(aq[c], 3), elem(aq[c], 7));
        const unsigned s0 = is_hi ? p0 : p2;
        const unsigned s1 = is_hi ? p1 : p3;
        const unsigned k0 = is_hi ? p2 : p0;
        const unsigned k1 = is_hi ? p3 : p1;
        const unsigned r0 = __shfl_xor(s0, 16, 64);
        const unsigned r1 = __shfl_xor(s1, 16, 64);
        const int col     = 32 * c + 16 * (hq >> 1) + 8 * is_hi;
        *reinterpret_cast<uint2*>(sAp + r * ST + col)     = is_hi ? make_uint2(r0, k0) : make_uint2(k0, r0);
        *reinterpret_cast<uint2*>(sAp + r * ST + col + 4) = is_hi ? make_uint2(r1, k1) : make_uint2(k1, r1);
    }
}
// B-operand row for output tile q (pair m = q>>1, half rr = q&1) so that lane (lo, hq) element i
// of D holds column 32m + 8hq + 4rr + i: eight consecutive columns per lane over a tile pair.
__device__ __forceinline__ int bcol(int q, int lo) { return 32 * (q >> 1) + 8 * (lo & 3) + 4 * (q & 1) + (lo >> 2); }
// one reduction over the 4 lanes of a lane%16 group that share a row
__device__ __forceinline__ float rsum4(float x) {
    x += __shfl_xor(x, 16);
    x += __shfl_xor(x, 32);
    return x;
}

template<int K, int V>
__global__ void __launch_bounds__(256)
    gdn_bwd_wy_kernel(const uint16_t* __restrict__ gk, const uint16_t* __restrict__ gv, const uint16_t* __restrict__ gA,
                      const uint16_t* __restrict__ gdw, const uint16_t* __restrict__ gdu, const uint16_t* gdkin,
                      const float* __restrict__ gbeta, const uint16_t* __restrict__ gbeta_bf16,
                      const float* __restrict__ ggc, const float* __restrict__ gk_rstd,
                      const float* __restrict__ gplanes, uint16_t* gdk, uint16_t* __restrict__ gdv,
                      float* __restrict__ gdg, float* __restrict__ gdbeta, uint16_t* __restrict__ gdbeta_bf16,
                      int B, int S, int H, int HV, int nplanes, int fuse_k_l2norm_bwd) {
    constexpr int NKS = K / 64, NVS = V / 64, NS = NKS + NVS;
    __shared__ __align__(16) uint16_t sAp[TILE];  // A_perm for Y = X A^T (16 ds_read_b64 vs 64 ds_read_u16)
    __shared__ __align__(16) uint16_t sR1[TILE];  // A^T in prologue -> k/v slice -> dA'
    __shared__ __align__(16) uint16_t sR2[TILE];  // dw/dv2^T slice -> Y^T -> k^T
    __shared__ __align__(16) float sGc[64];
    __shared__ __align__(16) float sBeta[64];
    __shared__ __align__(16) float sBE[64];
    __shared__ __align__(16) float sEKr[64];
    __shared__ __align__(16) float sKr[64];
    __shared__ float sCol[256];
    __shared__ float sDg[64];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo = lane & 15, hq = lane >> 4;
    const int r  = 16 * wave + lo;
    const int NT = S / 64, G = HV / H;
    const int hv = blockIdx.x % HV, cb = blockIdx.x / HV;
    const int n = cb % NT, b = cb / NT, hk = hv / G;
    const size_t tokbase = static_cast<size_t>(b) * S + static_cast<size_t>(n) * 64;

    // CTA-uniform SGPR chunk bases + 32-bit byte offsets (frees ~13 VGPRs & emits saddr global ops)
    const uint16_t* const kB   = gk + (tokbase * H + hk) * K;
    const uint16_t* const vB   = gv + (tokbase * HV + hv) * V;
    const uint16_t* const AB   = gA + (tokbase * HV + hv) * 64;
    const uint16_t* const dwB  = gdw + (tokbase * HV + hv) * K;
    const uint16_t* const duB  = gdu + (tokbase * HV + hv) * V;
    const uint16_t* const dkB  = gdkin + (tokbase * HV + hv) * K;
    uint16_t* const dkoB       = gdk + (tokbase * HV + hv) * K;
    uint16_t* const dvoB       = gdv + (tokbase * HV + hv) * V;
    const uint32_t offHK_b     = static_cast<uint32_t>((r * H * K + 8 * hq) * 2);
    const uint32_t offHVK_b    = static_cast<uint32_t>((r * HV * K + 8 * hq) * 2);
    const uint32_t offHVV_b    = static_cast<uint32_t>((r * HV * V + 8 * hq) * 2);
    const uint32_t offHV64_b   = static_cast<uint32_t>((r * HV * 64 + 8 * hq) * 2);

    auto load_slice = [&](int s, Sl& x) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint32_t c_off = static_cast<uint32_t>(c * 64);
            if (s < NKS) {
                const uint32_t so = static_cast<uint32_t>(s * 128) + c_off;
                x.a[c]            = *reinterpret_cast<const uint4*>(dga_b(kB, offHK_b + so));
                x.b[c]            = *reinterpret_cast<const uint4*>(dga_b(dwB, offHVK_b + so));
            } else {
                const uint32_t so = static_cast<uint32_t>((s - NKS) * 128) + c_off;
                x.a[c]            = *reinterpret_cast<const uint4*>(dga_b(vB, offHVV_b + so));
                x.b[c]            = *reinterpret_cast<const uint4*>(dga_b(duB, offHVV_b + so));
            }
        }
    };

    // ---- prologue loads: A, wave-split per-token scalars, first slice ----
    uint4 aq[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) aq[c] = *reinterpret_cast<const uint4*>(dga_b(AB, offHV64_b + static_cast<uint32_t>(c * 64)));
    Sl cur, nxt;
    load_slice(0, cur);
    const size_t tt_l = tokbase + lane;
    float sc_val = 0.0f;
    if (wave == 0) {
        sc_val = ggc[tt_l * HV + hv];
    } else if (wave == 1) {
        sc_val = gbeta_bf16 ? bf2f(gbeta_bf16[tt_l * HV + hv]) : gbeta[tt_l * HV + hv];
    } else if (wave == 2) {
        sc_val = gk_rstd ? gk_rstd[tt_l * H + hk] : 1.0f;
    } else {
        if (nplanes == 1)
            sc_val = gplanes[tt_l * HV + hv];
        else
            for (int p = 0; p < nplanes; ++p) sc_val += gplanes[static_cast<size_t>(p) * B * S * HV + tt_l * HV + hv];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) put_T(sR1, 8 * (hq + 4 * c), r, aq[c]);
    put_A_perm(sAp, r, hq, aq);
    if (wave == 0) sGc[lane] = sc_val;
    else if (wave == 1) sBeta[lane] = sc_val;
    else if (wave == 2) sKr[lane] = sc_val;
    else sDg[lane] = sc_val;
    lds_barrier();  // sR1 (A^T), sAp (A_perm), and raw scalars ready; cur slice loads still overlap!

    v4s afr[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) afr[ks] = *reinterpret_cast<const v4s*>(sR1 + r * ST + 16 * ks + 4 * hq);
    if (wave == 0) {
        const float e2 = exp2f(sGc[lane]);
        sBE[lane]      = sBeta[lane] * e2;
        sEKr[lane]     = e2 * sKr[lane];
    }
    const float betar = sBeta[r];
    const float krr   = sKr[r];
    lds_barrier();  // sR1 done with A^T -> free for slice loop; sBE/sEKr ready; cur slice loads still overlap!
    const float bbe   = sBE[r];

    v4f dA[4], Gm[4];  // merged dAk + dAv into one dA[4] (-16 VGPRs -> headroom for ping-pong LDS prefetch!)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dA[i] = v4f{0, 0, 0, 0};
        Gm[i] = v4f{0, 0, 0, 0};
    }
    float dkacc[NKS][2][8];  // dk(dqkwg) is added later; this holds beta e Dk
    uint4 kreg[NKS][2];      // raw k, kept for the dk chain product
    uint4 dki[NKS][2];       // dk(dqkwg) rows: issued on last slice while s=NS-1 runs!
    float sK = 0.0f, sV = 0.0f;

#pragma unroll
    for (int s = 0; s < NS; ++s) {
        // Issue next slice loads (or dki on last slice) BEFORE put8/put_T stalls on cur!
        if (s + 1 < NS) {
            load_slice(s + 1, nxt);
        } else {
#pragma unroll
            for (int ks_i = 0; ks_i < NKS; ++ks_i)
#pragma unroll
                for (int m = 0; m < 2; ++m)
                    dki[ks_i][m] =
                        *reinterpret_cast<const uint4*>(dga_b(dkB, offHVK_b + static_cast<uint32_t>(ks_i * 128 + m * 64)));
        }
        // stage the current slice
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            put8(sR1 + r * ST + 8 * (hq + 4 * c), cur.a[c]);
            put_T(sR2, 8 * (hq + 4 * c), r, cur.b[c]);
        }
        lds_barrier();  // overlap nxt/dki global loads with slice s mmacs (no vmcnt(0)!)
        // dA += (dw|dv2) (k|v)^T, Gram += k k^T (cross-iteration ping-pong ds_read_b64 prefetch!)
        const v4s af0 = frag(cur.a[0], 0), af1 = frag(cur.a[0], 1), af2 = frag(cur.a[1], 0), af3 = frag(cur.a[1], 1);
        const v4s bf0 = frag(cur.b[0], 0), bf1 = frag(cur.b[0], 1), bf2 = frag(cur.b[1], 0), bf3 = frag(cur.b[1], 1);
        auto ld_r1 = [&](int it, v4s out[4]) {
            const uint16_t* rp = sR1 + (16 * it + lo) * ST + 8 * hq;
            out[0] = *reinterpret_cast<const v4s*>(rp);
            out[1] = *reinterpret_cast<const v4s*>(rp + 4);
            out[2] = *reinterpret_cast<const v4s*>(rp + 32);
            out[3] = *reinterpret_cast<const v4s*>(rp + 36);
        };
        v4s r1_cur[4], r1_nxt[4];
        ld_r1(0, r1_cur);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it + 1 < 4) ld_r1(it + 1, r1_nxt);
            if (s < NKS) {
                dA[it] = mma(bf0, r1_cur[0], dA[it]);
                Gm[it] = mma(af0, r1_cur[0], Gm[it]);
                dA[it] = mma(bf1, r1_cur[1], dA[it]);
                Gm[it] = mma(af1, r1_cur[1], Gm[it]);
                dA[it] = mma(bf2, r1_cur[2], dA[it]);
                Gm[it] = mma(af2, r1_cur[2], Gm[it]);
                dA[it] = mma(bf3, r1_cur[3], dA[it]);
                Gm[it] = mma(af3, r1_cur[3], Gm[it]);
            } else {
                dA[it] = mma(bf0, r1_cur[0], dA[it]);
                dA[it] = mma(bf1, r1_cur[1], dA[it]);
                dA[it] = mma(bf2, r1_cur[2], dA[it]);
                dA[it] = mma(bf3, r1_cur[3], dA[it]);
            }
            if (it + 1 < 4) {
#pragma unroll
                for (int i = 0; i < 4; ++i) r1_cur[i] = r1_nxt[i];
            }
        }
        // After final K slice, scale dA by exp2(gc_j)*kr_j so V slices accumulate straight into dA!
        if (s == NKS - 1) {
#pragma unroll
            for (int it = 0; it < 4; ++it)
#pragma unroll
                for (int e = 0; e < 4; ++e) dA[it][e] *= sEKr[16 * it + hq + 4 * e];
        }
        // D = A^T (dw|dv2) slice, cross-iteration ping-pong ds_read_b64 prefetch!
        v4f D[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) D[q] = v4f{0, 0, 0, 0};
        auto ld_r2 = [&](int ks, v4s out[4]) {
#pragma unroll
            for (int q = 0; q < 4; ++q) out[q] = *reinterpret_cast<const v4s*>(sR2 + bcol(q, lo) * ST + 16 * ks + 4 * hq);
        };
        v4s b_cur[4], b_nxt[4];
        ld_r2(0, b_cur);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks + 1 < 4) ld_r2(ks + 1, b_nxt);
#pragma unroll
            for (int q = 0; q < 4; ++q) D[q] = mma(afr[ks], b_cur[q], D[q]);
            if (ks + 1 < 4) {
#pragma unroll
                for (int q = 0; q < 4; ++q) b_cur[q] = b_nxt[q];
            }
        }
        if (s < NKS) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                kreg[s][m] = cur.a[m];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float val  = D[2 * m + (e >> 2)][e & 3];
                    sK              += val * bf2f(static_cast<uint16_t>(elem(cur.a[m], e)));
                    dkacc[s][m][e]   = val * bbe;
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                unsigned o[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    unsigned h2v[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int e      = 2 * e2 + j;
                        const float val  = D[2 * m + (e >> 2)][e & 3];
                        sV              += val * bf2f(static_cast<uint16_t>(elem(cur.a[m], e)));
                        h2v[j]           = f2bf(val * betar);
                    }
                    o[e2] = pack2(h2v[0], h2v[1]);
                }
                *reinterpret_cast<uint4*>(dga_b(dvoB, offHVV_b + static_cast<uint32_t>((s - NKS) * 128 + m * 64))) =
                    make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
        if (s + 1 < NS) {
            lds_barrier();
            cur = nxt;
        }
    }
    sK = rsum4(sK) * krr;
    sV = rsum4(sV);

    // ---- X = strict_lower(dA * beta) as bf16, straight from merged dA accumulator ----
    // lane (lo, hq), tile it, element e <-> row i = r, column j = 16 it + hq + 4 e.
    v4s Xfr[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        unsigned x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int j     = 16 * it + hq + 4 * e;
            const float val = dA[it][e] * sBeta[j];
            x[e]            = (r > j) ? f2bf(val) : 0u;
        }
        Xfr[it] = pk4(pack2(x[0], x[1]), pack2(x[2], x[3]));
    }
    // Y = X A^T : 16 conflict-free ds_read_b64 from sAp (cross-iteration ping-pong prefetch!).
    // Note: sR2 is untouched during Xfr & Y, so last-slice lds_barrier() is deferred until right before sR2 write!
    v4f Y[4];
    auto ld_ap = [&](int cn, v4s out[4]) {
        const uint16_t* ap = sAp + (16 * cn + lo) * ST + 4 * hq;
#pragma unroll
        for (int it = 0; it < 4; ++it) out[it] = *reinterpret_cast<const v4s*>(ap + 16 * it);
    };
    {
        v4s y_cur[4], y_nxt[4];
        ld_ap(0, y_cur);
#pragma unroll
        for (int cn = 0; cn < 4; ++cn) {
            if (cn + 1 < 4) ld_ap(cn + 1, y_nxt);
            Y[cn] = v4f{0, 0, 0, 0};
#pragma unroll
            for (int it = 0; it < 4; ++it) Y[cn] = mma(Xfr[it], y_cur[it], Y[cn]);
            if (cn + 1 < 4) {
#pragma unroll
                for (int it = 0; it < 4; ++it) y_cur[it] = y_nxt[it];
            }
        }
    }
    lds_barrier();  // all waves finished last-slice sR2 reads before writing Y^T -> sR2; dki loads keep overlapping!
#pragma unroll
    for (int cn = 0; cn < 4; ++cn)
#pragma unroll
        for (int e = 0; e < 4; ++e) sR2[(16 * cn + hq + 4 * e) * ST + r] = static_cast<uint16_t>(f2bf(Y[cn][e]));
    lds_barrier();  // dki loads keep overlapping!
    // Z = A^T Y (cross-iteration ping-pong prefetch!)
    v4f Z[4];
    auto ld_z = [&](int it, v4s out[4]) {
        const uint16_t* zp = sR2 + (16 * it + lo) * ST + 4 * hq;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) out[ks] = *reinterpret_cast<const v4s*>(zp + 16 * ks);
    };
    {
        v4s z_cur[4], z_nxt[4];
        ld_z(0, z_cur);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it + 1 < 4) ld_z(it + 1, z_nxt);
            Z[it] = v4f{0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) Z[it] = mma(afr[ks], z_cur[ks], Z[it]);
            if (it + 1 < 4) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) z_cur[ks] = z_nxt[ks];
            }
        }
    }
    // dA' = -Z 2^(gc_i - gc_j), strict lower, bf16
    const float gcr = sGc[r];
    float rb        = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c          = 16 * it + hq + 4 * e;
            const unsigned bits  = (r > c) ? f2bf(-Z[it][e] * exp2f(gcr - sGc[c])) : 0u;
            sR1[r * ST + c]      = static_cast<uint16_t>(bits);
            const float dap      = bf2f(static_cast<uint16_t>(bits));
            const float gg       = Gm[it][e] * krr * sKr[c];
            rb                  += dap * gg;
            float cw             = dap * betar * gg;  // column partial: sum over rows (lo) and waves
            cw                  += __shfl_xor(cw, 1);
            cw                  += __shfl_xor(cw, 2);
            cw                  += __shfl_xor(cw, 4);
            cw                  += __shfl_xor(cw, 8);
            if (lo == 0) sCol[wave * 64 + c] = cw;
        }
    }
    rb = rsum4(rb);
    lds_barrier();  // dki loads keep overlapping!
    // Mtot[j][x] = beta_j dA'[j][x] + beta_x dA'[x][j] as A fragments, contraction x = 16 ks + 4 hq + s
    v4s Mfr[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int x0       = 16 * ks + 4 * hq;
        const uint2 t1     = *reinterpret_cast<const uint2*>(sR1 + r * ST + x0);
        const float4 bx    = *reinterpret_cast<const float4*>(sBeta + x0);
        const float bxv[4] = {bx.x, bx.y, bx.z, bx.w};
        unsigned m4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned w1 = (s >> 1) == 0 ? t1.x : t1.y;
            const float d1    = bf2f(static_cast<uint16_t>((w1 >> (16 * (s & 1))) & 0xffffu));
            const float d2    = bf2f(sR1[(x0 + s) * ST + r]);
            m4[s]             = f2bf((betar * d1 + bxv[s] * d2) * sKr[x0 + s]);
        }
        Mfr[ks] = pk4(pack2(m4[0], m4[1]), pack2(m4[2], m4[3]));
    }
    // per-row scalars (valid in the hq == 0 lanes, used there)
    if (hq == 0) {
        const float csum = sCol[r] + sCol[64 + r] + sCol[128 + r] + sCol[192 + r];
        const float e2   = exp2f(gcr);
        sDg[r]           = sDg[r] + betar * e2 * sK + betar * rb - csum;
        const float dbv  = e2 * sK + sV + rb;
        if (gdbeta_bf16)
            gdbeta_bf16[(tokbase + r) * HV + hv] = f2bf(dbv);
        else
            gdbeta[(tokbase + r) * HV + hv] = dbv;
    }
    // ---- dk = dk(dqkwg) + beta e Dk + Mtot k_norm (+ optional fused l2norm_bwd) ----
    float dot_k = 0.0f;
#pragma unroll
    for (int s = 0; s < NKS; ++s) {
#pragma unroll
        for (int m = 0; m < 2; ++m) put_T(sR2, 8 * (hq + 4 * m), r, kreg[s][m]);
        lds_barrier();  // dki loads keep overlapping until epilogue consumes dki!
        v4f ch[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) ch[q] = v4f{0, 0, 0, 0};
        auto ld_ch = [&](int ks, v4s out[4]) {
#pragma unroll
            for (int q = 0; q < 4; ++q) out[q] = *reinterpret_cast<const v4s*>(sR2 + bcol(q, lo) * ST + 16 * ks + 4 * hq);
        };
        v4s c_cur[4], c_nxt[4];
        ld_ch(0, c_cur);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks + 1 < 4) ld_ch(ks + 1, c_nxt);
#pragma unroll
            for (int q = 0; q < 4; ++q) ch[q] = mma(Mfr[ks], c_cur[q], ch[q]);
            if (ks + 1 < 4) {
#pragma unroll
                for (int q = 0; q < 4; ++q) c_cur[q] = c_nxt[q];
            }
        }
        if (fuse_k_l2norm_bwd) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float tot =
                        bf2f(static_cast<uint16_t>(elem(dki[s][m], e))) + dkacc[s][m][e] + ch[2 * m + (e >> 2)][e & 3];
                    dkacc[s][m][e] = tot;
                    dot_k         += tot * bf2f(static_cast<uint16_t>(elem(kreg[s][m], e)));
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                unsigned o[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    unsigned h2v[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int e = 2 * e2 + j;
                        const float tot = bf2f(static_cast<uint16_t>(elem(dki[s][m], e))) + dkacc[s][m][e] +
                                          ch[2 * m + (e >> 2)][e & 3];
                        h2v[j] = f2bf(tot);
                    }
                    o[e2] = pack2(h2v[0], h2v[1]);
                }
                *reinterpret_cast<uint4*>(dga_b(dkoB, offHVK_b + static_cast<uint32_t>(s * 128 + m * 64))) =
                    make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
        if (s + 1 < NKS) lds_barrier();
    }
    if (fuse_k_l2norm_bwd) {
        dot_k             = rsum4(dot_k);
        const float kr3d  = krr * krr * krr * dot_k;
#pragma unroll
        for (int s = 0; s < NKS; ++s) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                unsigned o[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    unsigned h2v[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int e     = 2 * e2 + j;
                        const float kv  = bf2f(static_cast<uint16_t>(elem(kreg[s][m], e)));
                        h2v[j]          = f2bf(krr * dkacc[s][m][e] - kr3d * kv);
                    }
                    o[e2] = pack2(h2v[0], h2v[1]);
                }
                *reinterpret_cast<uint4*>(dga_b(dkoB, offHVK_b + static_cast<uint32_t>(s * 128 + m * 64))) =
                    make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    }
    lds_barrier();
    // reverse in-chunk cumsum of dg (one wave, lane = token)
    if (wave == 0) {
        float v = sDg[lane];
#pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const float t = __shfl_down(v, off);
            if (lane + off < 64) v += t;
        }
        gdg[(tokbase + lane) * HV + hv] = v;
    }
}

// Group sum of per-v-head dq / dk to the H key heads: out[b,s,hk] = sum_g in[b,s,hk*G+g].  Fixed
// summation order (g ascending, fp32), no atomics.  grid.y selects dq or dk.
// When rstd0 / rstd1 are non-null, fuses L2-norm backward projection against x0 (q) / x1 (k).
template<int K>
__global__ void __launch_bounds__(256)
    gdn_bwd_groupsum_kernel(const uint16_t* __restrict__ in0, const uint16_t* __restrict__ in1,
                            const uint16_t* __restrict__ x0, const uint16_t* __restrict__ x1,
                            const float* __restrict__ rstd0, const float* __restrict__ rstd1,
                            uint16_t* __restrict__ out0, uint16_t* __restrict__ out1, size_t nchunks, int H, int HV) {
    constexpr int cpr = K / 8;  // 16B chunks per row (16 or 8)
    const size_t idx  = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const bool active = idx < nchunks;
    const uint16_t* in  = blockIdx.y == 0 ? in0 : in1;
    const uint16_t* x   = blockIdx.y == 0 ? x0 : x1;
    const float* rstd   = blockIdx.y == 0 ? rstd0 : rstd1;
    uint16_t* out       = blockIdx.y == 0 ? out0 : out1;
    const int c         = static_cast<int>(idx % cpr);
    const size_t rest   = idx / cpr;
    const int hk        = static_cast<int>(rest % H);
    const size_t t      = rest / H;
    const int G         = HV / H;
    float acc[8]        = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
        for (int g = 0; g < G; ++g) {
            const uint4 q = *reinterpret_cast<const uint4*>(in + (t * HV + hk * G + g) * K + 8 * c);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += bf2f(static_cast<uint16_t>(elem(q, e)));
        }
    }
    if (rstd != nullptr) {
        float xv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dot   = 0.0f;
        float r     = 1.0f;
        if (active) {
            const uint4 xq = *reinterpret_cast<const uint4*>(x + (t * H + hk) * K + 8 * c);
            r              = rstd[t * H + hk];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                xv[e] = bf2f(static_cast<uint16_t>(elem(xq, e)));
                dot  += acc[e] * xv[e];
            }
        }
#pragma unroll
        for (int off = 1; off < cpr; off <<= 1) dot += __shfl_xor(dot, off, 64);
        const float r3d = r * r * r * dot;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = r * acc[e] - r3d * xv[e];
    }
    if (active) {
        unsigned o[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) o[e2] = pack2(f2bf(acc[2 * e2]), f2bf(acc[2 * e2 + 1]));
        *reinterpret_cast<uint4*>(out + (t * H + hk) * K + 8 * c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

template<int K>
__global__ void __launch_bounds__(256)
    gdn_bwd_l2norm_inplace_kernel(const uint16_t* __restrict__ x, const float* __restrict__ rstd,
                                  uint16_t* __restrict__ dx, size_t ntok) {
    constexpr int cpr = K / 8;
    const size_t idx  = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t tok  = idx / cpr;
    const int c       = threadIdx.x & (cpr - 1);
    const bool active = tok < ntok;
    float xv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dot   = 0.0f;
    float r     = 1.0f;
    if (active) {
        const uint4 xq = *reinterpret_cast<const uint4*>(x + tok * K + 8 * c);
        const uint4 dq = *reinterpret_cast<const uint4*>(dx + tok * K + 8 * c);
        r              = rstd[tok];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xv[e] = bf2f(static_cast<uint16_t>(elem(xq, e)));
            dv[e] = bf2f(static_cast<uint16_t>(elem(dq, e)));
            dot  += dv[e] * xv[e];
        }
    }
#pragma unroll
    for (int off = 1; off < cpr; off <<= 1) dot += __shfl_xor(dot, off, 64);
    if (active) {
        const float r3d = r * r * r * dot;
        unsigned o[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
            o[e2] = pack2(f2bf(r * dv[2 * e2] - r3d * xv[2 * e2]), f2bf(r * dv[2 * e2 + 1] - r3d * xv[2 * e2 + 1]));
        }
        *reinterpret_cast<uint4*>(dx + tok * K + 8 * c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

bool shape_ok(int B, int S, int H, int HV, int K, int V) {
    return B > 0 && S > 0 && S % 64 == 0 && H > 0 && HV > 0 && HV % H == 0 && (K == 64 || K == 128) &&
           (V == 64 || V == 128);
}
}  // namespace

extern "C" int flash_train_gdn_bwd_wy_bf16(const FlashTrainGDNBwdWyArgs* a, void* stream) {
    if (a == nullptr || a->k == nullptr || a->v == nullptr || a->A == nullptr || a->dw == nullptr ||
        a->dv2 == nullptr || a->dk_in == nullptr || (!a->beta && !a->beta_bf16) || a->gc == nullptr ||
        a->dg_planes == nullptr || a->dk == nullptr || a->dv == nullptr || a->dg == nullptr ||
        (!a->dbeta && !a->dbeta_bf16))
        return 1;
    if (!shape_ok(a->B, a->S, a->H, a->HV, a->K, a->V)) return 2;
    const long long blocks = static_cast<long long>(a->B) * (a->S / 64) * a->HV;
    if (blocks > 0x7fffffffLL) return 2;
    const int planes = flash_train_gdn_bwd_dqkwg_dg_planes(a->K);
    hipStream_t st   = static_cast<hipStream_t>(stream);
#define FT_WY(K_, V_)                                                                                                  \
    hipLaunchKernelGGL((gdn_bwd_wy_kernel<K_, V_>), dim3(static_cast<unsigned>(blocks)), dim3(256), 0, st, a->k, a->v, \
                       a->A, a->dw, a->dv2, a->dk_in, a->beta, a->beta_bf16, a->gc, a->k_rstd, a->dg_planes, a->dk,    \
                       a->dv, a->dg, a->dbeta, a->dbeta_bf16, a->B, a->S, a->H, a->HV, planes, a->fuse_k_l2norm_bwd)
    if (a->K == 128 && a->V == 128)
        FT_WY(128, 128);
    else if (a->K == 128)
        FT_WY(128, 64);
    else if (a->V == 128)
        FT_WY(64, 128);
    else
        FT_WY(64, 64);
#undef FT_WY
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

extern "C" int flash_train_gdn_bwd_groupsum_bf16(const FlashTrainGDNBwdGroupSumArgs* a, void* stream) {
    if (a == nullptr || a->dq_in == nullptr || a->dk_in == nullptr || a->dq == nullptr || a->dk == nullptr) return 1;
    if (a->B <= 0 || a->S <= 0 || a->H <= 0 || a->HV % a->H != 0 || (a->K != 64 && a->K != 128)) return 2;
    const size_t nchunks = static_cast<size_t>(a->B) * a->S * a->H * (a->K / 8);
    const unsigned grid  = static_cast<unsigned>((nchunks + 255) / 256);
    hipStream_t st       = static_cast<hipStream_t>(stream);
    if (a->K == 128) {
        hipLaunchKernelGGL((gdn_bwd_groupsum_kernel<128>), dim3(grid, 2), dim3(256), 0, st, a->dq_in, a->dk_in, a->q,
                           a->k, a->q_rstd, a->k_rstd, a->dq, a->dk, nchunks, a->H, a->HV);
    } else {
        hipLaunchKernelGGL((gdn_bwd_groupsum_kernel<64>), dim3(grid, 2), dim3(256), 0, st, a->dq_in, a->dk_in, a->q,
                           a->k, a->q_rstd, a->k_rstd, a->dq, a->dk, nchunks, a->H, a->HV);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

extern "C" int flash_train_gdn_bwd_l2norm_inplace_bf16(const uint16_t* x, const float* rstd, uint16_t* dx,
                                                       int B, int S, int H, int K, void* stream) {
    if (!x || !rstd || !dx) return 1;
    if (B <= 0 || S <= 0 || H <= 0 || (K != 64 && K != 128)) return 2;
    const size_t ntok   = static_cast<size_t>(B) * S * H;
    const unsigned grid = static_cast<unsigned>((ntok * (K / 8) + 255) / 256);
    hipStream_t st      = static_cast<hipStream_t>(stream);
    if (K == 128) {
        hipLaunchKernelGGL((gdn_bwd_l2norm_inplace_kernel<128>), dim3(grid), dim3(256), 0, st, x, rstd, dx, ntok);
    } else {
        hipLaunchKernelGGL((gdn_bwd_l2norm_inplace_kernel<64>), dim3(grid), dim3(256), 0, st, x, rstd, dx, ntok);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}
