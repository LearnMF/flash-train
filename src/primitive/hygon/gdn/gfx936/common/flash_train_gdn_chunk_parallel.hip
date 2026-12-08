// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Chunk-parallel stages of the large-shape GDN forward route:
//   intra   (stages 1+2): gc = chunk-local cumsum(g)/ln2, A = (I + M)^-1 with
//           M = strict_tril(beta_i 2^(gc_i-gc_j) k_i.k_j), w = A (k*beta*2^gc),
//           u = A (v*beta).   One block per (chunk, b*hv); A stays in LDS.
//   chunk_o (stage 4):  o = scale (2^gc_t q_t h + sum_{s<=t} 2^(gc_t-gc_s) q_t.k_s vn_s)
// I/O layouts match FLA (chunk = 64, gc in log2 units, h [B,NT,HV,K,V]) so each
// stage can be checked against FLA's own intermediate.  Full chunks only
// (S % 64 == 0).  All global traffic is 8- or 16-byte vector accesses.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "flash_train_gdn_chunk_parallel.h"
#include "gdn_chunk_mmac.h"

namespace {

using gdn_mmac::bf2f;
using gdn_mmac::f2bf;
using gdn_mmac::u16x4;
using gdn_mmac::v4f;
using gdn_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;
constexpr int kThreads = 256;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
template<typename T>
__device__ __forceinline__ T* dga_b(T* base, uint32_t byte_off) {
    using C = typename std::conditional<std::is_const<T>::value, const char*, char*>::type;
    return reinterpret_cast<T*>(reinterpret_cast<C>(base) + byte_off);
}
__device__ __forceinline__ v4f mmac(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c); }

// ============================================================================ intra
// 4 waves (256 threads), LDS = 21,504 B -> 3 CTAs/CU (12 waves/CU) on gfx936!
// Cuts barrier fan-in 16 -> 4 waves, lifts off-diag solver wave activity 18.75% -> 75%,
// eliminates sD (4 KB) by reading diagonal Inv_ii directly from sXm, fuses k_rstd from
// diagonal M = k k^T, and uses wave-local sRA staging (wave_barrier only) for 16B coalesced stores.
constexpr int kIT = 256;
constexpr int kIW = kIT / 64;

// Transposed operand build: dst[n][s] = bf16(src[s][n] * scale_s) for a 64 x N tile
// read from global (rows `rstride` elements apart).  One unit handles a 4(s) x 4(n)
// block: four 8-byte global loads (issued early, held in registers), an in-register
// transpose, four 8-byte LDS stores.  With kIT=256: P=2 units/thread for N=128, P=1 for N=64.
template<int N>
struct TileRegs {
    static constexpr int P = (16 * (N / 4) + kIT - 1) / kIT;
    u16x4 x[P][4];
};

template<int N>
__device__ __forceinline__ void load_tile(TileRegs<N>& t, const uint16_t* src, uint32_t rstride_b, int tid) {
    constexpr int U = 16 * (N / 4);
#pragma unroll
    for (int p = 0; p < TileRegs<N>::P; ++p) {
        const int u = tid + p * kIT;
        if (TileRegs<N>::P * kIT == U || u < U) {
            const int sq = (u & 3) | (((u >> 5) & 3) << 2);
            const int nq = ((u >> 2) & 7) | ((u >> 7) << 3);
            const uint32_t base_b = static_cast<uint32_t>(sq * 4) * rstride_b + static_cast<uint32_t>(nq * 8);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                t.x[p][r] = *reinterpret_cast<const u16x4*>(dga_b(src, base_b + static_cast<uint32_t>(r) * rstride_b));
        }
    }
}

template<int N, int BS, bool TWO_SCALES>
__device__ __forceinline__ void store_tile(unsigned short* dst, const TileRegs<N>& t, const float* sc0,
                                           const float* sc1, int tid) {
    constexpr int U = 16 * (N / 4);
#pragma unroll
    for (int p = 0; p < TileRegs<N>::P; ++p) {
        const int u = tid + p * kIT;
        if (TileRegs<N>::P * kIT == U || u < U) {
            const int sq = (u & 3) | (((u >> 5) & 3) << 2);
            const int nq = ((u >> 2) & 7) | ((u >> 7) << 3);
            const int s0 = sq * 4, n0 = nq * 4;
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) sc[r] = sc0[s0 + r];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u16x4 o;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float f = bf2f(t.x[p][r][j]) * sc[r];
                    if (TWO_SCALES) f *= sc1[s0 + r];
                    o[r] = f2bf(f);
                }
                *reinterpret_cast<u16x4*>(dst + (n0 + j) * BS + s0) = o;
            }
        }
    }
}

template<int K>
__global__ __launch_bounds__(256) void gdn_qk_l2norm_rstd_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    float* __restrict__ q_rstd, float* __restrict__ k_rstd, std::size_t ntok) {
    constexpr int TPT = K / 8;  // 16 for K=128, 8 for K=64
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::size_t tok = tid / TPT;
    const int lg          = threadIdx.x & (TPT - 1);
    const uint16_t* src   = blockIdx.y == 0 ? q : k;
    float* dst            = blockIdx.y == 0 ? q_rstd : k_rstd;
    float ss              = 0.0f;
    if (tok < ntok) {
        const u16x8 v = *reinterpret_cast<const u16x8*>(src + tok * K + lg * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = bf2f(v[i]);
            ss += f * f;
        }
    }
#pragma unroll
    for (int off = 1; off < TPT; off <<= 1) ss += __shfl_xor(ss, off, 64);
    if (tok < ntok && lg == 0) dst[tok] = rsqrtf(ss + 1e-6f);
}

template<int K, int V, bool WRITE_A>
__global__ __launch_bounds__(kIT, 3) void gdn_intra_kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                           const float* __restrict__ g, const float* __restrict__ beta,
                                                           const uint16_t* __restrict__ beta_bf16,
                                                           const float* __restrict__ k_rstd,
                                                           float* __restrict__ k_rstd_out,
                                                           uint16_t* __restrict__ w, uint16_t* __restrict__ u,
                                                           float* __restrict__ gc_out, uint16_t* __restrict__ A_out, int S,
                                                           int H, int HV) {
    constexpr int KMAX = K > V ? K : V;
    constexpr int KS   = K + 4;        // sK row stride (bf16)
    constexpr int OS   = KMAX + 8;     // output staging stride (bf16, 16B rows)
    constexpr int AS   = kC + 8;       // A_out staging stride (bf16, 16B rows)
    constexpr int XS   = kC + 4;       // fp32 64x64 stride
    constexpr int BS   = kC + 4;       // bf16 [n][s] operand stride
    constexpr int RA   = kC * XS * 4;  // one 17,408 B region, reused by every phase
    static_assert(kC * KS * 2 <= RA && KMAX * BS * 2 <= RA && kC * OS * 2 <= RA && kC * AS * 2 <= RA,
                  "region RA too small");
    // Total LDS = 17,408 + 3,072 + 1,024 = 21,504 B -> 3 CTAs/CU (64,512 <= 65,536 B) on gfx936!
    __shared__ __align__(16) unsigned char sRA[RA];
    __shared__ __align__(16) float sX[3 * 256];  // off-diag solver scratch only (sD eliminated!)
    __shared__ float sGc[kC], sB[kC], sEKr[kC], sKr[kC];
    unsigned short* sK  = reinterpret_cast<unsigned short*>(sRA);
    float* sXm          = reinterpret_cast<float*>(sRA);
    unsigned short* sT  = reinterpret_cast<unsigned short*>(sRA);
    unsigned short* sKO = reinterpret_cast<unsigned short*>(sRA);

    const int tid  = threadIdx.x, lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int lin = blockIdx.y * gridDim.x + blockIdx.x;
    const int hv = lin % HV, n = (lin / HV) % gridDim.x, b = lin / HV / gridDim.x;
    const int hk           = hv / (HV / H);
    const int t0           = n * kC;
    const std::size_t row0 = static_cast<std::size_t>(b) * S + t0;

    const uint16_t* const kB = k + (row0 * H + hk) * K;
    const uint16_t* const vB = v + (row0 * HV + hv) * V;
    const uint32_t k_rstride_b = static_cast<uint32_t>(H * K * 2);
    const uint32_t v_rstride_b = static_cast<uint32_t>(HV * V * 2);

    // Issue k and v global loads immediately; vreg stays in flight across M + solve + A_out + w GEMM!
    TileRegs<K> kreg;
    TileRegs<V> vreg;
    load_tile<K>(kreg, kB, k_rstride_b, tid);
    load_tile<V>(vreg, vB, v_rstride_b, tid);

    // ---- stage sK directly from kreg + wave-split g/beta/k_rstd scalars ----
    {
        constexpr int UK = 16 * (K / 4);
#pragma unroll
        for (int p = 0; p < TileRegs<K>::P; ++p) {
            const int u = tid + p * kIT;
            if (TileRegs<K>::P * kIT == UK || u < UK) {
                const int sq = (u & 3) | (((u >> 5) & 3) << 2);
                const int nq = ((u >> 2) & 7) | ((u >> 7) << 3);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<u16x4*>(sK + (sq * 4 + r) * KS + nq * 4) = kreg.x[p][r];
            }
        }
        if (wave == 0) {
            float x = g[(row0 + lane) * HV + hv] * kLog2e;
#pragma unroll
            for (int o = 1; o < 64; o <<= 1) {
                const float y = __shfl_up(x, o, 64);
                if (lane >= o) x += y;
            }
            sGc[lane] = x;
            if (k_rstd_out == nullptr) {
                const float kr = k_rstd ? k_rstd[(row0 + lane) * H + hk] : 1.0f;
                sKr[lane]      = kr;
                sEKr[lane]     = exp2f(x) * kr;
            }
            gc_out[(row0 + lane) * HV + hv] = x;
        } else if (wave == 1) {
            sB[lane] = beta_bf16 ? bf2f(beta_bf16[(row0 + lane) * HV + hv]) : beta[(row0 + lane) * HV + hv];
        }
    }
    lds_barrier();  // sK, sGc, sB ready; vreg keeps overlapping!

    // ---- M = strict_tril(beta_i 2^(gc_i-gc_j) k_i.k_j): 10 lower-tri tiles balanced across 4 waves ----
    // Each wave computes its diagonal tile (wave, wave) first -> extracts k_rstd for FREE!
    {
        auto calc_tile = [&](int tm, int tn) -> v4f {
            v4f acc = {0.f, 0.f, 0.f, 0.f};
            const unsigned short* ap = sK + (tm * 16 + lo) * KS + hi4;
            const unsigned short* bp = sK + (tn * 16 + lo) * KS + hi4;
#pragma unroll
            for (int k0 = 0; k0 < K; k0 += 16)
                acc = mmac(*reinterpret_cast<const v4s*>(ap + k0), *reinterpret_cast<const v4s*>(bp + k0), acc);
            return acc;
        };
        const v4f accD = calc_tile(wave, wave);
        if (k_rstd_out != nullptr && hq == (lo & 3)) {
            const int r    = wave * 16 + lo;
            const float ss = (lo < 4) ? accD[0] : (lo < 8) ? accD[1] : (lo < 12) ? accD[2] : accD[3];
            const float kr = rsqrtf(ss + 1e-6f);
            sKr[r]         = kr;
            sEKr[r]        = exp2f(sGc[r]) * kr;
            if (hv % (HV / H) == 0) k_rstd_out[(row0 + r) * H + hk] = kr;
        }
        // Off-diag tile map: w0:(3,0),(3,1) | w1:(2,0),(3,2) | w2:(1,0) | w3:(2,1)
        const int tm0      = (wave == 0) ? 3 : (wave == 1) ? 2 : (wave == 2) ? 1 : 2;
        const int tn0      = (wave == 3) ? 1 : 0;
        const v4f acc0     = calc_tile(tm0, tn0);
        const bool has_t1  = (wave < 2);
        const int tn1      = (wave == 0) ? 1 : 2;
        const v4f acc1     = has_t1 ? calc_tile(3, tn1) : v4f{0.f, 0.f, 0.f, 0.f};

        lds_barrier();  // sK dead -> sXm; sKr/sEKr visible across all 4 waves!
        auto write_M_tile = [&](int tm, int tn, v4f acc, bool check_gt) {
            const int r    = tm * 16 + lo;
            const float br = sB[r] * sKr[r], gr = sGc[r];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = tn * 16 + hq + 4 * q;
                if (!check_gt || r > c) sXm[r * XS + c] = br * sKr[c] * exp2f(gr - sGc[c]) * acc[q];
            }
        };
        write_M_tile(wave, wave, accD, true);
        write_M_tile(tm0, tn0, acc0, false);
        if (has_t1) write_M_tile(3, tn1, acc1, false);
    }
    lds_barrier();

    // ---- diagonal 16x16 blocks: wave 0 writes Inv_ii^T to sXm diagonal (no sD copy!) ----
    if (wave == 0) {
        const int blk = lane >> 4, j = lane & 15, base = blk * 16;
        float col[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float acc = 0.0f;
#pragma unroll
            for (int m = 0; m < i; ++m) acc += sXm[(base + i) * XS + base + m] * col[m];
            col[i] = (i > j) ? -acc : (i == j ? 1.0f : 0.0f);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) sXm[(base + j) * XS + base + i] = col[i];
    }
    lds_barrier();

    // ---- off-diagonal block rows (tf32 mmac): 3 of 4 waves active (75%!) ----
    // Reads Inv_ii directly from sXm diagonal block (bi, bi) -> eliminates 4 KB sD!
    if (wave < 3) {
        const int bj = wave;
        for (int bi = bj + 1; bi < 4; ++bi) {
            v4f acc = {0.f, 0.f, 0.f, 0.f};
            for (int bm = bj; bm < bi; ++bm) {
                const float* ap = sXm + (bi * 16 + lo) * XS + bm * 16 + hq * 2;
                const float* bp = sXm + (bj * 16 + lo) * XS + bm * 16 + hq * 2;
#pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8)
                    acc = __builtin_amdgcn_mmac_f32_16x16x8tf32(*reinterpret_cast<const gdn_mmac::v2f*>(ap + k0),
                                                                *reinterpret_cast<const gdn_mmac::v2f*>(bp + k0), acc);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) sX[bj * 256 + (hq + 4 * q) * 16 + lo] = acc[q];
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            v4f acc2        = {0.f, 0.f, 0.f, 0.f};
            const float* ap = sX + bj * 256 + lo * 16 + hq * 2;
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const int kk = bi * 16 + hq * 2 + k0;
                const gdn_mmac::v2f bv = {sXm[kk * XS + bi * 16 + lo], sXm[(kk + 1) * XS + bi * 16 + lo]};
                acc2 = __builtin_amdgcn_mmac_f32_16x16x8tf32(*reinterpret_cast<const gdn_mmac::v2f*>(ap + k0), bv, acc2);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) sXm[(bj * 16 + lo) * XS + bi * 16 + hq + 4 * q] = -acc2[q];
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
        }
    }
    lds_barrier();

    // ---- Inv rows of this wave (atm = wave) -> bf16 A fragments, kept in registers ----
    const int atm = wave;
    v4s afr[4];
#pragma unroll
    for (int bs = 0; bs < 4; ++bs) {
        afr[bs] = v4s{0, 0, 0, 0};
        if (bs <= atm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) afr[bs][e] = f2bf(sXm[(bs * 16 + hi4 + e) * XS + atm * 16 + lo]);
        }
    }
    lds_barrier();  // sXm is dead -> sRA is free!

    if constexpr (WRITE_A) {
        // Wave-local sRA staging (wave_barrier only) -> 100% 16B coalesced global_store_dwordx4!
        unsigned short* sA = reinterpret_cast<unsigned short*>(sRA);
        unsigned short* rp = sA + (atm * 16 + lo) * AS + hi4;
#pragma unroll
        for (int bs = 0; bs < 4; ++bs) *reinterpret_cast<v4s*>(rp + bs * 16) = afr[bs];
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        uint16_t* const AB = A_out + (row0 * HV + hv) * kC;
        const uint32_t a_rstride_b = static_cast<uint32_t>(HV * kC * 2);
#pragma unroll
        for (int e = lane; e < 16 * (kC / 8); e += 64) {
            const int rr = atm * 16 + (e >> 3), c = (e & 7) * 8;
            *reinterpret_cast<u16x8*>(dga_b(AB, static_cast<uint32_t>(rr) * a_rstride_b + static_cast<uint32_t>(c * 2))) =
                *reinterpret_cast<const u16x8*>(sA + rr * AS + c);
        }
        lds_barrier();  // all waves done reading sA before store_tile(k) writes sT
    }

    // ---- out[t][n] = sum_s Inv[t][s] T[n][s]: wave-local sKO staging -> 100% 16B coalesced stores ----
    const int fl = 4 * (lo & 3) + (lo >> 2);
    auto gemm_store_coalesced = [&](auto nn, uint16_t* dst, bool post_barrier) {
        constexpr int NN   = decltype(nn)::value;
        constexpr int T16  = NN / 16;  // 8 for 128, 4 for 64
        constexpr int OPER = NN / 8;   // 16 for 128, 8 for 64
        v4f acc[T16];
#pragma unroll
        for (int tn = 0; tn < T16; ++tn) acc[tn] = v4f{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int bs = 0; bs < 4; ++bs) {
            if (bs <= atm) {
                v4s bq[4];
#pragma unroll
                for (int grp = 0; grp < T16; grp += 4) {
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        bq[t] = *reinterpret_cast<const v4s*>(sT + ((grp + t) * 16 + fl) * BS + hi4 + bs * 16);
#pragma unroll
                    for (int t = 0; t < 4; ++t) acc[grp + t] = mmac(afr[bs], bq[t], acc[grp + t]);
                }
            }
        }
        lds_barrier();  // sT dead -> sKO in sRA!
#pragma unroll
        for (int tn = 0; tn < T16; ++tn)
            *reinterpret_cast<u16x4*>(sKO + (atm * 16 + lo) * OS + tn * 16 + hi4) =
                u16x4{f2bf(acc[tn][0]), f2bf(acc[tn][1]), f2bf(acc[tn][2]), f2bf(acc[tn][3])};
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();  // WAVE-ONLY barrier!
        const uint32_t o_rstride_b = static_cast<uint32_t>(HV * NN * 2);
#pragma unroll
        for (int e = lane; e < 16 * OPER; e += 64) {
            const int rr = atm * 16 + e / OPER, c = (e % OPER) * 8;
            *reinterpret_cast<u16x8*>(dga_b(dst, static_cast<uint32_t>(rr) * o_rstride_b + static_cast<uint32_t>(c * 2))) =
                *reinterpret_cast<const u16x8*>(sKO + rr * OS + c);
        }
        if (post_barrier) lds_barrier();
    };

    store_tile<K, BS, true>(sT, kreg, sB, sEKr, tid);
    lds_barrier();
    gemm_store_coalesced(std::integral_constant<int, K>{}, w + (row0 * HV + hv) * K, true);
    store_tile<V, BS, false>(sT, vreg, sB, sB, tid);
    lds_barrier();
    gemm_store_coalesced(std::integral_constant<int, V>{}, u + (row0 * HV + hv) * V, false);
}

// ============================================================================ chunk_o
// o = scale (2^gc_t q_t h + sum_{s<=t} 2^(gc_t-gc_s) q_t.k_s vn_s) for one 64-row chunk.
//
// Wave w owns rows t = 16w..16w+15.  P = q k^T is gated in registers and feeds the
// P.vn mmac directly as the A operand: the D layout hands a lane the columns
// s = 16ts + hq + 4i, so the P.vn contraction runs over that permuted s order and
// vn^T is stored in LDS with the same permutation (no P round trip through LDS).
//
// A block covers BV = VB*NP columns of V (the whole of V for the llm shapes), so q, k
// and P are read / computed once per chunk-head.  The V range is walked in NP passes of
// VB columns and only one pass of h and vn^T is resident in LDS (the 17 KB block also
// holds the k tile, which the four waves share through LDS instead of re-reading 8-byte
// fragments from global), so three blocks fit a CU.  All global loads (k, every pass of h
// and vn, q, gc) are issued before the first wait.
//
// The B-operand row of lane `lo` is the actual v column 4*(lo&3)+(lo>>2) of its tile, so
// each lane ends up holding four consecutive v of one row.  OG consecutive passes are
// staged in LDS (aliasing the h buffer) and written as 16-byte stores, OG*VB columns per
// row at a time.
//
// Block order matters a lot: hv is the fastest grid index, so the blocks resident at the
// same time read neighbouring memory (q / k / h of one chunk across heads).  With the
// natural (v, chunk, bhv) order they sit a power-of-two stride apart and the kernel was
// 1.3x slower.
constexpr int kCoVB = 32;  // columns of V per pass
constexpr int kCoNP = 4;   // passes per block (BV = kCoVB * kCoNP = 128)
constexpr int kCoOG = 2;   // passes whose output is staged together

template<int K, int VB, int NP, int OG>
__global__ __launch_bounds__(kThreads) void gdn_chunk_o_kernel(const uint16_t* __restrict__ q,
                                                               const uint16_t* __restrict__ k,
                                                               const uint16_t* __restrict__ vn,
                                                               const uint16_t* __restrict__ h,
                                                               const float* __restrict__ gc,
                                                               const float* __restrict__ q_rstd,
                                                               const float* __restrict__ k_rstd,
                                                               float* __restrict__ q_rstd_out,
                                                               int compute_q_rstd, uint16_t* __restrict__ o,
                                                               int S, int H, int HV, int V, float scale) {
    constexpr int KT16 = K / 16, VT16 = VB / 16, BV = VB * NP;
    constexpr int VS = kC + 4, HS = K + 4, OS = OG * VB + 4;
    constexpr int HPER = K / 8, NH = (VB * HPER + kThreads - 1) / kThreads;
    constexpr int VPER = VB / 8, NV = (kC * VPER + kThreads - 1) / kThreads;
    constexpr int OPER = OG * VB / 8;
    constexpr int HSZ  = (VB * HS > kC * OS) ? VB * HS : kC * OS;
    static_assert(NP % OG == 0, "output groups tile the passes");
    constexpr int KS  = K + 4;  // sK[s][kk]
    constexpr int BUF = (HSZ + VB * VS > kC * KS) ? HSZ + VB * VS : kC * KS;
    __shared__ __align__(16) unsigned short sBuf[BUF];
    __shared__ float sGc[kC], sQr[kC], sKr[kC];
    unsigned short* const sH  = sBuf;  // h pass, later the output staging
    unsigned short* const sVT = sBuf + HSZ;
    unsigned short* const sO  = sH;
    unsigned short* const sK  = sBuf;  // k tile, only alive during P = q k^T

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int NT = S / kC, nvb = V / BV;
    int id        = blockIdx.x;
    const int hv  = id % HV;
    id           /= HV;
    const int v0  = (id % nvb) * BV;
    id           /= nvb;
    const int n = id % NT, b = id / NT;
    const int hk            = hv / (HV / H);
    const std::size_t row0  = static_cast<std::size_t>(b) * S + n * kC;
    const std::size_t qkRow = static_cast<std::size_t>(H) * K;
    const int tm = wave, tr = tm * 16 + lo;
    const int fl       = 4 * (lo & 3) + (lo >> 2);
    const uint16_t* qB = q + row0 * qkRow + static_cast<std::size_t>(hk) * K + hi4;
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
    constexpr int KPER = K / 8, NK = kC * KPER / kThreads;
    static_assert(kC * KPER % kThreads == 0, "k tile / thread mapping");
    u16x8 xk[NK];
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        const int e = tid + i * kThreads;
        xk[i]       = *reinterpret_cast<const u16x8*>(k + (row0 + e / KPER) * qkRow + static_cast<std::size_t>(hk) * K +
                                                      (e % KPER) * 8);
    }
    v4s qa[KT16];
#pragma unroll
    for (int tk = 0; tk < KT16; ++tk)
        qa[tk] = *reinterpret_cast<const v4s*>(qB + static_cast<std::size_t>(tr) * qkRow + 16 * tk);
    const float gcv = (wave == 0) ? gc[(row0 + lane) * HV + hv] : 0.f;
    const float krv = (wave == 1 && k_rstd) ? k_rstd[(row0 + lane) * H + hk] : 1.f;
    const float qrv = (wave == 2 && !compute_q_rstd && q_rstd) ? q_rstd[(row0 + lane) * H + hk] : 1.f;

    // ---- P = q k^T over the s-tiles <= this wave's row tile (runs under the loads) ----
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        const int e = tid + i * kThreads, s = e / KPER, c = (e % KPER) * 8;
        *reinterpret_cast<u16x4*>(sK + s * KS + c)     = u16x4{xk[i][0], xk[i][1], xk[i][2], xk[i][3]};
        *reinterpret_cast<u16x4*>(sK + s * KS + c + 4) = u16x4{xk[i][4], xk[i][5], xk[i][6], xk[i][7]};
    }
    lds_barrier();  // xh/xv global loads keep overlapping with P = q k^T!
    v4f pacc[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        pacc[ts] = v4f{0.f, 0.f, 0.f, 0.f};
        if (ts <= tm) {
            const unsigned short* kp = sK + (ts * 16 + lo) * KS + hi4;
#pragma unroll
            for (int tk = 0; tk < KT16; ++tk)
                pacc[ts] = mmac(qa[tk], *reinterpret_cast<const v4s*>(kp + 16 * tk), pacc[ts]);
        }
    }
    lds_barrier();  // sK is overwritten by the first h / vn pass; xh/xv still overlap!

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
                const int ps = (s & ~15) | ((s & 3) << 2) | ((s >> 2) & 3);
#pragma unroll
                for (int r = 0; r < 8; ++r) sVT[(c + r) * VS + ps] = xv[j][i][r];
            }
        }
    };
    if (wave == 0) sGc[lane] = gcv;
    if (wave == 1) sKr[lane] = krv;
    if (wave == 2 && !compute_q_rstd) sQr[lane] = qrv;
    store_pass(0);
    lds_barrier();

    // ---- gate + causal mask in registers: P becomes the A operand of P.vn ----
    // Ch9 fusion: compute q_rstd directly in registers from qa[KT16] (zero extra global reads!)
    float qrt;
    if (compute_q_rstd) {
        float ss = 0.0f;
#pragma unroll
        for (int tk = 0; tk < KT16; ++tk) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float f = bf2f(static_cast<unsigned short>(qa[tk][e]));
                ss += f * f;
            }
        }
        ss += gdn_mmac::shfl_xor_swz<16>(ss);
        ss += __shfl_xor(ss, 32, 64);
        qrt = rsqrtf(ss + 1e-6f);
        if (q_rstd_out != nullptr && hq == 0 && (hv % (HV / H) == 0) && v0 == 0) {
            q_rstd_out[(row0 + tr) * H + hk] = qrt;
        }
    } else {
        qrt = sQr[tr];
    }
    const float gt  = sGc[tr];
    const float et  = exp2f(gt) * scale * qrt;
    v4s af[4];
#pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
        af[ts] = v4s{0, 0, 0, 0};
        if (ts <= tm) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c   = ts * 16 + hq + 4 * i;
                const float x = (c <= tr) ? pacc[ts][i] * exp2f(gt - sGc[c]) * scale * qrt * sKr[c] : 0.0f;
                af[ts][i]     = static_cast<short>(f2bf(x));
            }
        }
    }

    uint16_t* oB = o + (row0 * HV + hv) * V + v0;
    v4f og[OG][VT16];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        if (j > 0) {
            store_pass(j);
            lds_barrier();
        }
#pragma unroll
        for (int tv = 0; tv < VT16; ++tv) {
            const unsigned short* hp = sH + (tv * 16 + fl) * HS + hi4;
            v4f acc                  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int tk = 0; tk < KT16; ++tk) acc = mmac(qa[tk], *reinterpret_cast<const v4s*>(hp + 16 * tk), acc);
            og[j % OG][tv] = acc * et;
        }
#pragma unroll
        for (int tv = 0; tv < VT16; ++tv) {
            const unsigned short* bp = sVT + (tv * 16 + fl) * VS + hi4;
#pragma unroll
            for (int ts = 0; ts < 4; ++ts)
                if (ts <= tm)
                    og[j % OG][tv] = mmac(af[ts], *reinterpret_cast<const v4s*>(bp + ts * 16), og[j % OG][tv]);
        }
        lds_barrier();  // nobody reads this pass's sH / sVT any more
        if (j % OG == OG - 1) {
#pragma unroll
            for (int g = 0; g < OG; ++g)
#pragma unroll
                for (int tv = 0; tv < VT16; ++tv)
                    *reinterpret_cast<u16x4*>(sO + tr * OS + g * VB + tv * 16 + hi4) =
                        u16x4{f2bf(og[g][tv][0]), f2bf(og[g][tv][1]), f2bf(og[g][tv][2]), f2bf(og[g][tv][3])};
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
            if (j + 1 < NP) lds_barrier();  // sH is about to be refilled
        }
    }
}

}  // namespace

extern "C" int flash_train_gdn_qk_l2norm_rstd_bf16(const uint16_t* q, const uint16_t* k, float* q_rstd, float* k_rstd,
                                                   int B, int S, int H, int K, void* stream) {
    if (!q || !k || !q_rstd || !k_rstd) return 1;
    if (B <= 0 || S <= 0 || H <= 0 || (K != 64 && K != 128)) return 2;
    const std::size_t ntok = static_cast<std::size_t>(B) * S * H;
    const int tpt          = K / 8;
    const unsigned blocks  = static_cast<unsigned>((ntok * tpt + 255) / 256);
    hipStream_t st         = static_cast<hipStream_t>(stream);
    if (K == 128) {
        hipLaunchKernelGGL((gdn_qk_l2norm_rstd_kernel<128>), dim3(blocks, 2), dim3(256), 0, st, q, k, q_rstd, k_rstd,
                           ntok);
    } else {
        hipLaunchKernelGGL((gdn_qk_l2norm_rstd_kernel<64>), dim3(blocks, 2), dim3(256), 0, st, q, k, q_rstd, k_rstd,
                           ntok);
    }
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

extern "C" int flash_train_gdn_intra_bf16(const FlashTrainGDNIntraArgs* a, void* stream) {
    if (!a || !a->k || !a->v || !a->g || (!a->beta && !a->beta_bf16) || !a->w || !a->u || !a->gc) return 1;
    if (a->S % kC || a->HV % a->H) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    dim3 grid(a->S / kC, a->B * a->HV);
#define L(KK, VV)                                                                                                      \
    if (a->K == KK && a->V == VV) {                                                                                    \
        if (a->A) {                                                                                                    \
            hipLaunchKernelGGL((gdn_intra_kernel<KK, VV, true>), grid, dim3(kIT), 0, st, a->k, a->v, a->g, a->beta,    \
                               a->beta_bf16, a->k_rstd, a->k_rstd_out, a->w, a->u, a->gc, a->A, a->S, a->H, a->HV);    \
        } else {                                                                                                       \
            hipLaunchKernelGGL((gdn_intra_kernel<KK, VV, false>), grid, dim3(kIT), 0, st, a->k, a->v, a->g, a->beta,   \
                               a->beta_bf16, a->k_rstd, a->k_rstd_out, a->w, a->u, a->gc, nullptr, a->S, a->H, a->HV); \
        }                                                                                                              \
        return hipGetLastError() == hipSuccess ? 0 : 5;                                                                \
    }
    L(128, 128)
    L(64, 128)
    L(128, 64)
    L(64, 64)
#undef L
    return 2;
}

extern "C" int flash_train_gdn_chunk_o_bf16(const FlashTrainGDNChunkOArgs* a, void* stream) {
    if (!a || !a->q || !a->k || !a->v_new || !a->h || !a->gc || !a->o) return 1;
    if (a->S % kC || a->V % (kCoVB * 2) || a->HV % a->H) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    // Whole-V blocks when V allows it (q / k / P done once per chunk-head), else half-V.
    const bool wide = a->V % (kCoVB * kCoNP) == 0;
    const int bv    = wide ? kCoVB * kCoNP : kCoVB * 2;
    const dim3 grid(static_cast<unsigned>((a->V / bv) * (a->S / kC) * a->B * a->HV));
#define CO_LAUNCH(KK, NPP)                                                                                             \
    hipLaunchKernelGGL((gdn_chunk_o_kernel<KK, kCoVB, NPP, kCoOG>), grid, dim3(kThreads), 0, st, a->q, a->k, a->v_new, \
                       a->h, a->gc, a->q_rstd, a->k_rstd, a->q_rstd_out, a->compute_q_rstd, a->o, a->S, a->H, a->HV,   \
                       a->V, a->scale)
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
