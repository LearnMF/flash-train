// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

#include "flash_train/flash_train.h"

namespace ftrain_indexer_fwd_topk_csa2 {

using bf = __hip_bfloat16;

#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;
using AF   = DUFragment<matrix_a, 16, 16, 16, bf, row_major>;
using BC   = DUFragment<matrix_b, 16, 16, 16, bf, col_major>;
using CF   = DUFragment<accumulator, 16, 16, 16, float>;
using Desc = int __attribute__((ext_vector_type(4)));
using f2   = float __attribute__((ext_vector_type(2)));
using U4   = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void wait_vm0_bar() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ void wait_lgkm0() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }

__device__ __forceinline__ void ld_lds(Desc desc, int off, bf* dst) {
    asm volatile(
        "s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(off),
        "s"((unsigned)(size_t)dst), "s"(desc)
        : "m0", "memory");
}

__device__ __forceinline__ f2 pk_mul(f2 a, f2 b) {
    f2 c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ f2 pk_add(f2 a, f2 b) {
    f2 c;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ f2 pk_fma(f2 a, f2 b, f2 c) {
    f2 d;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}

__device__ __forceinline__ uint32_t itk_twiddle(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t flip = (0u - (bits >> 31)) | 0x80000000u;
    const uint32_t key  = bits ^ flip;
    return (bits & 0x7fffffffu) > 0x7f800000u ? 0xffffffffu : key;
}

__device__ __forceinline__ float itk_untwiddle(uint32_t key) {
    if (key == 0xffffffffu) return NAN;
    return __uint_as_float(key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

__device__ __forceinline__ int wave_mbcnt(uint64_t mask) {
    const uint32_t lo = static_cast<uint32_t>(mask);
    const uint32_t hi = static_cast<uint32_t>(mask >> 32);
    return static_cast<int>(__builtin_amdgcn_mbcnt_hi(hi, __builtin_amdgcn_mbcnt_lo(lo, 0u)));
}
#endif

// Fused BF16 Indexer Forward (H=64, D=128) + Wave-Private Radix Top-K (K=512, S<=1024)
// + Optional Causal Sliding-Window Indices (out_indices [B, T, K+W]).
// - 4 query waves/CTA (256 threads), 16 KB LDS, 1 CTA barrier per 64-key tile.
// - Software-pipelined K DMA overlapped with ReLU-weighted head reduction.
// - 3-shuffle wave butterfly replaces LDS head-sum transpose (eliminates 2 barriers/tile).
// - Rows with valid <= K stream directly without sorting; rows with K < valid <= 1024
//   run a barrier-free wave-private 4-pass 8-bit radix select in registers + 4 KB LDS slice.
template<int MAX_TILES = 16, bool POS_SCALE = true>
__global__ __launch_bounds__(256, 1) void csa2_fast_indexer_fwd_topk_kernel(
    const bf* __restrict__ q, const bf* __restrict__ kv, const bf* __restrict__ weights,
    int* __restrict__ out_ids, float* __restrict__ out_vals, int* __restrict__ out_indices,
    int T, int S, int ratio, float scale, int K, int W) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int H      = 64;
    constexpr int D      = 128;
    constexpr int STAGES = 4;
    constexpr int QGROUP = 4;

    const int lane  = threadIdx.x & 63;
    const int w     = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r     = lane & 15;
    const int g     = lane >> 4;
    const int group = (int)gridDim.x - 1 - (int)blockIdx.x;  // heaviest radix-sort rows first!
    const int qbase = blockIdx.y * T;
    const int kbase = blockIdx.y * S;

    const int qt = group * QGROUP + w;
    const int t  = qbase + qt;
    const int h  = r;

    const int valid = qt < T ? int(max(0LL, min(((long long)qt + 1) / ratio, (long long)S))) : 0;
    const int causal_limit =
        int(max(0LL, min(((long long)min((group + 1) * QGROUP, T)) / ratio, (long long)S)));
    const int loop_limit = causal_limit;

    kv += (size_t)kbase * D;
    __shared__ __align__(16) bf sm[STAGES * 2048];

    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};

    // Load Q [64, 128] for this wave's query row into registers (64 VGPRs).
    BC qf[4][8];
#    pragma unroll
    for (int hpbase = 0; hpbase < 4; hpbase += 2) {
        U4 v[2][4];
#    pragma unroll
        for (int u = 0; u < 2; u++) {
            const bool ok = qt < T;
            const U4* ptr =
                ok ? reinterpret_cast<const U4*>(q + ((size_t)t * H + h + (hpbase + u) * 16) * D + g * 8) : nullptr;
#    pragma unroll
            for (int j = 0; j < 4; j++) v[u][j] = ok ? ptr[j * 4] : U4{0, 0, 0, 0};
        }
        asm volatile(""
                     : "+v"(v[0][0]), "+v"(v[0][1]), "+v"(v[0][2]), "+v"(v[0][3]), "+v"(v[1][0]), "+v"(v[1][1]),
                       "+v"(v[1][2]), "+v"(v[1][3])::"memory");
#    pragma unroll
        for (int u = 0; u < 2; u++) {
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                *(unsigned long long*)&qf[hpbase + u][j * 2].x[0]     = ((unsigned long long*)&v[u][j])[0];
                *(unsigned long long*)&qf[hpbase + u][j * 2 + 1].x[0] = ((unsigned long long*)&v[u][j])[1];
            }
        }
    }

    float w_row[4];
#    pragma unroll
    for (int hp = 0; hp < 4; hp++) {
        const float wv = (qt < T) ? (float)weights[(size_t)t * H + h + hp * 16] : 0.f;
        w_row[hp]      = POS_SCALE ? (wv * scale) : wv;
    }
    float weighted_heads[4][4];
#    pragma unroll
    for (int hp = 0; hp < 4; hp++) {
#    pragma unroll
        for (int z = 0; z < 4; z++) weighted_heads[hp][z] = __shfl(w_row[hp], g + 4 * z, 64);
    }

    // Swizzled LDS read offsets for K fragments (constant across all tiles).
    const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), k_row = w * 16 + unsw / 32, k_col = unsw % 32;
    int frag_a[4];
#    pragma unroll
    for (int k = 0; k < 4; k++) {
        int a     = (k * 16 + r) * 32 + g * 8;
        a        ^= (a >> 6 & 7) << 3;
        frag_a[k] = a;
    }
    asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");

    auto fetchk = [&](int base_k, int j) {
        const int key = base_k + k_row;
        const int off = (key < loop_limit) ? key * (D * 2) + (j * 32 + k_col) * 2 : -1;
        ld_lds(kd, off, sm + j * 2048 + w * 512);
    };

    // Wave-private score cache in registers (16 VGPRs, compile-time indexed -> zero scratch).
    uint32_t my_tw[MAX_TILES];
#    pragma unroll
    for (int ti = 0; ti < MAX_TILES; ti++) my_tw[ti] = 0u;

    const bool direct_emit = (valid <= K);
    const int stride_idx   = K + W;
    int* row_ids           = out_ids + (size_t)t * K;
    float* row_vals        = out_vals ? (out_vals + (size_t)t * K) : nullptr;
    int* row_indices       = out_indices ? (out_indices + (size_t)t * stride_idx) : nullptr;
    const f2 scale2        = {scale, scale};

    // Prologue: prefetch first 64-key tile.
    if (loop_limit > 0) {
#    pragma unroll
        for (int j = 0; j < STAGES; j++) fetchk(0, j);
    }

    for (int base = 0; base < loop_limit; base += 64) {
        CF sc[4][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < 4; hp++) du_fill_fragment(sc[hp][k], 0.f);
        }

        wait_vm0_bar();
#    pragma unroll
        for (int j = 0; j < STAGES; j++) {
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                const U4 kv4 = *(const U4*)(sm + j * 2048 + frag_a[k]);
                AF b0, b1;
                *(unsigned long long*)&b0.x[0] = ((const unsigned long long*)&kv4)[0];
                *(unsigned long long*)&b1.x[0] = ((const unsigned long long*)&kv4)[1];
#    pragma unroll
                for (int hp = 0; hp < 4; hp++) {
                    du_mma_sync(sc[hp][k], b0, qf[hp][j * 2], sc[hp][k]);
                    du_mma_sync(sc[hp][k], b1, qf[hp][j * 2 + 1], sc[hp][k]);
                }
            }
        }

        // Wait for all waves to finish reading sm, then overlap next tile's K DMA with head_sums.
        bar();
        if (base + 64 < loop_limit) {
#    pragma unroll
            for (int j = 0; j < STAGES; j++) fetchk(base + 64, j);
        }

        // ReLU-weighted head reduction: partial[k] for key (base + k*16 + r) and head-group g.
        float p[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            f2 v01 = {0.f, 0.f}, v23 = {0.f, 0.f};
#    pragma unroll
            for (int hp = 0; hp < 4; hp++) {
                f2 x01, x23;
                if constexpr (POS_SCALE) {
                    x01 = {sc[hp][k].x[0], sc[hp][k].x[1]};
                    x23 = {sc[hp][k].x[2], sc[hp][k].x[3]};
                } else {
                    x01 = pk_mul((f2){sc[hp][k].x[0], sc[hp][k].x[1]}, scale2);
                    x23 = pk_mul((f2){sc[hp][k].x[2], sc[hp][k].x[3]}, scale2);
                }
                const f2 a01 = {!(x01[0] <= 0.f) ? x01[0] : 0.f, !(x01[1] <= 0.f) ? x01[1] : 0.f};
                const f2 a23 = {!(x23[0] <= 0.f) ? x23[0] : 0.f, !(x23[1] <= 0.f) ? x23[1] : 0.f};
                v01          = pk_fma(a01, (f2){weighted_heads[hp][0], weighted_heads[hp][1]}, v01);
                v23          = pk_fma(a23, (f2){weighted_heads[hp][2], weighted_heads[hp][3]}, v23);
            }
            const f2 s = pk_add(v01, v23);
            p[k]       = s[0] + s[1];
        }

        // 3-shuffle wave butterfly reduce-scatter across g = 0..3 -> lane (g*16+r) owns key (base + lane).
        const float s01_b = __shfl_xor((g & 1) ? p[0] : p[1], 16, 64);
        const float t0    = ((g & 1) ? p[1] : p[0]) + s01_b;
        const float s23_b = __shfl_xor((g & 1) ? p[2] : p[3], 16, 64);
        const float t1    = ((g & 1) ? p[3] : p[2]) + s23_b;
        const float recv  = __shfl_xor((g & 2) ? t0 : t1, 32, 64);
        const float v     = ((g & 2) ? t1 : t0) + recv;

        if (qt < T) {
            const int pos = base + lane;
            if (direct_emit) {
                if (pos < K) {
                    const bool ok = pos < valid;
                    const int id  = ok ? pos : -1;
                    row_ids[pos]  = id;
                    if (row_vals) row_vals[pos] = ok ? v : -INFINITY;
                    if (row_indices) row_indices[pos] = id;
                }
            } else {
                const uint32_t tw = (pos < valid) ? itk_twiddle(v) : 0u;
                const int tile    = base >> 6;
#    pragma unroll
                for (int ti = 0; ti < MAX_TILES; ti++) {
                    if (tile == ti) my_tw[ti] = tw;
                }
            }
        }
    }

    if (qt >= T) return;

    // Emit causal sliding-window suffix [K .. K+W-1] if requested.
    if (row_indices && W > 0) {
        for (int col = lane; col < W; col += 64) {
            const int src              = qt - (W - 1 - col);
            row_indices[K + col]       = (src >= 0) ? (src + S) : -1;
        }
    }

    if (direct_emit) {
        const int pad_start = (loop_limit + 63) & ~63;
        for (int k = pad_start + lane; k < K; k += 64) {
            row_ids[k] = -1;
            if (row_vals) row_vals[k] = -INFINITY;
            if (row_indices) row_indices[k] = -1;
        }
        return;
    }

    // Wave-private 4-pass 8-bit Radix Select for K < valid <= MAX_TILES * 64.
    // sm is already synchronized and idle; each wave owns a private 4 KB slice (1024 uint32_t).
    uint32_t* w_sm = reinterpret_cast<uint32_t*>(sm) + w * 1024;
    uint32_t* hist = w_sm;

    uint32_t prefix = 0u;
    uint32_t mask   = 0u;
    int rem         = K;
    bool early_exact = false;

#    pragma unroll
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - pass * 8;
        int h0, h1, h2, h3;
        if (pass <= 1) {
            // 4-way bank-interleaved histogram: (bin << 2) | (lane & 3) spreads 4 replicas across 4 DISTINCT LDS banks!
            const int bank = lane & 3;
#    pragma unroll
            for (int c = 0; c < 16; c++) hist[c * 64 + lane] = 0u;
            wait_lgkm0();
#    pragma unroll
            for (int ti = 0; ti < MAX_TILES; ti++) {
                const int col = ti * 64 + lane;
                if (col < valid && (pass == 0 || ((my_tw[ti] & mask) == prefix))) {
                    atomicAdd(&hist[(((my_tw[ti] >> shift) & 255u) << 2) | bank], 1u);
                }
            }
            wait_lgkm0();
            const int b_base = (63 - lane) * 4;
            const U4 r0      = reinterpret_cast<const U4*>(hist)[b_base + 3];
            const U4 r1      = reinterpret_cast<const U4*>(hist)[b_base + 2];
            const U4 r2      = reinterpret_cast<const U4*>(hist)[b_base + 1];
            const U4 r3      = reinterpret_cast<const U4*>(hist)[b_base + 0];
            h0               = static_cast<int>(r0[0] + r0[1] + r0[2] + r0[3]);
            h1               = static_cast<int>(r1[0] + r1[1] + r1[2] + r1[3]);
            h2               = static_cast<int>(r2[0] + r2[1] + r2[2] + r2[3]);
            h3               = static_cast<int>(r3[0] + r3[1] + r3[2] + r3[3]);
        } else {
            // Clear 256-bin histogram (4 stores/lane, wave-private).
            hist[lane]       = 0u;
            hist[lane + 64]  = 0u;
            hist[lane + 128] = 0u;
            hist[lane + 192] = 0u;
            wait_lgkm0();

#    pragma unroll
            for (int ti = 0; ti < MAX_TILES; ti++) {
                const int col = ti * 64 + lane;
                if (col < valid && ((my_tw[ti] & mask) == prefix)) {
                    atomicAdd(&hist[(my_tw[ti] >> shift) & 255u], 1u);
                }
            }
            wait_lgkm0();

            // Load 4 descending bins per lane via 16-byte coalesced ds_read_b128.
            const U4 hv = reinterpret_cast<const U4*>(hist)[63 - lane];
            h0          = static_cast<int>(hv[3]);  // bin 255 - 4*lane
            h1          = static_cast<int>(hv[2]);  // bin 254 - 4*lane
            h2          = static_cast<int>(hv[1]);  // bin 253 - 4*lane
            h3          = static_cast<int>(hv[0]);  // bin 252 - 4*lane
        }

        const int b0 = h0;
        const int b1 = b0 + h1;
        const int b2 = b1 + h2;
        const int b3 = b2 + h3;

        int lane_sum = b3;
#    pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int up = __shfl_up(lane_sum, off, 64);
            if (lane >= off) lane_sum += up;
        }
        const int up1        = __shfl_up(lane_sum, 1, 64);
        const int prev_total = (lane == 0) ? 0 : up1;
        const int c3         = lane_sum;

        const unsigned long long bm = __ballot(c3 >= rem);
        const int win_lane          = __ffsll(bm) - 1;

        int thr = 0, gt_cnt = 0, eq_cnt = 0;
        if (lane == win_lane) {
            if (prev_total + b0 >= rem) {
                thr    = 255 - 4 * lane;
                gt_cnt = prev_total;
                eq_cnt = h0;
            } else if (prev_total + b1 >= rem) {
                thr    = 254 - 4 * lane;
                gt_cnt = prev_total + b0;
                eq_cnt = h1;
            } else if (prev_total + b2 >= rem) {
                thr    = 253 - 4 * lane;
                gt_cnt = prev_total + b1;
                eq_cnt = h2;
            } else {
                thr    = 252 - 4 * lane;
                gt_cnt = prev_total + b2;
                eq_cnt = h3;
            }
        }
        thr    = __shfl(thr, win_lane, 64);
        gt_cnt = __shfl(gt_cnt, win_lane, 64);
        eq_cnt = __shfl(eq_cnt, win_lane, 64);

        prefix |= (static_cast<uint32_t>(thr) << shift);
        mask   |= (0xffu << shift);
        rem    -= gt_cnt;
        if (rem == eq_cnt) {
            early_exact = true;
            break;
        }
    }

    // Stage selected K indices & twiddled keys into wave-private 4 KB LDS (2 KB s_ids + 2 KB s_tw)
    // for 100%-coalesced global burst stores.
    int* s_ids      = reinterpret_cast<int*>(w_sm);
    uint32_t* s_tw  = w_sm + 512;
    int write_idx   = 0;
    int ties_left   = early_exact ? 0 : rem;
    const uint32_t thr_key = prefix;

#    pragma unroll
    for (int ti = 0; ti < MAX_TILES; ti++) {
        const int col     = ti * 64 + lane;
        const uint32_t tw = my_tw[ti];
        const bool ok     = col < valid;
        const bool is_gt            = ok && (early_exact ? (tw >= thr_key) : (tw > thr_key));
        const unsigned long long mg = __ballot(is_gt);
        if (mg) {
            const int rk = wave_mbcnt(mg);
            if (is_gt) {
                const int p = write_idx + rk;
                s_ids[p]    = col;
                s_tw[p]     = tw;
            }
            write_idx += __popcll(mg);
        }
        if (ties_left > 0) {
            const bool is_eq            = ok && (tw == thr_key);
            const unsigned long long me = __ballot(is_eq);
            if (me) {
                const int rk   = wave_mbcnt(me);
                const int cnt  = __popcll(me);
                const int take = cnt < ties_left ? cnt : ties_left;
                if (is_eq && rk < take) {
                    const int p = write_idx + rk;
                    s_ids[p]    = col;
                    s_tw[p]     = tw;
                }
                write_idx += take;
                ties_left -= take;
            }
        }
    }
    wait_lgkm0();

    // Coalesced global flush (K = 512 -> 8 x 64-lane burst stores).
#    pragma unroll
    for (int i = 0; i < 8; i++) {
        const int p   = i * 64 + lane;
        const int id  = s_ids[p];
        row_ids[p]    = id;
        if (row_vals) row_vals[p] = itk_untwiddle(s_tw[p]);
        if (row_indices) row_indices[p] = id;
    }
#else
    (void)q; (void)kv; (void)weights; (void)out_ids; (void)out_vals; (void)out_indices;
    (void)T; (void)S; (void)ratio; (void)scale; (void)K; (void)W;
#endif
}

// Streaming Online Radix Top-K Fused BF16 Indexer Forward (H=64, D=128, K=512) for ANY S > 1024 (8K-64K+):
// - 4 query waves/CTA (256 threads), 32260 B LDS (16384 B K tile + 15872 B wave staging STG_CAP=496 + 4 B flag)
//   -> 2 CTAs/CU = 8 waves/CU with ZERO score-tensor HBM allocation (eliminates 4.0 GB at 64K!).
// - Split Phase 1 (warmup 0..511) & Phase 2 (ultra-lean hot streaming loop 512..S): ZERO __syncthreads_or in hot loop,
//   single post-MFMA bar(), sc[4][4] 100% dead before compaction (keeps VGPRs ~198 like idx_fwd!), and STG_TRIG=368
//   triggers only ~1-4 cooperative parallel compactions across 32-256 tiles using idle 16 KB `sm` (4-way bank-interleaved
//   histogram + uniform-byte pass-0 skip!).
template<bool POS_SCALE = true>
__global__ __launch_bounds__(256, 1) void csa2_fast_indexer_fwd_topk_stream_kernel(
    const bf* __restrict__ q, const bf* __restrict__ kv, const bf* __restrict__ weights,
    int* __restrict__ out_ids, float* __restrict__ out_vals, int* __restrict__ out_indices,
    int T, int S, int ratio, float scale, int K, int W) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int H        = 64;
    constexpr int D        = 128;
    constexpr int STAGES   = 4;
    constexpr int QGROUP   = 4;
    constexpr int STG_CAP  = 496;  // 368 + 64 (trigger tile) + 64 (next tile before compact) = 496 <= STG_CAP!
    constexpr int STG_TRIG = 368;

    const int lane  = threadIdx.x & 63;
    const int w     = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r     = lane & 15;
    const int g     = lane >> 4;
    const int group = (int)gridDim.x - 1 - (int)blockIdx.x;  // heaviest causal rows first
    const int qbase = blockIdx.y * T;
    const int kbase = blockIdx.y * S;

    const int qt = group * QGROUP + w;
    const int t  = qbase + qt;
    const int h  = r;

    const int valid = qt < T ? int(max(0LL, min(((long long)qt + 1) / ratio, (long long)S))) : 0;
    const int causal_limit =
        int(max(0LL, min(((long long)min((group + 1) * QGROUP, T)) / ratio, (long long)S)));
    const int loop_limit = causal_limit;

    kv += (size_t)kbase * D;
    __shared__ __align__(16) bf sm[STAGES * 2048];        // 16384 B (K tile; reused as 4 x 4 KB radix scratch)
    __shared__ __align__(16) uint32_t stg_tw[4][STG_CAP]; //  7936 B
    __shared__ __align__(16) int stg_id[4][STG_CAP];      //  7936 B
    __shared__ int compact_flag;                          //     4 B -> total 32260 B <= 32768 B (2 CTAs/CU!)
    if (threadIdx.x == 0) compact_flag = 0;

    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};

    // Load Q [64, 128] for this wave's query row into registers (64 VGPRs).
    BC qf[4][8];
#    pragma unroll
    for (int hpbase = 0; hpbase < 4; hpbase += 2) {
        U4 v[2][4];
#    pragma unroll
        for (int u = 0; u < 2; u++) {
            const bool ok = qt < T;
            const U4* ptr =
                ok ? reinterpret_cast<const U4*>(q + ((size_t)t * H + h + (hpbase + u) * 16) * D + g * 8) : nullptr;
#    pragma unroll
            for (int j = 0; j < 4; j++) v[u][j] = ok ? ptr[j * 4] : U4{0, 0, 0, 0};
        }
        asm volatile(""
                     : "+v"(v[0][0]), "+v"(v[0][1]), "+v"(v[0][2]), "+v"(v[0][3]), "+v"(v[1][0]), "+v"(v[1][1]),
                       "+v"(v[1][2]), "+v"(v[1][3])::"memory");
#    pragma unroll
        for (int u = 0; u < 2; u++) {
#    pragma unroll
            for (int j = 0; j < 4; j++) {
                *(unsigned long long*)&qf[hpbase + u][j * 2].x[0]     = ((unsigned long long*)&v[u][j])[0];
                *(unsigned long long*)&qf[hpbase + u][j * 2 + 1].x[0] = ((unsigned long long*)&v[u][j])[1];
            }
        }
    }

    float w_row[4];
#    pragma unroll
    for (int hp = 0; hp < 4; hp++) {
        const float wv = (qt < T) ? (float)weights[(size_t)t * H + h + hp * 16] : 0.f;
        w_row[hp]      = POS_SCALE ? (wv * scale) : wv;
    }
    float weighted_heads[4][4];
#    pragma unroll
    for (int hp = 0; hp < 4; hp++) {
#    pragma unroll
        for (int z = 0; z < 4; z++) weighted_heads[hp][z] = __shfl(w_row[hp], g + 4 * z, 64);
    }

    const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), k_row = w * 16 + unsw / 32, k_col = unsw % 32;
    int frag_a[4];
#    pragma unroll
    for (int k = 0; k < 4; k++) {
        int a     = (k * 16 + r) * 32 + g * 8;
        a        ^= (a >> 6 & 7) << 3;
        frag_a[k] = a;
    }
    asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");

    auto fetchk = [&](int base_k, int j) {
        const int key = base_k + k_row;
        const int off = (key < loop_limit) ? key * (D * 2) + (j * 32 + k_col) * 2 : -1;
        ld_lds(kd, off, sm + j * 2048 + w * 512);
    };

    uint32_t top_tw[8];
    int top_id[8];
#    pragma unroll
    for (int ti = 0; ti < 8; ti++) {
        top_tw[ti] = 0u;
        top_id[ti] = -1;
    }
    uint32_t min_tw = 0u;
    int stg_cnt     = 0;

    uint32_t* my_stw = stg_tw[w];
    int* my_sid      = stg_id[w];
    uint32_t* w_sm   = reinterpret_cast<uint32_t*>(sm) + w * 1024;

    const bool direct_emit = (valid <= K);
    const int stride_idx   = K + W;
    int* row_ids           = out_ids + (size_t)t * K;
    float* row_vals        = out_vals ? (out_vals + (size_t)t * K) : nullptr;
    int* row_indices       = out_indices ? (out_indices + (size_t)t * stride_idx) : nullptr;
    const f2 scale2        = {scale, scale};

    auto compute_tile_v = [&](bool issue_next_fetch, int next_base) -> float {
        CF sc[4][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < 4; hp++) du_fill_fragment(sc[hp][k], 0.f);
        }
        wait_vm0_bar();
#    pragma unroll
        for (int j = 0; j < STAGES; j++) {
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                const U4 kv4 = *(const U4*)(sm + j * 2048 + frag_a[k]);
                AF b0, b1;
                *(unsigned long long*)&b0.x[0] = ((const unsigned long long*)&kv4)[0];
                *(unsigned long long*)&b1.x[0] = ((const unsigned long long*)&kv4)[1];
#    pragma unroll
                for (int hp = 0; hp < 4; hp++) {
                    du_mma_sync(sc[hp][k], b0, qf[hp][j * 2], sc[hp][k]);
                    du_mma_sync(sc[hp][k], b1, qf[hp][j * 2 + 1], sc[hp][k]);
                }
            }
        }
        bar();
        if (issue_next_fetch) {
#    pragma unroll
            for (int j = 0; j < STAGES; j++) fetchk(next_base, j);
        }
        float p[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            f2 v01 = {0.f, 0.f}, v23 = {0.f, 0.f};
#    pragma unroll
            for (int hp = 0; hp < 4; hp++) {
                f2 x01, x23;
                if constexpr (POS_SCALE) {
                    x01 = {sc[hp][k].x[0], sc[hp][k].x[1]};
                    x23 = {sc[hp][k].x[2], sc[hp][k].x[3]};
                } else {
                    x01 = pk_mul((f2){sc[hp][k].x[0], sc[hp][k].x[1]}, scale2);
                    x23 = pk_mul((f2){sc[hp][k].x[2], sc[hp][k].x[3]}, scale2);
                }
                const f2 a01 = {!(x01[0] <= 0.f) ? x01[0] : 0.f, !(x01[1] <= 0.f) ? x01[1] : 0.f};
                const f2 a23 = {!(x23[0] <= 0.f) ? x23[0] : 0.f, !(x23[1] <= 0.f) ? x23[1] : 0.f};
                v01          = pk_fma(a01, (f2){weighted_heads[hp][0], weighted_heads[hp][1]}, v01);
                v23          = pk_fma(a23, (f2){weighted_heads[hp][2], weighted_heads[hp][3]}, v23);
            }
            const f2 s = pk_add(v01, v23);
            p[k]       = s[0] + s[1];
        }
        const float s01_b = __shfl_xor((g & 1) ? p[0] : p[1], 16, 64);
        const float t0    = ((g & 1) ? p[1] : p[0]) + s01_b;
        const float s23_b = __shfl_xor((g & 1) ? p[2] : p[3], 16, 64);
        const float t1    = ((g & 1) ? p[3] : p[2]) + s23_b;
        const float recv  = __shfl_xor((g & 2) ? t0 : t1, 32, 64);
        return ((g & 2) ? t1 : t0) + recv;
    };

    if (loop_limit > 0) {
#    pragma unroll
        for (int j = 0; j < STAGES; j++) fetchk(0, j);
    }

    // ---- Phase 1: Warmup tiles [0 .. min(512, loop_limit)) ----
    const int phase1_lim = (loop_limit < 512) ? loop_limit : 512;
#    pragma unroll 1
    for (int base = 0; base < phase1_lim; base += 64) {
        const float v = compute_tile_v(base + 64 < loop_limit, base + 64);
        if (qt < T) {
            const int pos = base + lane;
            if (direct_emit) {
                const bool ok = pos < valid;
                const int id  = ok ? pos : -1;
                row_ids[pos]  = id;
                if (row_vals) row_vals[pos] = ok ? v : -INFINITY;
                if (row_indices) row_indices[pos] = id;
            } else {
                const uint32_t tw = itk_twiddle(v);
                const int tile    = base >> 6;
#    pragma unroll
                for (int ti = 0; ti < 8; ti++) {
                    if (tile == ti) {
                        top_tw[ti] = tw;
                        top_id[ti] = pos;
                    }
                }
            }
        }
    }

    // Compute exact initial min_tw across the 512 warmup elements.
    if (qt < T && !direct_emit) {
        uint32_t mn = top_tw[0];
#    pragma unroll
        for (int ti = 1; ti < 8; ti++) {
            if (top_tw[ti] < mn) mn = top_tw[ti];
        }
#    pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const uint32_t other = __shfl_xor(mn, off, 64);
            if (other < mn) mn = other;
        }
        min_tw = mn;
    }

    // ---- Phase 2: Ultra-lean hot streaming loop [512 .. loop_limit) + single unified compaction block ----
    // sc[4][4] is 100% dead before compaction -> low VGPR pressure; ZERO __syncthreads_or in hot loop!
    int base = 512;
#    pragma unroll 1
    while (loop_limit > 512) {
        const bool is_end = (base >= loop_limit);
        int do_compact    = 0;

        if (!is_end) {
            // compact_flag written in previous tile becomes visible at wait_vm0_bar() inside compute_tile_v!
            // Read after wait_vm0_bar() -> split read via explicit pre-bar wait is free because we check before fetchk!
            CF sc[4][4];
#    pragma unroll
            for (int k = 0; k < 4; k++) {
#    pragma unroll
                for (int hp = 0; hp < 4; hp++) du_fill_fragment(sc[hp][k], 0.f);
            }
            wait_vm0_bar();
            do_compact = compact_flag;  // uniform across all 4 waves!
#    pragma unroll
            for (int j = 0; j < STAGES; j++) {
#    pragma unroll
                for (int k = 0; k < 4; k++) {
                    const U4 kv4 = *(const U4*)(sm + j * 2048 + frag_a[k]);
                    AF b0, b1;
                    *(unsigned long long*)&b0.x[0] = ((const unsigned long long*)&kv4)[0];
                    *(unsigned long long*)&b1.x[0] = ((const unsigned long long*)&kv4)[1];
#    pragma unroll
                    for (int hp = 0; hp < 4; hp++) {
                        du_mma_sync(sc[hp][k], b0, qf[hp][j * 2], sc[hp][k]);
                        du_mma_sync(sc[hp][k], b1, qf[hp][j * 2 + 1], sc[hp][k]);
                    }
                }
            }
            bar();
            if (!do_compact && base + 64 < loop_limit) {
#    pragma unroll
                for (int j = 0; j < STAGES; j++) fetchk(base + 64, j);
            }
            float p[4];
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                f2 v01 = {0.f, 0.f}, v23 = {0.f, 0.f};
#    pragma unroll
                for (int hp = 0; hp < 4; hp++) {
                    f2 x01, x23;
                    if constexpr (POS_SCALE) {
                        x01 = {sc[hp][k].x[0], sc[hp][k].x[1]};
                        x23 = {sc[hp][k].x[2], sc[hp][k].x[3]};
                    } else {
                        x01 = pk_mul((f2){sc[hp][k].x[0], sc[hp][k].x[1]}, scale2);
                        x23 = pk_mul((f2){sc[hp][k].x[2], sc[hp][k].x[3]}, scale2);
                    }
                    const f2 a01 = {!(x01[0] <= 0.f) ? x01[0] : 0.f, !(x01[1] <= 0.f) ? x01[1] : 0.f};
                    const f2 a23 = {!(x23[0] <= 0.f) ? x23[0] : 0.f, !(x23[1] <= 0.f) ? x23[1] : 0.f};
                    v01          = pk_fma(a01, (f2){weighted_heads[hp][0], weighted_heads[hp][1]}, v01);
                    v23          = pk_fma(a23, (f2){weighted_heads[hp][2], weighted_heads[hp][3]}, v23);
                }
                const f2 s = pk_add(v01, v23);
                p[k]       = s[0] + s[1];
            }
            const float s01_b = __shfl_xor((g & 1) ? p[0] : p[1], 16, 64);
            const float t0    = ((g & 1) ? p[1] : p[0]) + s01_b;
            const float s23_b = __shfl_xor((g & 1) ? p[2] : p[3], 16, 64);
            const float t1    = ((g & 1) ? p[3] : p[2]) + s23_b;
            const float recv  = __shfl_xor((g & 2) ? t0 : t1, 32, 64);
            const float v     = ((g & 2) ? t1 : t0) + recv;

            // sc[4][4] is now 100% DEAD!
            if (qt < T && !direct_emit && base < valid) {
                const int pos     = base + lane;
                const uint32_t tw = (pos < valid) ? itk_twiddle(v) : 0u;
                const bool pass_k = (pos < valid) && (tw > min_tw);
                const uint64_t pm = static_cast<uint64_t>(__ballot(pass_k));
                if (pm) {
                    const int rk = wave_mbcnt(pm);
                    if (pass_k) {
                        my_stw[stg_cnt + rk] = tw;
                        my_sid[stg_cnt + rk] = pos;
                    }
                    stg_cnt += __popcll(pm);
                }
            }
            if (!do_compact) {
                if (lane == 0 && qt < T && !direct_emit && stg_cnt > STG_TRIG) compact_flag = 1;
                base += 64;
                continue;
            }
        } else {
            if (lane == 0 && qt < T && !direct_emit && stg_cnt > 0) compact_flag = 1;
            bar();
            do_compact = compact_flag;
            if (!do_compact) break;
        }

        // ---- Rare cooperative parallel compaction (~1-4 times total; sm is 100% idle, sc[4][4] is 100% dead!) ----
        if (qt < T && !direct_emit && stg_cnt > 0) {
            uint32_t* hist         = w_sm;
            uint32_t prefix        = 0u;
            uint32_t mask          = 0u;
            int rem                = 512;
            bool early_exact       = false;
            const int n_stg_chunks = (stg_cnt + 63) >> 6;

            // Uniform-byte pre-check: skips Pass 0 (and any other constant byte) in 1 cycle with ZERO LDS atomics!
            uint32_t b_or  = 0u;
            uint32_t b_and = 0xffffffffu;
#    pragma unroll
            for (int ti = 0; ti < 8; ti++) {
                b_or  |= top_tw[ti];
                b_and &= top_tw[ti];
            }
            for (int sc_i = 0; sc_i < n_stg_chunks; sc_i++) {
                const int idx = sc_i * 64 + lane;
                if (idx < stg_cnt) {
                    const uint32_t st = my_stw[idx];
                    b_or  |= st;
                    b_and &= st;
                }
            }
#    pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                b_or  |= __shfl_xor(b_or, off, 64);
                b_and &= __shfl_xor(b_and, off, 64);
            }
            const uint32_t b_diff = b_or ^ b_and;

#    pragma unroll
            for (int pass = 0; pass < 4; pass++) {
                const int shift = 24 - pass * 8;
                if (((b_diff >> shift) & 0xffu) == 0u) {
                    prefix |= (b_and & (0xffu << shift));
                    mask   |= (0xffu << shift);
                    continue;
                }
                int h0, h1, h2, h3;
                if (pass <= 1) {
                    const int bank = lane & 3;
#    pragma unroll
                    for (int c = 0; c < 16; c++) hist[c * 64 + lane] = 0u;
                    wait_lgkm0();
#    pragma unroll
                    for (int ti = 0; ti < 8; ti++) {
                        if (mask == 0u || ((top_tw[ti] & mask) == prefix)) {
                            atomicAdd(&hist[(((top_tw[ti] >> shift) & 255u) << 2) | bank], 1u);
                        }
                    }
                    for (int sc_i = 0; sc_i < n_stg_chunks; sc_i++) {
                        const int idx = sc_i * 64 + lane;
                        if (idx < stg_cnt) {
                            const uint32_t st = my_stw[idx];
                            if (mask == 0u || ((st & mask) == prefix)) {
                                atomicAdd(&hist[(((st >> shift) & 255u) << 2) | bank], 1u);
                            }
                        }
                    }
                    wait_lgkm0();
                    const int b_base = (63 - lane) * 4;
                    const U4 r0      = reinterpret_cast<const U4*>(hist)[b_base + 3];
                    const U4 r1      = reinterpret_cast<const U4*>(hist)[b_base + 2];
                    const U4 r2      = reinterpret_cast<const U4*>(hist)[b_base + 1];
                    const U4 r3      = reinterpret_cast<const U4*>(hist)[b_base + 0];
                    h0               = static_cast<int>(r0[0] + r0[1] + r0[2] + r0[3]);
                    h1               = static_cast<int>(r1[0] + r1[1] + r1[2] + r1[3]);
                    h2               = static_cast<int>(r2[0] + r2[1] + r2[2] + r2[3]);
                    h3               = static_cast<int>(r3[0] + r3[1] + r3[2] + r3[3]);
                } else {
                    hist[lane]       = 0u;
                    hist[lane + 64]  = 0u;
                    hist[lane + 128] = 0u;
                    hist[lane + 192] = 0u;
                    wait_lgkm0();
#    pragma unroll
                    for (int ti = 0; ti < 8; ti++) {
                        if ((top_tw[ti] & mask) == prefix) {
                            atomicAdd(&hist[(top_tw[ti] >> shift) & 255u], 1u);
                        }
                    }
                    for (int sc_i = 0; sc_i < n_stg_chunks; sc_i++) {
                        const int idx = sc_i * 64 + lane;
                        if (idx < stg_cnt) {
                            const uint32_t st = my_stw[idx];
                            if ((st & mask) == prefix) {
                                atomicAdd(&hist[(st >> shift) & 255u], 1u);
                            }
                        }
                    }
                    wait_lgkm0();
                    const U4 hv = reinterpret_cast<const U4*>(hist)[63 - lane];
                    h0          = static_cast<int>(hv[3]);
                    h1          = static_cast<int>(hv[2]);
                    h2          = static_cast<int>(hv[1]);
                    h3          = static_cast<int>(hv[0]);
                }

                const int b0 = h0;
                const int b1 = b0 + h1;
                const int b2 = b1 + h2;
                const int b3 = b2 + h3;

                int lane_sum = b3;
#    pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    const int up = __shfl_up(lane_sum, off, 64);
                    if (lane >= off) lane_sum += up;
                }
                const int up1        = __shfl_up(lane_sum, 1, 64);
                const int prev_total = (lane == 0) ? 0 : up1;
                const int c3         = lane_sum;

                const uint64_t bm  = static_cast<uint64_t>(__ballot(c3 >= rem));
                const int win_lane = __builtin_ctzll(bm);

                int thr = 0, gt_cnt = 0, eq_cnt = 0;
                if (lane == win_lane) {
                    if (prev_total + b0 >= rem) {
                        thr    = 255 - 4 * lane;
                        gt_cnt = prev_total;
                        eq_cnt = h0;
                    } else if (prev_total + b1 >= rem) {
                        thr    = 254 - 4 * lane;
                        gt_cnt = prev_total + b0;
                        eq_cnt = h1;
                    } else if (prev_total + b2 >= rem) {
                        thr    = 253 - 4 * lane;
                        gt_cnt = prev_total + b1;
                        eq_cnt = h2;
                    } else {
                        thr    = 252 - 4 * lane;
                        gt_cnt = prev_total + b2;
                        eq_cnt = h3;
                    }
                }
                thr    = __shfl(thr, win_lane, 64);
                gt_cnt = __shfl(gt_cnt, win_lane, 64);
                eq_cnt = __shfl(eq_cnt, win_lane, 64);

                prefix |= (static_cast<uint32_t>(thr) << shift);
                mask   |= (0xffu << shift);
                rem    -= gt_cnt;
                if (rem == eq_cnt) {
                    early_exact = true;
                    break;
                }
            }

            const uint32_t thr_key = prefix;
            int ties_left          = early_exact ? 0 : rem;

            // Pass 1: mark kept slots in top_tw[0..7].
            uint32_t keep_mask = 0u;
#    pragma unroll
            for (int ti = 0; ti < 8; ti++) {
                const uint32_t tw = top_tw[ti];
                bool keep         = early_exact ? (tw >= thr_key) : (tw > thr_key);
                if (!early_exact && ties_left > 0) {
                    const bool is_eq  = (tw == thr_key);
                    const uint64_t me = static_cast<uint64_t>(__ballot(is_eq));
                    if (me) {
                        const int cnt  = __popcll(me);
                        const int take = cnt < ties_left ? cnt : ties_left;
                        if (is_eq && wave_mbcnt(me) < take) keep = true;
                        ties_left -= take;
                    }
                }
                if (keep) keep_mask |= (1u << ti);
            }

            // Pass 2: compact exact M surviving staged items into w_sm[0..511] / w_sm[512..1023] (zero RAW hazard!).
            uint32_t* surv_tw = w_sm;
            int* surv_id      = reinterpret_cast<int*>(w_sm + 512);
            int write_s       = 0;
            for (int sc_i = 0; sc_i < n_stg_chunks; sc_i++) {
                const int idx     = sc_i * 64 + lane;
                const bool ok     = (idx < stg_cnt);
                const uint32_t st = ok ? my_stw[idx] : 0u;
                const int si      = ok ? my_sid[idx] : -1;
                bool keep_s       = ok && (early_exact ? (st >= thr_key) : (st > thr_key));
                if (!early_exact && ties_left > 0) {
                    const bool is_eq  = ok && (st == thr_key);
                    const uint64_t me = static_cast<uint64_t>(__ballot(is_eq));
                    if (me) {
                        const int cnt  = __popcll(me);
                        const int take = cnt < ties_left ? cnt : ties_left;
                        if (is_eq && wave_mbcnt(me) < take) keep_s = true;
                        ties_left -= take;
                    }
                }
                const uint64_t ms = static_cast<uint64_t>(__ballot(keep_s));
                if (ms) {
                    const int rk = wave_mbcnt(ms);
                    if (keep_s) {
                        surv_tw[write_s + rk] = st;
                        surv_id[write_s + rk] = si;
                    }
                    write_s += __popcll(ms);
                }
            }
            wait_lgkm0();

            // Pass 3: replace exact M evicted slots in top_tw/top_id in-place and refresh tight min_tw.
            int take_ptr = 0;
            uint32_t mn  = 0xffffffffu;
#    pragma unroll
            for (int ti = 0; ti < 8; ti++) {
                const bool evict  = (((keep_mask >> ti) & 1u) == 0u);
                const uint64_t em = static_cast<uint64_t>(__ballot(evict));
                if (em) {
                    const int rk = wave_mbcnt(em);
                    if (evict) {
                        top_tw[ti] = surv_tw[take_ptr + rk];
                        top_id[ti] = surv_id[take_ptr + rk];
                    }
                    take_ptr += __popcll(em);
                }
                if (top_tw[ti] < mn) mn = top_tw[ti];
            }
#    pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                const uint32_t other = __shfl_xor(mn, off, 64);
                if (other < mn) mn = other;
            }
            min_tw  = mn;
            stg_cnt = 0;
        }
        if (is_end) break;
        if (threadIdx.x == 0) compact_flag = 0;
        bar();  // release sm and publish compact_flag = 0 before next tile's K DMA!
        if (base + 64 < loop_limit) {
#    pragma unroll
            for (int j = 0; j < STAGES; j++) fetchk(base + 64, j);
        }
        base += 64;
    }

    if (qt >= T) return;

    if (row_indices && W > 0) {
        for (int col = lane; col < W; col += 64) {
            const int src        = qt - (W - 1 - col);
            row_indices[K + col] = (src >= 0) ? (src + S) : -1;
        }
    }

    if (direct_emit) {
        const int pad_start = (loop_limit + 63) & ~63;
        for (int k = pad_start + lane; k < K; k += 64) {
            row_ids[k] = -1;
            if (row_vals) row_vals[k] = -INFINITY;
            if (row_indices) row_indices[k] = -1;
        }
        return;
    }

    // Direct 8 x 64-lane coalesced burst flush from registers (zero extra LDS staging!).
#    pragma unroll
    for (int i = 0; i < 8; i++) {
        const int p   = i * 64 + lane;
        const int id  = top_id[i];
        row_ids[p]    = id;
        if (row_vals) row_vals[p] = itk_untwiddle(top_tw[i]);
        if (row_indices) row_indices[p] = id;
    }
#else
    (void)q; (void)kv; (void)weights; (void)out_ids; (void)out_vals; (void)out_indices;
    (void)T; (void)S; (void)ratio; (void)scale; (void)K; (void)W;
#endif
}

}  // namespace ftrain_indexer_fwd_topk_csa2

extern "C" FTRAIN_API FTrainStatus ftrainIndexerFwdTopkIndices(
    const void* q, const void* k, const void* w, int* out_ids, float* out_vals, int* out_indices,
    int B, int T, int S, int H, int D, int ratio, float sm_scale, int top_k, int window_size, FTrainStream stream) {
    if (!q || !k || !w || !out_ids || B <= 0 || T <= 0 || S <= 0 || H != 64 || D != 128 || ratio <= 0 ||
        top_k != 512 || static_cast<int64_t>(S) * 256 > INT32_MAX || window_size < 0) {
        return FTRAIN_STATUS_UNSUPPORTED;
    }
    hipStream_t hip_stream = static_cast<hipStream_t>(stream);
    dim3 grid((T + 3) / 4, B);
    if (S <= 1024) {
        if (sm_scale > 0.f) {
            hipLaunchKernelGGL((ftrain_indexer_fwd_topk_csa2::csa2_fast_indexer_fwd_topk_kernel<16, true>), grid, 256,
                               0, hip_stream, static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(q),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(k),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(w), out_ids, out_vals, out_indices,
                               T, S, ratio, sm_scale, top_k, window_size);
        } else {
            hipLaunchKernelGGL((ftrain_indexer_fwd_topk_csa2::csa2_fast_indexer_fwd_topk_kernel<16, false>), grid, 256,
                               0, hip_stream, static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(q),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(k),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(w), out_ids, out_vals, out_indices,
                               T, S, ratio, sm_scale, top_k, window_size);
        }
    } else {
        if (sm_scale > 0.f) {
            hipLaunchKernelGGL((ftrain_indexer_fwd_topk_csa2::csa2_fast_indexer_fwd_topk_stream_kernel<true>), grid,
                               256, 0, hip_stream, static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(q),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(k),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(w), out_ids, out_vals, out_indices,
                               T, S, ratio, sm_scale, top_k, window_size);
        } else {
            hipLaunchKernelGGL((ftrain_indexer_fwd_topk_csa2::csa2_fast_indexer_fwd_topk_stream_kernel<false>), grid,
                               256, 0, hip_stream, static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(q),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(k),
                               static_cast<const ftrain_indexer_fwd_topk_csa2::bf*>(w), out_ids, out_vals, out_indices,
                               T, S, ratio, sm_scale, top_k, window_size);
        }
    }
    const hipError_t st = hipGetLastError();
    return st == hipSuccess ? FTRAIN_STATUS_SUCCESS : FTRAIN_STATUS_INTERNAL_ERROR;
}
