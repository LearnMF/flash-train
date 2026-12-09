// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "mhc_fused.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#if defined(__gfx936__) || defined(__gfx938__)
#include <du_mma.h>
using namespace du::dumma;
#endif

namespace ftrain {
namespace mhc_fused {
namespace {

using Words2 = unsigned __attribute__((ext_vector_type(2)));
using Words4 = unsigned __attribute__((ext_vector_type(4)));
using Floats2 = float __attribute__((ext_vector_type(2)));
using Floats4 = float __attribute__((ext_vector_type(4)));

constexpr int kStreams = 4;
constexpr int kOutputs = 24;  // 2 * 4 + 4 * 4
constexpr int kGradWSplits = 4;
constexpr int kMaxSinkhornIters = 256;

// Forward projection LDS layout (matches mixed_fp32_proj_rms_compute_h_fwd).
constexpr int kFwdXWordsPerRow = 34;
constexpr int kFwdWStride = 74;
constexpr size_t kFwdProjLdsBytes =
    (64 * kFwdXWordsPerRow + 32 * kFwdWStride) * sizeof(float);

__device__ __forceinline__ float bf16_to_f32(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __hip_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void store_bf16_x8(__hip_bfloat16* dst, const float* vals) {
#if defined(__gfx938__)
    unsigned largest = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        largest = max(largest, __float_as_uint(vals[e]) & 0x7fffffffu);
    }
    if (largest <= 0x7f800000u) {
        Words4 bits;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const auto value = __builtin_hcu_cvt_pk_bf16_f32(0, vals[2 * e], 0, vals[2 * e + 1], 0);
            unsigned word;
            __builtin_memcpy(&word, &value, sizeof(word));
            bits[e] = word;
        }
        *reinterpret_cast<Words4*>(dst) = bits;
        return;
    }
#endif
    __hip_bfloat16 out_bf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) out_bf[e] = f32_to_bf16(vals[e]);
    Words4 packed;
    __builtin_memcpy(&packed, out_bf, sizeof(packed));
    *reinterpret_cast<Words4*>(dst) = packed;
}

__device__ __forceinline__ float bperm_lane(int src_lane, float v) {
#if defined(__gfx936__)
    return __uint_as_float(__builtin_amdgcn_ds_bpermute(src_lane * 4, __float_as_uint(v)));
#elif defined(__gfx938__)
    const unsigned bits = __float_as_uint(v);
    const unsigned lo = __builtin_amdgcn_ds_bpermute((src_lane & 31) * 4, bits);
    const unsigned hi = __builtin_amdgcn_ds_bpermute(((src_lane & 31) + 32) * 4, bits);
    return __uint_as_float((src_lane & 32) ? hi : lo);
#else
    return __shfl(v, src_lane, 64);
#endif
}

// ============================================================================
// Sinkhorn 4x4 warp-subgroup primitives (16 consecutive lanes per 4x4 matrix).
// Matches fp32_sinkhorn_fwd.hip and fp32_sinkhorn_bwd.hip exactly.
// ============================================================================
template<int Delta>
__device__ __forceinline__ float sk4_exchange(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Delta < 4) {
        constexpr int quad = Delta == 1 ? 0xb1 : 0x4e;
        return __uint_as_float(static_cast<unsigned>(__builtin_amdgcn_update_dpp(
            0, static_cast<int>(__float_as_uint(value)), quad, 0xf, 0xf, false)));
    } else if constexpr (Delta < 32) {
        return __uint_as_float(__builtin_amdgcn_ds_swizzle(
            __float_as_uint(value), 0x1f | (Delta << 10)));
    }
#endif
    return __shfl_xor(value, Delta, 16);
}

__device__ __forceinline__ float sk4_row_sum(float v) {
    v += sk4_exchange<1>(v);
    v += sk4_exchange<2>(v);
    return v;
}

__device__ __forceinline__ float sk4_col_sum(float v) {
    v += sk4_exchange<4>(v);
    v += sk4_exchange<8>(v);
    return v;
}

__device__ __forceinline__ float sk4_row_max(float v) {
    v = fmaxf(v, sk4_exchange<1>(v));
    v = fmaxf(v, sk4_exchange<2>(v));
    return v;
}

__device__ __forceinline__ float sk_fast_inv(float divisor) {
#if defined(__HIP_DEVICE_COMPILE__)
    float inverse, residual;
    asm volatile("s_nop 0\nv_rcp_f32 %0, %2\n"
                 "v_fma_f32 %1, -%2, %0, 1.0\n"
                 "v_fmac_f32 %0, %1, %0\n"
                 : "=&v"(inverse), "=&v"(residual)
                 : "v"(divisor));
    return inverse;
#else
    return 1.0f / divisor;
#endif
}

__device__ __forceinline__ void sk4_forward_lane(float logit, int num_iters, float sk_eps,
                                                 float& m_init_val, float& h_res_val) {
    const float mx = sk4_row_max(logit);
    float v = expf(logit - mx);
    v = v / sk4_row_sum(v) + sk_eps;
    m_init_val = v;
    if (num_iters > 0) {
        v = v * sk_fast_inv(sk4_col_sum(v) + sk_eps);
    }
    for (int t = 1; t < num_iters; ++t) {
        v = v * sk_fast_inv(sk4_row_sum(v) + sk_eps);
        v = v * sk_fast_inv(sk4_col_sum(v) + sk_eps);
    }
    h_res_val = v;
}

__device__ __forceinline__ float sk4_backward_lds(float v_init, float g_in, int e,
                                                  int num_iters, float sk_eps,
                                                  float* __restrict__ state_buf) {
    const int r = e >> 2;
    const int c = e & 3;
    const float soft = v_init - sk_eps;
    float v = v_init;
    for (int t = 0; t < num_iters; ++t) {
        float* st = state_buf + t * 40;
        if (t > 0) {
            const float rs = sk_fast_inv(sk4_row_sum(v) + sk_eps);
            v = v * rs;
            st[e] = v * rs;
            if (c == 0) st[32 + r] = rs;
        }
        const float cs = sk_fast_inv(sk4_col_sum(v) + sk_eps);
        v = v * cs;
        st[16 + e] = v * cs;
        if (r == 0) st[36 + c] = cs;
    }
    float g = g_in;
    for (int t = num_iters - 1; t >= 0; --t) {
        const float* st = state_buf + t * 40;
        g = g * st[36 + c] - sk4_col_sum(g * st[16 + e]);
        if (t > 0) {
            g = g * st[32 + r] - sk4_row_sum(g * st[e]);
        }
    }
    return soft * (g - sk4_row_sum(g * soft));
}

// ============================================================================
// Zero-Sync Fused Forward (3 direct kernels on one stream, zero plan overhead):
//   F1: mhc_pre_fwd_proj_partial_kernel  -> partial_proj[Splits,M,24], partial_sq[Splits,M]
//   F2: mhc_pre_fwd_finish_sinkhorn_kernel -> fuses finish_split + sinkhorn_fwd in registers!
//   F3: mhc_pre_fwd_agg_kernel           -> 4-packet prefetch HBM-SOL h_aggregate_fwd
// ============================================================================
template<int Splits, bool Aligned, bool FixedK>
__global__ __launch_bounds__(256) void mhc_pre_fwd_proj_partial_kernel(
    const __hip_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ partial_proj,
    float* __restrict__ partial_sq,
    int rows, int reduction)
{
#if defined(__gfx936__) || defined(__gfx938__)
    const int K = FixedK ? 16384 : reduction;
    constexpr int N = kOutputs;
    constexpr int TileM = 64, TileK = 64;
    constexpr int XWords = kFwdXWordsPerRow, WStride = kFwdWStride;

    extern __shared__ float stage[];
    auto* x_tile = reinterpret_cast<uint32_t*>(stage);
    float* w_tile = stage + TileM * XWords;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int x_lane = tid ^ ((((tid >> 2) ^ (tid >> 4)) & 1) * 20);
    const int w_lane = tid ^ ((((tid >> 3) ^ (tid >> 4)) & 1) * 24);
    const int m0 = blockIdx.x * TileM;

    constexpr int FixedTiles = 16384 / (Splits * TileK);
    const int tiles = K / TileK;
    const int first_tile = FixedK ? int(blockIdx.y) * FixedTiles : tiles * int(blockIdx.y) / Splits;
    const int tile_count = FixedK ? FixedTiles : tiles * (int(blockIdx.y) + 1) / Splits - first_tile;
    const int k0 = first_tile * TileK;
    const int wn = w_lane / 16;
    const int wk = 4 * (w_lane % 16);

    struct Panel {
        uint4 activation[2];
        float4 weight[2];
    };

    auto load = [&](int k) {
        Panel p{};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = m0 + x_lane / 8 + i * 32;
            if (Aligned || row < rows) {
                const auto* src = x + size_t(row) * K + k + 8 * (x_lane % 8);
                if (Aligned || (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                    p.activation[i] = *reinterpret_cast<const uint4*>(src);
                } else {
                    __hip_bfloat16 values[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) values[j] = src[j];
                    __builtin_memcpy(&p.activation[i], values, sizeof(uint4));
                }
            }
            const int n = wn + i * 16;
            if (n < N) {
                const float* src = weight + size_t(n) * K + k + wk;
                if (Aligned || (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                    p.weight[i] = *reinterpret_cast<const float4*>(src);
                } else {
                    p.weight[i] = make_float4(src[0], src[1], src[2], src[3]);
                }
            }
        }
        return p;
    };

    float rms[2][2]{};
    auto publish = [&](const Panel& p) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 bits = p.activation[i];
            auto* row = x_tile + (x_lane / 8 + i * 32) * XWords + 4 * (x_lane % 8);
            auto* pairs = reinterpret_cast<uint2*>(row);
            pairs[0] = make_uint2(bits.x, bits.y);
            pairs[1] = make_uint2(bits.z, bits.w);
            const unsigned ws[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float a = __uint_as_float(ws[2 * j] << 16);
                const float b = __uint_as_float(ws[2 * j] & 0xffff0000u);
                const float c = __uint_as_float(ws[2 * j + 1] << 16);
                const float d = __uint_as_float(ws[2 * j + 1] & 0xffff0000u);
                rms[i][j] = fmaf(a, a, fmaf(b, b, fmaf(c, c, fmaf(d, d, rms[i][j]))));
            }
            float* w = w_tile + (wn + i * 16) * WStride + wk;
            const auto v = p.weight[i];
            auto* at = reinterpret_cast<float2*>(w);
            at[0] = make_float2(v.x, v.y);
            at[1] = make_float2(v.z, v.w);
        }
    };

    using A = DUFragment<matrix_a, 16, 16, 8, float, row_major>;
    using B = DUFragment<matrix_b, 16, 16, 8, float, col_major>;
    DUFragment<accumulator, 16, 16, 8, float> accum[2];
    du_fill_fragment(accum[0], 0.0f);
    du_fill_fragment(accum[1], 0.0f);

    if (tile_count > 0) {
        publish(load(k0));
#pragma unroll 1
        for (int tile = 0; tile < tile_count; ++tile) {
            __syncthreads();
            const bool more = tile + 1 < tile_count;
            Panel next{};
            if (more) next = load(k0 + (tile + 1) * TileK);
#pragma unroll
            for (int f = 0; f < TileK / 8; ++f) {
                A a;
                const uint32_t packed = x_tile[(wave * 16 + (lane & 15)) * XWords + f * 4 + (lane >> 4)];
                a.x[0] = __uint_as_float(packed << 16);
                a.x[1] = __uint_as_float(packed & 0xffff0000u);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    B b;
                    du_load_matrix_sync(b, w_tile + nt * 16 * WStride + f * 8, WStride);
                    du_mma_sync(accum[nt], a, b, accum[nt]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            if (more) publish(next);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int mask : {16, 2, 1}) {
            rms[i][0] += __shfl_xor(rms[i][0], mask, 64);
            rms[i][1] += __shfl_xor(rms[i][1], mask, 64);
        }
        if ((x_lane & 7) == 0) stage[x_lane / 8 + i * 32] = rms[i][0] + rms[i][1];
    }
    __syncthreads();

    const int tile_row = wave * 16 + (lane & 15);
    const int row = m0 + tile_row;
    if constexpr (!Aligned) {
        if (row >= rows) return;
    }
    const size_t output_row = size_t(blockIdx.y) * rows + row;
    if (lane < 16) partial_sq[output_row] = stage[tile_row];
#pragma unroll
    for (int n_tile = 0; n_tile < 2; ++n_tile) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int column = n_tile * 16 + (lane >> 4) + 4 * c;
            if (column < N) partial_proj[output_row * N + column] = accum[n_tile].x[c];
        }
    }
#endif
}

// Fuses proj_rms_ch_finish_split + sinkhorn_fwd into ONE ~10us kernel!
// 256 threads = 16 subgroups of 16 lanes (each subgroup owns 1 row + its 4x4 Sinkhorn matrix).
template<int Splits>
__global__ __launch_bounds__(256) void mhc_pre_fwd_finish_sinkhorn_kernel(
    const float* __restrict__ partial_proj,
    const float* __restrict__ partial_sq,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ alpha_post,
    const float* __restrict__ alpha_res,
    const float* __restrict__ bias,
    float* __restrict__ proj_out,
    float* __restrict__ r_out,
    float* __restrict__ h_pre_out,
    float* __restrict__ h_post_out,
    float* __restrict__ h_res_out,
    float* __restrict__ m_init_out,
    int M, int K, int num_iters,
    float eps, float compute_h_eps, float sinkhorn_eps)
{
    const int tid = threadIdx.x;
    const int sub_r = tid >> 4;  // 0..15 (uniform within each 16-lane subgroup)
    const int e = tid & 15;      // 0..15 (4x4 element index)
    const int row = blockIdx.x * 16 + sub_r;
    if (row >= M) return;

    float sq = 0.0f;
    if (e == 0) {
#pragma unroll
        for (int p = 0; p < Splits; ++p) {
            sq += partial_sq[size_t(p) * M + row];
        }
    }
    const int lane = tid & 63;
    sq = __shfl(sq, lane & ~15, 64);
    const float r_val = sqrtf(sq / float(K));
    const float inv_r = 1.0f / (r_val + eps);
    if (e == 0) {
        r_out[row] = r_val;
    }

    // Reduce columns 0..7 (h_pre, h_post) on lanes 0..7.
    if (e < 8) {
        float px = 0.0f;
#pragma unroll
        for (int p = 0; p < Splits; ++p) {
            px += partial_proj[(size_t(p) * M + row) * kOutputs + e];
        }
        proj_out[size_t(row) * kOutputs + e] = px;
        if (e < 4) {
            const float h = px * alpha_pre[0] * inv_r + bias[e];
            h_pre_out[size_t(row) * kStreams + e] = sigmoid_f32(h) + compute_h_eps;
        } else {
            const float h = px * alpha_post[0] * inv_r + bias[e];
            h_post_out[size_t(row) * kStreams + (e - 4)] = 2.0f * sigmoid_f32(h);
        }
    }

    // Reduce columns 8..23 (h_res logits) on all 16 lanes and run Sinkhorn 4x4 in registers!
    float px_res = 0.0f;
#pragma unroll
    for (int p = 0; p < Splits; ++p) {
        px_res += partial_proj[(size_t(p) * M + row) * kOutputs + 8 + e];
    }
    proj_out[size_t(row) * kOutputs + 8 + e] = px_res;
    const float logit = px_res * alpha_res[0] * inv_r + bias[8 + e];
    float m_init_v = 0.0f, h_res_v = 0.0f;
    sk4_forward_lane(logit, num_iters, sinkhorn_eps, m_init_v, h_res_v);
    m_init_out[size_t(row) * 16 + e] = m_init_v;
    h_res_out[size_t(row) * 16 + e] = h_res_v;
}

// Direct HBM-SOL 4-stream aggregation (4 waves x 64 lanes x 8 BF16s = 512 cols/CTA, 4 rows/CTA).
template<bool SWAP_GRID>
__global__ __launch_bounds__(256) void mhc_pre_fwd_agg_kernel(
    const __hip_bfloat16* __restrict__ x,
    const float* __restrict__ h_pre,
    __hip_bfloat16* __restrict__ agg_out,
    int rows, int channels)
{
    const int row = (SWAP_GRID ? blockIdx.x : blockIdx.y) * 4 + (threadIdx.x >> 6);
    const int col = ((SWAP_GRID ? blockIdx.y : blockIdx.x) * 64 + (threadIdx.x & 63)) * 8;
    if (row >= rows || col >= channels) return;

    const Floats4 w = *reinterpret_cast<const Floats4*>(h_pre + size_t(row) * kStreams);
    const __hip_bfloat16* base = x + size_t(row) * kStreams * channels + col;

    Words4 pk[4];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        pk[s] = *reinterpret_cast<const Words4*>(base + size_t(s) * channels);
    }
    asm volatile("" :: "v"(pk[0]), "v"(pk[1]), "v"(pk[2]), "v"(pk[3]));

    float acc[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[2 * i + 0] = w[0] * __uint_as_float(pk[0][i] << 16);
        acc[2 * i + 1] = w[0] * __uint_as_float(pk[0][i] & 0xffff0000u);
    }
#pragma unroll
    for (int s = 1; s < kStreams; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i + 0] = fmaf(w[s], __uint_as_float(pk[s][i] << 16), acc[2 * i + 0]);
            acc[2 * i + 1] = fmaf(w[s], __uint_as_float(pk[s][i] & 0xffff0000u), acc[2 * i + 1]);
        }
    }
    store_bf16_x8(agg_out + size_t(row) * channels + col, acc);
}

// ============================================================================
// Zero-Sync Split-Packed Fused Backward (B-SplitPacked):
//   B1: mhc_pre_bwd_prep_kernel            (162us @ 4K: grad_h_pre + sinkhorn_bwd + compute_h_bwd)
//   B2: mhc_bwd_grad_w_compact_kernel      (183us @ 4K: 3 waves/SIMD ds_read_b64 + ds_read2_b32)
//   B3: mhc_bwd_finish_and_pack_kernel     ( 12us @ 4K: reduces grad_w_partials + packs W for B5)
//   B4: mhc_bwd_finish_scalars_kernel      ( 10us @ 4K: 27-block deterministic tree reduction)
//   B5: mhc_bwd_grad_x_packed_accum_kernel (~430us @ 4K: 128T, 3 waves/SIMD, ZERO X-LDS, 16B Words4
//                                           pipelined in-place dx_accum + h_pre*grad_agg + radial*X)
// ============================================================================
__global__ __launch_bounds__(256) void mhc_pre_bwd_prep_kernel(
    const __hip_bfloat16* __restrict__ grad_agg,
    const float* __restrict__ grad_h_post,
    const float* __restrict__ grad_h_res,
    const __hip_bfloat16* __restrict__ x,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ alpha_post,
    const float* __restrict__ alpha_res,
    const float* __restrict__ h_pre,
    const float* __restrict__ h_post,
    const float* __restrict__ m_init,
    const float* __restrict__ proj,
    const float* __restrict__ r,
    float* __restrict__ score_grad_out,  // [M, 24]
    float* __restrict__ radial_out,      // [M]
    float* __restrict__ row_bias_out,    // [M, 24]
    float* __restrict__ row_alpha_out,   // [M, 3]
    int M, int C, int num_iters,
    float eps, float compute_h_eps, float sinkhorn_eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int K = kStreams * C;

    // 1) Compute grad_h_pre[row, 0..3] = sum_c X[row, s, c] * grad_agg[row, c]
    float acc[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __hip_bfloat16* ga_row = grad_agg + size_t(row) * C;
    const __hip_bfloat16* x_row = x + size_t(row) * K;
    for (int c = tid * 8; c < C; c += 256 * 8) {
        const Words4 garaw = *reinterpret_cast<const Words4*>(ga_row + c);
        float gav[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            gav[2 * w + 0] = __uint_as_float(garaw[w] << 16);
            gav[2 * w + 1] = __uint_as_float(garaw[w] & 0xffff0000u);
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const Words4 xraw = *reinterpret_cast<const Words4*>(x_row + size_t(s) * C + c);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                acc[s] = fmaf(__uint_as_float(xraw[w] << 16), gav[2 * w + 0], acc[s]);
                acc[s] = fmaf(__uint_as_float(xraw[w] & 0xffff0000u), gav[2 * w + 1], acc[s]);
            }
        }
    }

    extern __shared__ float smem[];
    float* wave_ghp = smem;       // [16]
    float* sk_state = smem + 16;  // [num_iters * 40]
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float v = acc[s];
        v += __shfl_down(v, 32, 64);
        v += __shfl_down(v, 16, 64);
        v += __shfl_down(v, 8, 64);
        v += __shfl_down(v, 4, 64);
        v += __shfl_down(v, 2, 64);
        v += __shfl_down(v, 1, 64);
        if (lane == 0) wave_ghp[wave * 4 + s] = v;
    }
    __syncthreads();

    // 2) Wave 0 lanes 0..15 run Sinkhorn backward, then lanes 0..23 run compute_h backward!
    if (wave == 0) {
        float g_res_logit = 0.0f;
        if (lane < 16) {
            const float v0 = m_init[size_t(row) * 16 + lane];
            const float g0 = grad_h_res[size_t(row) * 16 + lane];
            g_res_logit = sk4_backward_lds(v0, g0, lane, num_iters, sinkhorn_eps, sk_state);
        }
        float ghp_s = 0.0f;
        if (lane < 4) {
            ghp_s = (wave_ghp[0 * 4 + lane] + wave_ghp[1 * 4 + lane]) +
                    (wave_ghp[2 * 4 + lane] + wave_ghp[3 * 4 + lane]);
        }
        const float g_res_shifted = __shfl(g_res_logit, lane >= 8 ? (lane - 8) : 0, 64);

        const float rv = r[row];
        const float rpr = 1.0f / (rv + eps);
        const float ap = alpha_pre[0];
        const float apo = alpha_post[0];
        const float ar = alpha_res[0];

        float dh = 0.0f;
        float alpha = 0.0f;
        float pv = 0.0f;
        if (lane < kOutputs) {
            if (lane < 4) {
                const float sig = h_pre[size_t(row) * 4 + lane] - compute_h_eps;
                dh = ghp_s * sig * (1.0f - sig);
                alpha = ap;
            } else if (lane < 8) {
                const int j = lane - 4;
                const float sig = h_post[size_t(row) * 4 + j] * 0.5f;
                dh = grad_h_post[size_t(row) * 4 + j] * 2.0f * sig * (1.0f - sig);
                alpha = apo;
            } else {
                dh = g_res_shifted;
                alpha = ar;
            }
            pv = proj[size_t(row) * kOutputs + lane];
            score_grad_out[size_t(row) * kOutputs + lane] = dh * alpha * rpr;
            row_bias_out[size_t(row) * kOutputs + lane] = dh;
        }
        float gr_sum = (lane < kOutputs) ? (dh * alpha * pv) : 0.0f;
        gr_sum += __shfl_down(gr_sum, 32, 64);
        gr_sum += __shfl_down(gr_sum, 16, 64);
        gr_sum += __shfl_down(gr_sum, 8, 64);
        gr_sum += __shfl_down(gr_sum, 4, 64);
        gr_sum += __shfl_down(gr_sum, 2, 64);
        gr_sum += __shfl_down(gr_sum, 1, 64);
        if (lane == 0) {
            radial_out[row] = rv > 0.0f ? (-gr_sum * rpr * rpr) / (float(K) * rv) : 0.0f;
        }

        const float da_term = (lane < kOutputs) ? (dh * pv * rpr) : 0.0f;
        float da_pre = (lane < 4) ? da_term : 0.0f;
        float da_post = (lane >= 4 && lane < 8) ? da_term : 0.0f;
        float da_res = (lane >= 8 && lane < 24) ? da_term : 0.0f;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            da_pre += __shfl_down(da_pre, off, 64);
            da_post += __shfl_down(da_post, off, 64);
            da_res += __shfl_down(da_res, off, 64);
        }
        if (lane == 0) {
            row_alpha_out[size_t(row) * 3 + 0] = da_pre;
            row_alpha_out[size_t(row) * 3 + 1] = da_post;
            row_alpha_out[size_t(row) * 3 + 2] = da_res;
        }
    }
}

// B2: High-occupancy (3 waves/SIMD, vgpr~82) split grad_w kernel (port of proj_rms_ch_grad_w_compact).
constexpr size_t kGradWCompactLdsBytes =
    2 * 32 * 42 * sizeof(float) + 2 * 4 * 32 * 16 * sizeof(uint16_t);

template<bool FixedK, bool PAD_ROWS>
__global__ __launch_bounds__(256) void mhc_bwd_grad_w_compact_kernel(
    const __hip_bfloat16* __restrict__ x,
    const float* __restrict__ score_grad,
    float* __restrict__ grad_w_partials,
    int split_rows, int rows, int reduction_size)
{
#if defined(__gfx936__) || defined(__gfx938__)
    const int K = FixedK ? 16384 : reduction_size;
    constexpr int N = kOutputs;
    constexpr int MStep = 32, AStride = 42;
    constexpr int Scores = 32 * AStride, Activations = MStep * 16;
    struct Panel {
        Floats4 score;
        Words4 x;
    };

    extern __shared__ float lds[];
    auto* values = reinterpret_cast<uint16_t*>(lds + 2 * Scores);
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int col_block = blockIdx.x * 64 + wave * 16;
    const int row_begin = blockIdx.y * split_rows;
    const int score_lane = tid ^ ((((tid >> 2) ^ (tid >> 5)) & 1) * 36);
    const int score_row = score_lane / 8, score_col = 4 * (score_lane % 8);
    const int x_row = lane >> 1, x_col = 8 * (lane & 1);
    const int steps = split_rows / MStep;

    DUFragment<accumulator, 16, 16, 8, float> acc[2][4];
#pragma unroll
    for (auto& out : acc)
#pragma unroll
        for (auto& a : out) du_fill_fragment(a, 0.0f);

    const auto load = [&](int step, Panel& p) {
        p.score = {0.f, 0.f, 0.f, 0.f};
        const int first = row_begin + step * MStep;
        if (score_col < N) {
            const float* gp = score_grad + size_t(first + score_row) * N + score_col;
            asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(p.score) : "v"(gp) : "memory");
        }
        const auto* input = x + size_t(first + x_row) * K + col_block + x_col;
        asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(p.x) : "v"(input) : "memory");
    };
    const auto publish = [&](int slot, const Panel& p) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            lds[slot * Scores + (score_col + i) * AStride + score_row] = p.score[i];
        uint16_t* dst = values + (slot * 4 + wave) * Activations + x_row * 16 + x_col;
        *reinterpret_cast<Words4*>(dst) = p.x;
    };
    auto update = [&](int slot) {
        const float* a = lds + slot * Scores + (lane & 15) * AStride + 2 * (lane >> 4);
        const uint16_t* b = values + (slot * 4 + wave) * Activations + 2 * (lane >> 4) * 16 + (lane & 14);
        const unsigned a_addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(a));
        const unsigned b_addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(b));
        const int shift = (lane & 1) * 16;
        const auto pair = [&](auto first) {
            constexpr int i = decltype(first)::value;
            Words2 a0, a1, a2, a3, b0, b1;
            asm volatile(
                "ds_read_b64 %0, %6 offset:%c8\n\t"
                "ds_read_b64 %1, %6 offset:%c9\n\t"
                "ds_read_b64 %2, %6 offset:%c10\n\t"
                "ds_read_b64 %3, %6 offset:%c11\n\t"
                "ds_read2_b32 %4, %7 offset0:%c12 offset1:%c13\n\t"
                "ds_read2_b32 %5, %7 offset0:%c14 offset1:%c15\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(a0), "=&v"(a1), "=&v"(a2), "=&v"(a3), "=&v"(b0), "=&v"(b1)
                : "v"(a_addr), "v"(b_addr), "i"(i * 32), "i"((i + 1) * 32),
                  "i"(16 * AStride * 4 + i * 32), "i"(16 * AStride * 4 + (i + 1) * 32),
                  "i"(i * 64), "i"(i * 64 + 8), "i"((i + 1) * 64), "i"((i + 1) * 64 + 8)
                : "memory");
            DUFragment<matrix_a, 16, 16, 8, float, row_major> a_frag[2][2];
            DUFragment<matrix_b, 16, 16, 8, float, col_major> b_frag[2];
            __builtin_memcpy(a_frag[0][0].x, &a0, sizeof(a0));
            __builtin_memcpy(a_frag[0][1].x, &a1, sizeof(a1));
            __builtin_memcpy(a_frag[1][0].x, &a2, sizeof(a2));
            __builtin_memcpy(a_frag[1][1].x, &a3, sizeof(a3));
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                b_frag[0].x[e] = __uint_as_float((b0[e] >> shift) << 16);
                b_frag[1].x[e] = __uint_as_float((b1[e] >> shift) << 16);
            }
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                du_mma_sync(acc[tile][i], a_frag[tile][0], b_frag[0], acc[tile][i]);
                du_mma_sync(acc[tile][i + 1], a_frag[tile][1], b_frag[1], acc[tile][i + 1]);
            }
        };
        pair(std::integral_constant<int, 0>{});
        pair(std::integral_constant<int, 2>{});
    };

    const auto read_checked_panel = [&](int step) {
        const int first = row_begin + step * MStep;
        Panel panel{};
        if (score_col < N && first + score_row < rows) {
            panel.score = *reinterpret_cast<const Floats4*>(score_grad + size_t(first + score_row) * N + score_col);
        }
        if (first + x_row < rows) {
            panel.x = *reinterpret_cast<const Words4*>(x + size_t(first + x_row) * K + col_block + x_col);
        }
        return panel;
    };

#if defined(__gfx938__)
    if ((!PAD_ROWS || row_begin <= rows - split_rows) && (PAD_ROWS || steps % 2 != 0)) {
        const auto read_panel = [&](int step) {
            Panel panel{};
            const int first = row_begin + step * MStep;
            if (score_col < N) {
                panel.score = *reinterpret_cast<const Floats4*>(score_grad + size_t(first + score_row) * N + score_col);
            }
            panel.x = *reinterpret_cast<const Words4*>(x + size_t(first + x_row) * K + col_block + x_col);
            return panel;
        };
        if (steps > 0) {
            publish(0, read_panel(0));
            __syncthreads();
            for (int step = 1; step < steps; ++step) {
                const Panel next = read_panel(step);
                update((step - 1) & 1);
                publish(step & 1, next);
                __syncthreads();
            }
            update((steps - 1) & 1);
        }
    } else
#endif
    if (!PAD_ROWS && steps > 0 && steps % 2 == 0) {
        Panel first{}, near{}, far{};
        load(0, first);
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(first.score), "+v"(first.x) :: "memory");
        publish(0, first);
        __syncthreads();
        if (steps > 1) load(1, near);
        if (steps > 2) load(2, far);
        int step = 0;
#pragma unroll 1
        for (; step + 2 < steps; step += 2) {
            asm volatile("s_waitcnt vmcnt(2)" : "+v"(near.score), "+v"(near.x)
                         : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0]) : "memory");
            publish((step + 1) & 1, near);
            if (step + 3 < steps) load(step + 3, near);
            update(step & 1);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            if (step + 3 < steps) {
                asm volatile("s_waitcnt vmcnt(2)" : "+v"(far.score), "+v"(far.x)
                             : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0]) : "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(far.score), "+v"(far.x)
                             : "v"(acc[0][0].x[0]), "v"(acc[1][0].x[0]) : "memory");
            }
            publish((step + 2) & 1, far);
            if (step + 4 < steps) load(step + 4, far);
            update((step + 1) & 1);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
        }
        if (step + 1 < steps) {
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(near.score), "+v"(near.x) :: "memory");
            publish((step + 1) & 1, near);
            update(step & 1);
            __syncthreads();
            ++step;
        }
        update(step & 1);
    } else {
        for (int step = 0; step < steps; ++step) {
            publish(0, read_checked_panel(step));
            __syncthreads();
            update(0);
            __syncthreads();
        }
    }

    grad_w_partials += size_t(blockIdx.y) * N * K;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int n = tile * 16 + (lane & 15);
        if (n < N) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) v += acc[tile][k].x[e];
                const int col = col_block + (lane >> 4) + 4 * e;
                grad_w_partials[size_t(n) * K + col] = v;
            }
        }
    }
#endif
}

// B3: Fused grad_w split reduction + optional W permutation pack.
template<int Splits>
__global__ __launch_bounds__(256) void mhc_bwd_finish_and_pack_kernel(
    const float* __restrict__ grad_w_partials,
    const float* __restrict__ weight,
    float* __restrict__ grad_w_out,
    float* __restrict__ packed_w,
    int K)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned NK = unsigned(kOutputs) * unsigned(K);
    if (t < NK) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < Splits; ++s) {
            sum += grad_w_partials[size_t(s) * NK + t];
        }
        grad_w_out[t] = sum;
    }
    const unsigned i = t * 4;
    if (packed_w != nullptr && i < NK) {
        const int tile = int(t / 64);
        const int lane = int(t & 63);
        const int k_tiles = K / 32;
        float4 p{};
        float* dst = &p.x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int n_idx = (tile / k_tiles) * 8 + 2 * (lane >> 4) + (e & 1);
            const int physical = (lane & 15) + 16 * (e / 2);
#if defined(__gfx938__)
            const int permuted = (physical & 3) + 8 * ((physical >> 2) & 3) + 4 * (physical >> 4);
#else
            const int permuted = 8 * (physical & 3) + ((physical >> 2) & 3) + 4 * (physical >> 4);
#endif
            dst[e] = weight[size_t(n_idx) * K + (tile % k_tiles) * 32 + permuted];
        }
        *reinterpret_cast<float4*>(packed_w + i) = p;
    }
}

// B4: Parallel deterministic tree reduction of row_bias[M, 24] and row_alpha[M, 3].
__global__ __launch_bounds__(256) void mhc_bwd_finish_scalars_kernel(
    const float* __restrict__ row_bias,
    const float* __restrict__ row_alpha,
    float* __restrict__ grad_alpha_out,
    float* __restrict__ grad_bias_out,
    int M)
{
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    float sum = 0.0f;
    if (c < kOutputs) {
        for (int m = tid; m < M; m += 256) {
            sum += row_bias[size_t(m) * kOutputs + c];
        }
    } else {
        const int g = c - kOutputs;
        for (int m = tid; m < M; m += 256) {
            sum += row_alpha[size_t(m) * 3 + g];
        }
    }
    sum += __shfl_down(sum, 32, 64);
    sum += __shfl_down(sum, 16, 64);
    sum += __shfl_down(sum, 8, 64);
    sum += __shfl_down(sum, 4, 64);
    sum += __shfl_down(sum, 2, 64);
    sum += __shfl_down(sum, 1, 64);
    __shared__ float wsum[4];
    if (lane == 0) wsum[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        const float total = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
        if (c < kOutputs) grad_bias_out[c] = total;
        else grad_alpha_out[c - kOutputs] = total;
    }
}

// B5-Fast (for C % 512 == 0): 100% contiguous 1024B/wave single-row streaming!
// Eliminates power-of-2 32KB intra-wave DRAM channel/L2 bank camping at C=4096
// (where 16-row strided waves dropped to 372 GB/s vs 1.28 TB/s contiguous SOL).
//   - Block: 256 threads (4 waves), Tile: 16 rows x 512 contiguous cols (same stream!)
//   - Phase 1: FP32 16x16x8 MFMA (score_grad[16,24] @ weight[24,512]) directly from L2
//              with coalesced 64B weight reads (zero pack_w needed!).
//   - Phase 2: Two 8-row half-sweeps through 16.5 KB gx_lds[8][516] (total LDS 18.3 KB
//              -> 3 CTAs/CU = 12 waves/CU!), where every wave's 64 lanes issue
//              100% contiguous 1024-byte (16 full cache lines) reads/writes on ONE row!
template<int FixedC, bool HAS_DX_ACCUM, bool PAD_ROWS>
__global__ __launch_bounds__(256) void mhc_bwd_grad_x_row_stream_kernel(
    const float* __restrict__ score_grad,
    const float* __restrict__ radial,
    const float* __restrict__ h_pre,
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ grad_agg,
    const float* __restrict__ weight,
    const __hip_bfloat16* __restrict__ dx_accum_in,
    __hip_bfloat16* __restrict__ dx_out,
    int rows, int runtime_C)
{
#if defined(__gfx936__) || defined(__gfx938__)
    const int C = FixedC ? FixedC : runtime_C;
    const int K = kStreams * C;
    constexpr int N = kOutputs;
    constexpr int SG_STRIDE = 26;    // 24 + 2 pad -> 8B aligned
    constexpr int GX_STRIDE = 516;   // 512 + 4 pad -> 0 bank conflicts on scatter

    __shared__ __align__(16) float sg_lds[16 * SG_STRIDE];
    __shared__ __align__(16) float rad_s[16];
    __shared__ __align__(16) float hp_s[16];
    __shared__ __align__(16) float gx_lds[8 * GX_STRIDE];

    const int tid = threadIdx.x;
    const int wave = tid >> 6;  // 0..3
    const int lane = tid & 63;  // 0..63
    const int col0 = blockIdx.x * 512;
    const int row0 = blockIdx.y * 16;
    const int stream_id = col0 / C;
    const int col_c0 = col0 - stream_id * C;

    // Load score_grad[16, 24] (384 floats across 256 threads) + radial[16] + h_pre[16].
    for (int u = tid; u < 16 * N; u += 256) {
        const int r_loc = u / N;
        const int c_loc = u - r_loc * N;
        const int r_glob = row0 + r_loc;
        sg_lds[r_loc * SG_STRIDE + c_loc] =
            (!PAD_ROWS || r_glob < rows) ? score_grad[size_t(r_glob) * N + c_loc] : 0.0f;
    }
    if (tid < 16) {
        const int r_glob = row0 + tid;
        rad_s[tid] = (!PAD_ROWS || r_glob < rows) ? radial[r_glob] : 0.0f;
    } else if (tid < 32) {
        const int r_loc = tid - 16;
        const int r_glob = row0 + r_loc;
        hp_s[r_loc] = (!PAD_ROWS || r_glob < rows) ? h_pre[size_t(r_glob) * kStreams + stream_id] : 0.0f;
    }
    __syncthreads();

    // Phase 1: Each wave owns 128 contiguous columns (8 tiles of 16 cols).
    // 16 consecutive lanes read 64B contiguous FP32 weight rows directly from L2!
    DUFragment<accumulator, 16, 16, 8, float> acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) du_fill_fragment(acc[t], 0.0f);

    const int r_a = lane & 15;
    const int k_a = (lane >> 4) << 1;
    const int col_wave = col0 + wave * 128 + r_a;

#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int n0 = p * 8 + k_a;
        const float2 sg2 = *reinterpret_cast<const float2*>(&sg_lds[r_a * SG_STRIDE + n0]);
        DUFragment<matrix_a, 16, 16, 8, float, row_major> af;
        af.x[0] = sg2.x;
        af.x[1] = sg2.y;
        const float* w_row0 = weight + size_t(n0) * K + col_wave;
        const float* w_row1 = weight + size_t(n0 + 1) * K + col_wave;
        DUFragment<matrix_b, 16, 16, 8, float, row_major> bf_cur;
        bf_cur.x[0] = w_row0[0];
        bf_cur.x[1] = w_row1[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            DUFragment<matrix_b, 16, 16, 8, float, row_major> bf_nxt;
            if (t + 1 < 8) {
                bf_nxt.x[0] = w_row0[(t + 1) * 16];
                bf_nxt.x[1] = w_row1[(t + 1) * 16];
            }
            du_mma_sync(acc[t], af, bf_cur, acc[t]);
            bf_cur = bf_nxt;
        }
    }

    // Phase 2: Two 8-row sweeps through gx_lds[8][516].
    // Each wave streams 2 rows (each 1024B = 64 lanes x 16B CONTIGUOUS on ONE row!).
    const int sc_col_base = wave * 128 + (lane >> 4);
    const int col_ld = col0 + lane * 8;
    const int col_c_ld = col_c0 + lane * 8;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) __syncthreads();
        const int r_half = r_a - half * 8;
        if (r_half >= 0 && r_half < 8) {
            float* dst_row = &gx_lds[r_half * GX_STRIDE + sc_col_base];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dst_row[t * 16 + 4 * e] = acc[t].x[e];
                }
            }
        }
        __syncthreads();

        // Issue all 6 contiguous 1024B/wave loads for BOTH rows (r0, r1) upfront so
        // 2-row memory-level parallelism fully saturates HBM (29.70ms vs 30.76ms at 64K!).
        const int r_loc0 = half * 8 + wave * 2;
        const int r_loc1 = r_loc0 + 1;
        const int r_glob0 = row0 + r_loc0;
        const int r_glob1 = row0 + r_loc1;

        Words4 x0{}, ga0{}, dx0{};
        Words4 x1{}, ga1{}, dx1{};
        if (!PAD_ROWS || r_glob0 < rows) {
            x0 = *reinterpret_cast<const Words4*>(x + size_t(r_glob0) * K + col_ld);
            ga0 = *reinterpret_cast<const Words4*>(grad_agg + size_t(r_glob0) * C + col_c_ld);
            if constexpr (HAS_DX_ACCUM) {
                dx0 = *reinterpret_cast<const Words4*>(dx_accum_in + size_t(r_glob0) * K + col_ld);
            }
        }
        if (!PAD_ROWS || r_glob1 < rows) {
            x1 = *reinterpret_cast<const Words4*>(x + size_t(r_glob1) * K + col_ld);
            ga1 = *reinterpret_cast<const Words4*>(grad_agg + size_t(r_glob1) * C + col_c_ld);
            if constexpr (HAS_DX_ACCUM) {
                dx1 = *reinterpret_cast<const Words4*>(dx_accum_in + size_t(r_glob1) * K + col_ld);
            }
        }

        auto finish_row = [&](int r_local_in_half, int r_local, int r_global,
                              const Words4& xr, const Words4& gar, const Words4& dxr) {
            if (PAD_ROWS && r_global >= rows) return;
            const float rad_v = rad_s[r_local];
            const float hp_v = hp_s[r_local];
            const float4* gxp = reinterpret_cast<const float4*>(&gx_lds[r_local_in_half * GX_STRIDE + lane * 8]);
            const float4 g0 = gxp[0];
            const float4 g1 = gxp[1];
            const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            float res[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned xw = xr[e >> 1];
                const unsigned gw = gar[e >> 1];
                const float xv = (e & 1) ? __uint_as_float(xw & 0xffff0000u) : __uint_as_float(xw << 16);
                const float gav = (e & 1) ? __uint_as_float(gw & 0xffff0000u) : __uint_as_float(gw << 16);
                float base = gv[e];
                if constexpr (HAS_DX_ACCUM) {
                    const unsigned dw = dxr[e >> 1];
                    const float dv = (e & 1) ? __uint_as_float(dw & 0xffff0000u) : __uint_as_float(dw << 16);
                    base += dv;
                }
                res[e] = fmaf(rad_v, xv, fmaf(hp_v, gav, base));
            }
            store_bf16_x8(dx_out + size_t(r_global) * K + col_ld, res);
        };

        finish_row(wave * 2 + 0, r_loc0, r_glob0, x0, ga0, dx0);
        finish_row(wave * 2 + 1, r_loc1, r_glob1, x1, ga1, dx1);
    }
#endif
}

// B5-Fallback (for C % 512 != 0): High-occupancy 128T packed grad_x + dx_accum!
template<int FixedC, int Rows, bool HAS_DX_ACCUM, bool PAD_ROWS>
__global__ __launch_bounds__(128) void mhc_bwd_grad_x_packed_accum_kernel(
    const float* __restrict__ score_grad,
    const float* __restrict__ radial,
    const float* __restrict__ h_pre,
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ grad_agg,
    const float* __restrict__ packed_w,
    const __hip_bfloat16* __restrict__ dx_accum_in,
    __hip_bfloat16* __restrict__ dx_out,
    int row_offset, int rows, int runtime_C)
{
#if defined(__gfx936__) || defined(__gfx938__)
    const int C = FixedC ? FixedC : runtime_C;
    const int K = kStreams * C;
    constexpr int N = kOutputs;
    constexpr int Channels = 64, Panel = 8, Panels = 3, RowPanels = Rows / 16;
    using Pair = Floats2;
    using Quad = Floats4;
    using SharedPair = Pair __attribute__((address_space(3)));

    __shared__ __align__(16) float score_tile[2][Rows * Panel];
    __shared__ __align__(16) float rad_s[Rows];
    __shared__ __align__(16) float hp_s[Rows];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int row0 = row_offset + blockIdx.y * Rows;
    const int col0 = blockIdx.x * Channels;
    // Since C % 64 == 0, all 64 columns in [col0, col0+63] belong to ONE stream!
    const int stream_id = col0 / C;
    const int col = col0 + 32 * wave + 8 * (lane & 3);
    const int col_c = (col0 - stream_id * C) + 32 * wave + 8 * (lane & 3);

    // Preload radial[row0..row0+Rows-1] and h_pre[row0..row0+Rows-1, stream_id] into LDS
    // once per CTA (piggybacks on the first __syncthreads() -> zero extra barriers & zero
    // scalar VMEM ops inside the hot epilogue loop!).
    if (wave == 0 && lane < Rows) {
        const int r = row0 + lane;
        rad_s[lane] = (!PAD_ROWS || r < rows) ? radial[r] : 0.0f;
    } else if (wave == 1 && lane < Rows) {
        const int r = row0 + lane;
        hp_s[lane] = (!PAD_ROWS || r < rows) ? h_pre[size_t(r) * kStreams + stream_id] : 0.0f;
    }

    struct Tile {
        Quad w;
        float gp[RowPanels];
    };
    auto load = [&](int p) {
        Tile t;
        const size_t i = (size_t(p) * (K / 32) + col0 / 32 + wave) * 256 + 4 * lane;
        const auto w = *reinterpret_cast<const float4*>(packed_w + i);
        t.w = {w.x, w.y, w.z, w.w};
        const int output = p * Panel + (tid & 7);
#pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
            const int r = row0 + (tid >> 3) + 16 * j;
            t.gp[j] = (!PAD_ROWS || r < rows) ? score_grad[size_t(r) * N + output] : 0.0f;
        }
        return t;
    };
    auto publish = [&](float* dst, const Tile& t) {
#pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
            dst[((tid >> 3) + 16 * j) * Panel + ((tid & 7) ^ ((tid >> 4) & 6))] = t.gp[j];
        }
    };

    struct Input {
        Words4 x;
        Words4 ga;
        Words4 dx;
    };
    auto prefetch_fast = [&](int row) {
        Input in;
        const auto* px = x + size_t(row) * K + col;
        const auto* pga = grad_agg + size_t(row) * C + col_c;
        asm volatile("global_load_dwordx4 %0, %1, off" : "=&v"(in.x) : "v"(px) : "memory");
        asm volatile("global_load_dwordx4 %0, %1, off" : "=&v"(in.ga) : "v"(pga) : "memory");
        if constexpr (HAS_DX_ACCUM) {
            const auto* pdx = dx_accum_in + size_t(row) * K + col;
            asm volatile("global_load_dwordx4 %0, %1, off" : "=&v"(in.dx) : "v"(pdx) : "memory");
        }
        return in;
    };

    Input input{};
    Quad acc[RowPanels][2]{};
    Tile t = load(0);
    publish(score_tile[0], t);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < Panels; ++p) {
        const Quad w = t.w;
        if (p + 1 < Panels) {
            t = load(p + 1);
        } else if constexpr (!PAD_ROWS) {
            input = prefetch_fast(row0 + (lane >> 2));
        }
        const float* smem = score_tile[p & 1];
        Pair g[RowPanels];
        const int reduction = (2 * (lane >> 4)) ^ ((lane >> 1) & 6);
#pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
            g[j] = *(const volatile SharedPair*)(smem + (16 * j + (lane & 15)) * Panel + reduction);
        }
        if constexpr (RowPanels == 4) {
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(g[0]), "+v"(g[1]), "+v"(g[2]), "+v"(g[3]) :: "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(g[0]), "+v"(g[1]), "+v"(g[2]) :: "memory");
        }
        const Pair wp[2] = {{w[0], w[1]}, {w[2], w[3]}};
#pragma unroll
        for (int j = 0; j < RowPanels; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#if defined(__gfx938__)
                acc[j][i] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(g[j], wp[i], acc[j][i], true, false);
#else
                acc[j][i] = __builtin_amdgcn_mmac_f32_16x16x8f32(g[j], wp[i], acc[j][i]);
#endif
            }
        }
        if (p + 1 < Panels) {
            publish(score_tile[(p + 1) & 1], t);
            __syncthreads();
        }
    }

    const int source_lane = (lane >> 2) + 16 * (lane & 3);
#pragma unroll
    for (int j = 0; j < RowPanels; ++j) {
        const int r_loc = 16 * j + (lane >> 2);
        const int row = row0 + r_loc;
        Input next{};
        if constexpr (!PAD_ROWS) {
            if (j + 1 < RowPanels) {
                next = prefetch_fast(row + 16);
                if constexpr (HAS_DX_ACCUM) {
                    asm volatile("s_waitcnt vmcnt(3)" : "+v"(input.x), "+v"(input.ga), "+v"(input.dx) :: "memory");
                } else {
                    asm volatile("s_waitcnt vmcnt(2)" : "+v"(input.x), "+v"(input.ga) :: "memory");
                }
            } else {
                if constexpr (HAS_DX_ACCUM) {
                    asm volatile("s_waitcnt vmcnt(0)" : "+v"(input.x), "+v"(input.ga), "+v"(input.dx) :: "memory");
                } else {
                    asm volatile("s_waitcnt vmcnt(0)" : "+v"(input.x), "+v"(input.ga) :: "memory");
                }
            }
        } else {
            if (row < rows) {
                input.x = *reinterpret_cast<const Words4*>(x + size_t(row) * K + col);
                input.ga = *reinterpret_cast<const Words4*>(grad_agg + size_t(row) * C + col_c);
                if constexpr (HAS_DX_ACCUM) {
                    input.dx = *reinterpret_cast<const Words4*>(dx_accum_in + size_t(row) * K + col);
                }
            }
        }

        const float rad_v = rad_s[r_loc];
        const float hp_v = hp_s[r_loc];
        float result[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float gx_v = bperm_lane(source_lane, acc[j][e / 4][e % 4]);
            const unsigned xw = input.x[e >> 1];
            const unsigned gw = input.ga[e >> 1];
            const float xv = (e & 1) ? __uint_as_float(xw & 0xffff0000u) : __uint_as_float(xw << 16);
            const float gv = (e & 1) ? __uint_as_float(gw & 0xffff0000u) : __uint_as_float(gw << 16);
            float base = gx_v;
            if constexpr (HAS_DX_ACCUM) {
                const unsigned dw = input.dx[e >> 1];
                const float dv = (e & 1) ? __uint_as_float(dw & 0xffff0000u) : __uint_as_float(dw << 16);
                base += dv;
            }
            result[e] = fmaf(rad_v, xv, fmaf(hp_v, gv, base));
        }
        if (!PAD_ROWS || row < rows) {
            store_bf16_x8(dx_out + size_t(row) * K + col, result);
        }
        if constexpr (!PAD_ROWS) {
            input = next;
        }
    }
#endif
}

// ============================================================================
// Device capability lookup (cached per device).
// ============================================================================
bool isSupportedDevice(int dev) {
    static std::mutex mu;
    static std::unordered_map<int, bool> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        const char* arch = prop.gcnArchName;
        if (arch && (std::strstr(arch, "gfx936") != nullptr || std::strstr(arch, "gfx938") != nullptr)) {
            ok = true;
        }
    }
    cache.emplace(dev, ok);
    return ok;
}

inline int chooseFwdSplits(int64_t C) {
    return (C >= 256) ? 8 : 4;
}

inline uint64_t align4(uint64_t n) {
    return (n + 3u) & ~uint64_t(3u);
}

}  // namespace
}  // namespace mhc_fused
}  // namespace ftrain

extern "C" {

int ftrainMhcPreFwdEligible(int64_t M, int64_t n, int64_t C, int num_iterations,
                            const void* x, const void* agg, int mode) {
    if (mode == 1) return 0;
    if (n != ftrain::mhc_fused::kStreams || M <= 0 || C < 64 || (C % 64) != 0 || num_iterations <= 0) return 0;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    if (!ftrain::mhc_fused::isSupportedDevice(dev)) return 0;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(agg);
    return (align & 15) == 0 ? 1 : 0;
}

uint64_t ftrainMhcPreFwdWorkspaceBytes(int64_t M, int64_t n, int64_t C, int mode) {
    if (mode == 1 || n != ftrain::mhc_fused::kStreams || M <= 0 || C < 64 || (C % 64) != 0) return 0;
    const int splits = ftrain::mhc_fused::chooseFwdSplits(C);
    const uint64_t proj_floats = ftrain::mhc_fused::align4(uint64_t(splits) * uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t sq_floats = ftrain::mhc_fused::align4(uint64_t(splits) * uint64_t(M));
    return (proj_floats + sq_floats + 16) * sizeof(float);
}

FTrainStatus ftrainMhcPreFwd(
    const void* x,
    const float* weight,
    const float* alpha_pre,
    const float* alpha_post,
    const float* alpha_res,
    const float* bias,
    void* agg_out,
    float* h_pre_out,
    float* h_post_out,
    float* h_res_out,
    float* m_init_out,
    float* proj_out,
    float* r_out,
    int64_t M,
    int64_t n,
    int64_t C,
    int num_iterations,
    float eps,
    float compute_h_eps,
    float sinkhorn_eps,
    int mode,
    void* workspace,
    uint64_t workspace_bytes,
    FTrainStream stream)
{
    if (!ftrainMhcPreFwdEligible(M, n, C, num_iterations, x, agg_out, mode)) {
        return FTRAIN_STATUS_UNSUPPORTED;
    }
    const int splits = ftrain::mhc_fused::chooseFwdSplits(C);
    const uint64_t proj_floats = ftrain::mhc_fused::align4(uint64_t(splits) * uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t sq_floats = ftrain::mhc_fused::align4(uint64_t(splits) * uint64_t(M));
    if (workspace == nullptr || workspace_bytes < (proj_floats + sq_floats) * sizeof(float)) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }

    float* partial_proj = static_cast<float*>(workspace);
    float* partial_sq = partial_proj + proj_floats;

    const int K = static_cast<int>(ftrain::mhc_fused::kStreams * C);
    const int n_mblocks = static_cast<int>((M + 63) / 64);
    const bool aligned = (M % 64 == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight)) & 15u) == 0;

    auto launch_fwd = [&](auto splits_tag) {
        constexpr int S = decltype(splits_tag)::value;
        const dim3 proj_grid(n_mblocks, S);
        if (aligned && K == 16384) {
            hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_proj_partial_kernel<S, true, true>),
                               proj_grid, 256, ftrain::mhc_fused::kFwdProjLdsBytes, stream,
                               static_cast<const __hip_bfloat16*>(x), weight, partial_proj, partial_sq,
                               static_cast<int>(M), K);
        } else if (aligned) {
            hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_proj_partial_kernel<S, true, false>),
                               proj_grid, 256, ftrain::mhc_fused::kFwdProjLdsBytes, stream,
                               static_cast<const __hip_bfloat16*>(x), weight, partial_proj, partial_sq,
                               static_cast<int>(M), K);
        } else {
            hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_proj_partial_kernel<S, false, false>),
                               proj_grid, 256, ftrain::mhc_fused::kFwdProjLdsBytes, stream,
                               static_cast<const __hip_bfloat16*>(x), weight, partial_proj, partial_sq,
                               static_cast<int>(M), K);
        }
        if (hipGetLastError() != hipSuccess) return false;

        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_finish_sinkhorn_kernel<S>),
                           dim3(static_cast<unsigned>((M + 15) / 16)), 256, 0, stream,
                           partial_proj, partial_sq, alpha_pre, alpha_post, alpha_res, bias,
                           proj_out, r_out, h_pre_out, h_post_out, h_res_out, m_init_out,
                           static_cast<int>(M), K, num_iterations, eps, compute_h_eps, sinkhorn_eps);
        return hipGetLastError() == hipSuccess;
    };

    const bool ok = (splits == 8) ? launch_fwd(std::integral_constant<int, 8>{})
                                  : launch_fwd(std::integral_constant<int, 4>{});
    if (!ok) return FTRAIN_STATUS_INTERNAL_ERROR;

    // Direct HBM-SOL 4-stream aggregation: keep contiguous C tiles in blockIdx.x
    // so consecutive CTAs stream sequentially along each row (138us vs 154us at 4K).
    if ((M + 3) / 4 <= 65535) {
        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_agg_kernel<false>),
                           dim3(static_cast<unsigned>((C + 511) / 512), static_cast<unsigned>((M + 3) / 4)),
                           256, 0, stream,
                           static_cast<const __hip_bfloat16*>(x), h_pre_out,
                           static_cast<__hip_bfloat16*>(agg_out),
                           static_cast<int>(M), static_cast<int>(C));
    } else {
        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_pre_fwd_agg_kernel<true>),
                           dim3(static_cast<unsigned>((M + 3) / 4), static_cast<unsigned>((C + 511) / 512)),
                           256, 0, stream,
                           static_cast<const __hip_bfloat16*>(x), h_pre_out,
                           static_cast<__hip_bfloat16*>(agg_out),
                           static_cast<int>(M), static_cast<int>(C));
    }
    return hipGetLastError() == hipSuccess ? FTRAIN_STATUS_SUCCESS : FTRAIN_STATUS_INTERNAL_ERROR;
}

int ftrainMhcPreBwdEligible(int64_t M, int64_t n, int64_t C, int num_iterations,
                            const void* x, const void* grad_agg, const void* dx_out,
                            int mode) {
    if (mode == 1) return 0;
    if (n != ftrain::mhc_fused::kStreams || M <= 0 || C < 64 || (C % 64) != 0) return 0;
    if (num_iterations <= 0 || num_iterations > ftrain::mhc_fused::kMaxSinkhornIters) return 0;
    if (M / 64 > 65535) return 0;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    if (!ftrain::mhc_fused::isSupportedDevice(dev)) return 0;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x) |
                            reinterpret_cast<uintptr_t>(grad_agg) |
                            reinterpret_cast<uintptr_t>(dx_out);
    return (align & 15) == 0 ? 1 : 0;
}

uint64_t ftrainMhcPreBwdWorkspaceBytes(int64_t M, int64_t n, int64_t C, int mode) {
    if (mode == 1 || n != ftrain::mhc_fused::kStreams || M <= 0 || C < 64 || (C % 64) != 0) return 0;
    const uint64_t K = uint64_t(ftrain::mhc_fused::kStreams) * uint64_t(C);
    const uint64_t NK = uint64_t(ftrain::mhc_fused::kOutputs) * K;
    const uint64_t f_sg = ftrain::mhc_fused::align4(uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t f_rad = ftrain::mhc_fused::align4(uint64_t(M));
    const uint64_t f_rb = ftrain::mhc_fused::align4(uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t f_ra = ftrain::mhc_fused::align4(uint64_t(M) * 3);
    const uint64_t f_gw = ftrain::mhc_fused::align4(uint64_t(ftrain::mhc_fused::kGradWSplits) * NK);
    const uint64_t f_pw = ftrain::mhc_fused::align4(NK);
    return (f_sg + f_rad + f_rb + f_ra + f_gw + f_pw + 16) * sizeof(float);
}

FTrainStatus ftrainMhcPreBwdAccum(
    const void* grad_agg,
    const float* grad_h_post,
    const float* grad_h_res,
    const void* x,
    const float* weight,
    const float* alpha_pre,
    const float* alpha_post,
    const float* alpha_res,
    const float* h_pre,
    const float* h_post,
    const float* m_init,
    const float* proj,
    const float* r,
    const void* dx_accum_in,
    void* dx_out,
    float* grad_weight_out,
    float* grad_alpha_out,
    float* grad_bias_out,
    int64_t M,
    int64_t n,
    int64_t C,
    int num_iterations,
    float eps,
    float compute_h_eps,
    float sinkhorn_eps,
    int mode,
    void* workspace,
    uint64_t workspace_bytes,
    FTrainStream stream)
{
    const bool has_dx_accum = (dx_accum_in != nullptr);
    if (!ftrainMhcPreBwdEligible(M, n, C, num_iterations, x, grad_agg, dx_out, mode)) {
        return FTRAIN_STATUS_UNSUPPORTED;
    }
    if (has_dx_accum && (reinterpret_cast<uintptr_t>(dx_accum_in) & 15) != 0) {
        return FTRAIN_STATUS_UNSUPPORTED;
    }

    const int K = static_cast<int>(ftrain::mhc_fused::kStreams * C);
    const uint64_t NK = uint64_t(ftrain::mhc_fused::kOutputs) * uint64_t(K);
    const uint64_t f_sg = ftrain::mhc_fused::align4(uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t f_rad = ftrain::mhc_fused::align4(uint64_t(M));
    const uint64_t f_rb = ftrain::mhc_fused::align4(uint64_t(M) * ftrain::mhc_fused::kOutputs);
    const uint64_t f_ra = ftrain::mhc_fused::align4(uint64_t(M) * 3);
    const uint64_t f_gw = ftrain::mhc_fused::align4(uint64_t(ftrain::mhc_fused::kGradWSplits) * NK);
    const uint64_t f_pw = ftrain::mhc_fused::align4(NK);
    if (workspace == nullptr || workspace_bytes < (f_sg + f_rad + f_rb + f_ra + f_gw + f_pw) * sizeof(float)) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }

    float* score_grad = static_cast<float*>(workspace);
    float* radial = score_grad + f_sg;
    float* row_bias = radial + f_rad;
    float* row_alpha = row_bias + f_rb;
    float* gw_partials = row_alpha + f_ra;
    float* packed_w = gw_partials + f_gw;

    // B1: Fused grad_h_pre + Sinkhorn backward + compute_h backward.
    const size_t prep_smem = (16 + size_t(num_iterations) * 40) * sizeof(float);
    hipLaunchKernelGGL(ftrain::mhc_fused::mhc_pre_bwd_prep_kernel,
                       dim3(static_cast<unsigned>(M)), 256, prep_smem, stream,
                       static_cast<const __hip_bfloat16*>(grad_agg), grad_h_post, grad_h_res,
                       static_cast<const __hip_bfloat16*>(x), alpha_pre, alpha_post, alpha_res,
                       h_pre, h_post, m_init, proj, r,
                       score_grad, radial, row_bias, row_alpha,
                       static_cast<int>(M), static_cast<int>(C), num_iterations,
                       eps, compute_h_eps, sinkhorn_eps);
    if (hipGetLastError() != hipSuccess) return FTRAIN_STATUS_INTERNAL_ERROR;

    // B2: High-occupancy (3 waves/SIMD) compact split grad_w.
    constexpr int splits = ftrain::mhc_fused::kGradWSplits;
    constexpr int rows_per_step = 32 * splits;
    const int split_rows = ((static_cast<int>(M) - 1) / rows_per_step + 1) * 32;
    const bool pad_rows_gw = (M % rows_per_step) != 0;
    const dim3 gw_grid(K / 64, splits);
    if (pad_rows_gw) {
        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_w_compact_kernel<false, true>),
                           gw_grid, 256, ftrain::mhc_fused::kGradWCompactLdsBytes, stream,
                           static_cast<const __hip_bfloat16*>(x), score_grad, gw_partials,
                           split_rows, static_cast<int>(M), K);
    } else if (K == 16384) {
        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_w_compact_kernel<true, false>),
                           gw_grid, 256, ftrain::mhc_fused::kGradWCompactLdsBytes, stream,
                           static_cast<const __hip_bfloat16*>(x), score_grad, gw_partials,
                           split_rows, static_cast<int>(M), K);
    } else {
        hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_w_compact_kernel<false, false>),
                           gw_grid, 256, ftrain::mhc_fused::kGradWCompactLdsBytes, stream,
                           static_cast<const __hip_bfloat16*>(x), score_grad, gw_partials,
                           split_rows, static_cast<int>(M), K);
    }
    if (hipGetLastError() != hipSuccess) return FTRAIN_STATUS_INTERNAL_ERROR;

    // B3: Finish grad_w reduction (and pack W only when C % 512 != 0 fallback is used).
    const bool use_row_stream = (C % 512 == 0) && ((M + 15) / 16 <= 65535);
    hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_finish_and_pack_kernel<splits>),
                       dim3(static_cast<unsigned>((NK + 255) / 256)), 256, 0, stream,
                       gw_partials, weight, grad_weight_out, use_row_stream ? nullptr : packed_w, K);
    if (hipGetLastError() != hipSuccess) return FTRAIN_STATUS_INTERNAL_ERROR;

    // B4: Deterministic 27-block tree reduction for grad_bias[24] and grad_alpha[3].
    hipLaunchKernelGGL(ftrain::mhc_fused::mhc_bwd_finish_scalars_kernel,
                       dim3(27), 256, 0, stream,
                       row_bias, row_alpha, grad_alpha_out, grad_bias_out, static_cast<int>(M));
    if (hipGetLastError() != hipSuccess) return FTRAIN_STATUS_INTERNAL_ERROR;

    if (use_row_stream) {
        const dim3 rs_grid(K / 512, static_cast<unsigned>((M + 15) / 16));
        const bool pad_rows_rs = (M % 16) != 0;
        auto launch_rs = [&](auto has_acc_tag, auto pad_tag) {
            constexpr bool HasAcc = decltype(has_acc_tag)::value;
            constexpr bool Pad = decltype(pad_tag)::value;
            if (C == 4096 && !Pad) {
                hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_row_stream_kernel<4096, HasAcc, false>),
                                   rs_grid, 256, 0, stream,
                                   score_grad, radial, h_pre,
                                   static_cast<const __hip_bfloat16*>(x),
                                   static_cast<const __hip_bfloat16*>(grad_agg),
                                   weight,
                                   static_cast<const __hip_bfloat16*>(dx_accum_in),
                                   static_cast<__hip_bfloat16*>(dx_out),
                                   static_cast<int>(M), static_cast<int>(C));
            } else {
                hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_row_stream_kernel<0, HasAcc, Pad>),
                                   rs_grid, 256, 0, stream,
                                   score_grad, radial, h_pre,
                                   static_cast<const __hip_bfloat16*>(x),
                                   static_cast<const __hip_bfloat16*>(grad_agg),
                                   weight,
                                   static_cast<const __hip_bfloat16*>(dx_accum_in),
                                   static_cast<__hip_bfloat16*>(dx_out),
                                   static_cast<int>(M), static_cast<int>(C));
            }
        };
        if (has_dx_accum && pad_rows_rs) launch_rs(std::true_type{}, std::true_type{});
        else if (has_dx_accum && !pad_rows_rs) launch_rs(std::true_type{}, std::false_type{});
        else if (!has_dx_accum && pad_rows_rs) launch_rs(std::false_type{}, std::true_type{});
        else launch_rs(std::false_type{}, std::false_type{});
        return hipGetLastError() == hipSuccess ? FTRAIN_STATUS_SUCCESS : FTRAIN_STATUS_INTERNAL_ERROR;
    }

    // B5-Fallback: High-occupancy packed grad_x + fused h_pre*grad_agg + radial*X + in-place dx_accum.
    const int row_tile = (M % 64 != 0 && M % 48 == 0 && M / 48 <= 65535) ? 48 : 64;
    const int full_rows = static_cast<int>(M / row_tile) * row_tile;

    auto launch_gx = [&](auto has_acc_tag) {
        constexpr bool HasAcc = decltype(has_acc_tag)::value;
        if (full_rows > 0) {
            const dim3 gx_grid(K / 64, full_rows / row_tile);
            if (row_tile == 48) {
                hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_packed_accum_kernel<0, 48, HasAcc, false>),
                                   gx_grid, 128, 0, stream,
                                   score_grad, radial, h_pre,
                                   static_cast<const __hip_bfloat16*>(x),
                                   static_cast<const __hip_bfloat16*>(grad_agg),
                                   packed_w,
                                   static_cast<const __hip_bfloat16*>(dx_accum_in),
                                   static_cast<__hip_bfloat16*>(dx_out),
                                   0, static_cast<int>(M), static_cast<int>(C));
            } else if (C == 4096) {
                hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_packed_accum_kernel<4096, 64, HasAcc, false>),
                                   gx_grid, 128, 0, stream,
                                   score_grad, radial, h_pre,
                                   static_cast<const __hip_bfloat16*>(x),
                                   static_cast<const __hip_bfloat16*>(grad_agg),
                                   packed_w,
                                   static_cast<const __hip_bfloat16*>(dx_accum_in),
                                   static_cast<__hip_bfloat16*>(dx_out),
                                   0, static_cast<int>(M), static_cast<int>(C));
            } else {
                hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_packed_accum_kernel<0, 64, HasAcc, false>),
                                   gx_grid, 128, 0, stream,
                                   score_grad, radial, h_pre,
                                   static_cast<const __hip_bfloat16*>(x),
                                   static_cast<const __hip_bfloat16*>(grad_agg),
                                   packed_w,
                                   static_cast<const __hip_bfloat16*>(dx_accum_in),
                                   static_cast<__hip_bfloat16*>(dx_out),
                                   0, static_cast<int>(M), static_cast<int>(C));
            }
            if (hipGetLastError() != hipSuccess) return false;
        }
        if (full_rows < M) {
            const dim3 tail_grid(K / 64, 1);
            hipLaunchKernelGGL((ftrain::mhc_fused::mhc_bwd_grad_x_packed_accum_kernel<0, 64, HasAcc, true>),
                               tail_grid, 128, 0, stream,
                               score_grad, radial, h_pre,
                               static_cast<const __hip_bfloat16*>(x),
                               static_cast<const __hip_bfloat16*>(grad_agg),
                               packed_w,
                               static_cast<const __hip_bfloat16*>(dx_accum_in),
                               static_cast<__hip_bfloat16*>(dx_out),
                               full_rows, static_cast<int>(M), static_cast<int>(C));
            if (hipGetLastError() != hipSuccess) return false;
        }
        return true;
    };

    const bool ok = has_dx_accum ? launch_gx(std::true_type{}) : launch_gx(std::false_type{});
    return ok ? FTRAIN_STATUS_SUCCESS : FTRAIN_STATUS_INTERNAL_ERROR;
}

}  // extern "C"
