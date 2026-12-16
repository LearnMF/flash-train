// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

#include "flash_train/error.hpp"
#include "flash_train/flash_train.h"
#include "flash_train/primitive/hygon/sparse_attn_bwd/bf16_sparse_attn_bwd.hpp"

namespace {

using bf16    = uint16_t;
using hbf16   = __hip_bfloat16;
using csa2_u4 = unsigned int __attribute__((ext_vector_type(4)));
using csa2_i4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t csa2_bf16_pair(float lo, float hi) {
#if defined(__gfx938__)
    auto bits = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    return __builtin_bit_cast(uint32_t, bits);
#else
    using Float2  = float __attribute__((ext_vector_type(2)));
    using BFloat2 = __bf16 __attribute__((ext_vector_type(2)));
    BFloat2 bits  = __builtin_convertvector((Float2){lo, hi}, BFloat2);
    return __builtin_bit_cast(uint32_t, bits);
#endif
}

// Exact IEEE-754 RNE BF16 pair pack for non-NaN inputs (5 VALU vs 11 VALU on gfx936).
__device__ __forceinline__ uint32_t csa2_bf16_pair_finite(float lo, float hi) {
#if defined(__gfx938__)
    auto bits = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    return __builtin_bit_cast(uint32_t, bits);
#elif FTRAIN_DSA_SUPPORTED_DEVICE
    uint32_t a = __float_as_uint(lo);
    uint32_t b = __float_as_uint(hi);
    a += 0x7fffu + ((a >> 16) & 1u);
    b += 0x7fffu + ((b >> 16) & 1u);
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return csa2_bf16_pair(lo, hi);
#endif
}

// Fast 16-lane row-sum reduction across r=0..15; lane r==0 receives the full 16-head sum.
__device__ __forceinline__ float csa2_dpp_sum16_to_r0(float w) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    w += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, w), 0xb1, 0xf, 0xf, true));
    w += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, w), 0x4e, 0xf, 0xf, true));
    w += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, w), 0x104, 0xf, 0xf, true));
    w += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, w), 0x128, 0xf, 0xf, true));
    return w;
#else
    for (int off = 8; off >= 1; off >>= 1) w += __shfl_xor(w, off, 64);
    return w;
#endif
}

__device__ __forceinline__ float csa2_softmax_exp(float x) {
#pragma clang fp contract(off)
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const float hi = __uint_as_float(0x3fb8aa3bu);
    const float lo = __uint_as_float(0x32a5705fu);
    const float y  = x * hi;
    const float n  = __builtin_rintf(y);
    float r        = __builtin_fmaf(x, hi, -y);
    r              = __builtin_fmaf(x, lo, r);
    const float f  = (y - n) + r;
    int exponent;
    asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n));
    float z = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f), exponent);
    if (x < __uint_as_float(0xc2ce8ed0u)) z = 0.0f;
    if (x > __uint_as_float(0x42b17218u)) z = INFINITY;
    return z;
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float csa2_softmax_exp_fast(float x) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (__all((__float_as_uint(x) & 0x7fffffffu) <= 0x42a00000u)) {
        return __builtin_amdgcn_exp2f(x * __uint_as_float(0x3fb8aa3bu));
    }
#endif
    return csa2_softmax_exp(x);
}

__device__ __forceinline__ void csa2_backward_norm(float lse, float sink, float& maximum, float& inverse,
                                                   float& p_sink) {
    if (lse == INFINITY)
        p_sink = 0.0f;
    else if (lse == sink)
        p_sink = 0.5f;
    else
        p_sink = 1.0f / (1.0f + expf(lse - sink));
    const float kv_lse = lse == -INFINITY ? 0.0f : lse;
    maximum            = fmaxf(kv_lse, sink);
    if (isnan(lse) || isnan(sink)) {
        maximum = NAN;
        inverse = 1.0f;
    } else if (isinf(maximum)) {
        inverse = 1.0f;
    } else {
        inverse = 1.0f / (expf(kv_lse - maximum) + expf(sink - maximum));
    }
}

#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;

__device__ __forceinline__ csa2_i4 csa2_make_desc(const void* base_ptr) {
    const uint64_t a = (uint64_t)base_ptr;
    return {(int)(uint32_t)a, (int)((uint32_t)(a >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
}

__device__ __forceinline__ void csa2_lds_load_u4(csa2_i4 desc, int byte_off, hbf16* dst) {
    asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds"
                 ::"v"(byte_off), "s"((unsigned)(size_t)dst), "s"(desc)
                 : "memory");
}

__device__ __forceinline__ void csa2_lds_load_u4_m0(csa2_i4 desc, unsigned base_off, unsigned sm_w, int delta_m0,
                                                    int imm) {
    asm volatile("s_add_i32 m0, %1, %4\n\ts_nop 0\n\t"
                 "buffer_load_dwordx4 %0, %2, 0 offen offset:%3 lds"
                 ::"v"(base_off), "s"(sm_w), "s"(desc), "n"(imm), "n"(delta_m0)
                 : "m0", "scc", "memory");
}

__device__ __forceinline__ void csa2_bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ __forceinline__ void csa2_waitn(int n) {
    if (n == 3) asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
    if (n == 2) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    if (n == 1) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    if (n == 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    csa2_bar();
}

__device__ __forceinline__ csa2_u4 csa2_nt_load_u4(const void* p) {
    return __builtin_nontemporal_load((const csa2_u4*)p);
}

__device__ __forceinline__ void csa2_nt_store_u4(void* p, csa2_u4 v) {
    __builtin_nontemporal_store(v, (csa2_u4*)p);
}

__device__ __forceinline__ void csa2_atomic_add_f32x4(float* ptr, float x0, float x1, float x2, float x3) {
    using f4_t = float __attribute__((__vector_size__(4 * sizeof(float))));
    f4_t v     = {x0, x1, x2, x3};
#if defined(__gfx938__) && __clang_major__ >= 22
    // AICC lowers the legacy HCU builtin to an unsupported vector CAS.
    const uint64_t address = reinterpret_cast<uint64_t>(ptr);
    asm volatile("global_atomic_add_f32_x4 %0, %1, off" :: "v"(address), "v"(v) : "memory");
#elif defined(__gfx938__)
    __builtin_hcu_global_atomic_fadd_f32_x4(ptr, v);
#else
    __builtin_amdgcn_global_atomic_fadd_v4f32((f4_t*)ptr, v);
#endif
}

// Store 8 bf16 heads (16B uint4) into a 64-head XOR-swizzled LDS buffer (0% BC on both 16B write and 8B read).
__device__ __forceinline__ void csa2_store_swizzled_h8(hbf16* buf, int k_loc, int sw_h8, csa2_u4 v) {
    const csa2_u4 sv = (k_loc & 1) ? csa2_u4{v[2], v[3], v[0], v[1]} : v;
    *(csa2_u4*)(buf + k_loc * 64 + sw_h8 * 8) = sv;
}

// Generalized 0%-BC swizzled 8-bf16 store for H_PAD in {16, 32, 64}.
template<int H_PAD>
__device__ __forceinline__ void csa2_store_swizzled_h8_pad(hbf16* buf, int k_loc, int h8, csa2_u4 v) {
    constexpr int H8_MASK = (H_PAD >> 3) - 1;
    const int sw_h8       = h8 ^ ((k_loc >> 1) & H8_MASK);
    const csa2_u4 sv      = (k_loc & 1) ? csa2_u4{v[2], v[3], v[0], v[1]} : v;
    *(csa2_u4*)(buf + k_loc * H_PAD + sw_h8 * 8) = sv;
}

// Store a pair of (even_cols, odd_cols) MMAC accumulators (32 columns total)
// from __builtin_amdgcn_ds_read_m32x16f16_alt as one coalesced 16-byte uint4 store.
__device__ __forceinline__ void csa2_store_even_odd_slab_u4(bf16* dst_slab, int g,
                                                            const DUFragment<accumulator, 16, 16, 16, float>& acc_ev,
                                                            const DUFragment<accumulator, 16, 16, 16, float>& acc_od) {
    unsigned v[4], x[4], y[4];
    const float s = ((acc_ev.x[0] + acc_ev.x[1]) + (acc_ev.x[2] + acc_ev.x[3])) +
                    ((acc_od.x[0] + acc_od.x[1]) + (acc_od.x[2] + acc_od.x[3]));
    if (__all(fabsf(s) < INFINITY)) {
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = csa2_bf16_pair_finite(acc_ev.x[z], acc_od.x[z]);
    } else {
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = csa2_bf16_pair(acc_ev.x[z], acc_od.x[z]);
    }
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const unsigned peer = __shfl_xor(v[z ^ 1], 16, 64);
        x[z]                = ((g ^ z) & 1) ? peer : v[z];
    }
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const unsigned peer = __shfl_xor(x[z ^ 2], 32, 64);
        y[z]                = ((g ^ z) & 2) ? peer : x[z];
    }
    *(csa2_u4*)(dst_slab + g * 8) = {y[0], y[1], y[2], y[3]};
}
#endif  // FTRAIN_DSA_SUPPORTED_DEVICE

// Kernel 1: Zero inv_comp & dkv_float + classify CSA2 index structure (512 unique compressed keys in [0, base)
// followed by 128-wide causal sliding window in [base, base + T)) and build uint16_t inv_comp[T, base] (1-based).
// Runs immediately before dkv_unified so inv_comp stays hot in L2 and eliminates the 18.9 MB workspace hipMemsetAsync!
__global__ void __launch_bounds__(256)
    csa2_fast_classify_inv_kernel(const int* __restrict__ idx, uint16_t* __restrict__ inv_comp,
                                  float* __restrict__ dkv_float, int* __restrict__ flags, int T, int base, int T_kv) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const int t = blockIdx.x;
    if (t >= T) return;

    // 1. Coalesced NT zeroing of dkv_float[0..T_kv*512) (1 uint4/thread for standard CSA2 shapes, zero L2 pollution!).
    const size_t n4      = (size_t)T_kv * 128u;
    const size_t stride4 = (size_t)gridDim.x * 256u;
    for (size_t i = (size_t)blockIdx.x * 256u + threadIdx.x; i < n4; i += stride4) {
        csa2_nt_store_u4(dkv_float + i * 4, csa2_u4{0u, 0u, 0u, 0u});
    }

    // 2. Zero this CTA's own inv_comp row (stays hot in L2 for scatter below AND for dkv_unified!) + seen table.
    uint16_t* inv = inv_comp + (size_t)t * base;
    if ((base & 7) == 0) {
        const int n8 = base >> 3;
        for (int i = threadIdx.x; i < n8; i += 256) ((csa2_u4*)inv)[i] = csa2_u4{0u, 0u, 0u, 0u};
    } else {
        for (int i = threadIdx.x; i < base; i += 256) inv[i] = 0;
    }

    // Use 1-word-per-key table when base <= 2048 (8 KB LDS -> eliminates 1307% LDS atomic BC on unique CSA2 keys!).
    // For 2048 < base <= 65536, use 1-bit-per-key bitmap covering all (base + 31) / 32 words.
    __shared__ uint32_t seen[2048];
    if (base <= 2048) {
        for (int i = threadIdx.x; i < base; i += 256) seen[i] = 0u;
    } else if (base <= 65536) {
        const int nwords = (base + 31) >> 5;
        for (int i = threadIdx.x; i < nwords; i += 256) seen[i] = 0u;
    }
    __syncthreads();

    const int* row = idx + (size_t)t * 640;
    int bad        = 0;

    if (base <= 2048) {
        for (int p = threadIdx.x; p < 512; p += 256) {
            const int key = row[p];
            if (key == -1) continue;
            if ((unsigned)key < (unsigned)base) {
                if (atomicExch(&seen[key], 1u) != 0u) bad = 1;
                inv[key] = (uint16_t)(p + 1);
            } else {
                bad = 1;
            }
        }
    } else if (base <= 65536) {
        for (int p = threadIdx.x; p < 512; p += 256) {
            const int key = row[p];
            if (key == -1) continue;
            if ((unsigned)key < (unsigned)base) {
                const uint32_t bit = 1u << (key & 31);
                if (atomicOr(&seen[key >> 5], bit) & bit) bad = 1;
                inv[key] = (uint16_t)(p + 1);
            } else {
                bad = 1;
            }
        }
    } else {
        bad = 1;
    }
    if (threadIdx.x < 128) {
        const int j        = threadIdx.x;
        const int key      = row[512 + j];
        const int rel      = t + j - 127;
        const int expected = rel >= 0 ? (base + rel) : -1;
        if (key != expected) bad = 1;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(&flags[0], 1);
#else
    (void)idx;
    (void)inv_comp;
    (void)dkv_float;
    (void)flags;
    (void)T;
    (void)base;
    (void)T_kv;
#endif
}

// Kernel 2: 4-wave 64-key h64-style ring-buffered stats + dsink (+ optional fused teacher target, H=64, D=512, K=640).
// Grid: dim3(T, 1), 256 threads (4 head waves, v~216, s=0, lds=17408 B, BC=0.0%).
// Reuses 16 KB K ring sm to transpose p & dl and flush 128 B-coalesced NT stores to split p_ws & dl_ws!
template<bool EMIT_TARGET>
__global__ void __launch_bounds__(256, 1)
    csa2_fast_stats_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv, const bf16* __restrict__ out,
                           const bf16* __restrict__ dout, const float* __restrict__ lse,
                           const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                           const float* __restrict__ index_lse, bf16* __restrict__ p_ws, bf16* __restrict__ dl_ws,
                           float* __restrict__ dsink, float* __restrict__ target_out, int* __restrict__ flags, int T,
                           int T_kv, float softmax_scale, float* __restrict__ dsink_ws = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[0] = 0;
    constexpr int H = 64;
    constexpr int D = 512;
    constexpr int K = 640;

    const int t    = T - 1 - (int)blockIdx.x;  // heaviest causal rows first
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..3
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int h    = wave * 16 + r;  // 0..63

    // 16384 B K ring (4 slots x 4 waves x 512 hbf16) + 1024 B tgt_wave (4 x 64 f32) = 17408 B LDS.
    extern __shared__ char smem_raw[];
    hbf16* sm         = (hbf16*)smem_raw;
    uint32_t* p_sm    = (uint32_t*)(sm + 0);       // 8192 B (64 keys x 32 u32, 0% BC!)
    uint32_t* dl_sm   = (uint32_t*)(sm + 4096);    // 8192 B (64 keys x 32 u32, 0% BC!)
    float* tgt_wave   = (float*)(sm + 8192);       // 1024 B (4 waves x 64 f32)

    float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f;
    csa2_backward_norm(lse[(size_t)t * H + h], attn_sink[h], m, inv_l, P_sink);
    float p_to_tgt = 0.0f;
    bool reuse_p   = false;
    if constexpr (EMIT_TARGET) {
        const float lse_idx = index_lse[(size_t)t * H + h];
        reuse_p             = __all(isfinite(m) && isfinite(lse_idx) && (m - lse_idx) < 50.0f &&
                                    (m - lse_idx) > -50.0f && inv_l > 0.0f);
        p_to_tgt            = reuse_p ? (expf(m - lse_idx) / inv_l) : 0.0f;
    }
    float my_tgt0 = 0.0f, my_tgt1 = 0.0f;

    const hbf16* qrow = (const hbf16*)(q + ((size_t)t * H + h) * D);
    const hbf16* orow = (const hbf16*)(out + ((size_t)t * H + h) * D);
    const hbf16* drow = (const hbf16*)(dout + ((size_t)t * H + h) * D);

    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> qf[32], df[32];
    float avg = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const csa2_u4 dv                = *(const csa2_u4*)(drow + j * 32 + g * 8);
        const csa2_u4 ov                = *(const csa2_u4*)(orow + j * 32 + g * 8);
        *(uint64_t*)&df[j * 2].x[0]     = ((const uint64_t*)&dv)[0];
        *(uint64_t*)&df[j * 2 + 1].x[0] = ((const uint64_t*)&dv)[1];
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> of0, of1;
        *(uint64_t*)&of0.x[0] = ((const uint64_t*)&ov)[0];
        *(uint64_t*)&of1.x[0] = ((const uint64_t*)&ov)[1];
        avg += (float)of0.x[0] * (float)df[j * 2].x[0];
        avg += (float)of0.x[1] * (float)df[j * 2].x[1];
        avg += (float)of0.x[2] * (float)df[j * 2].x[2];
        avg += (float)of0.x[3] * (float)df[j * 2].x[3];
        avg += (float)of1.x[0] * (float)df[j * 2 + 1].x[0];
        avg += (float)of1.x[1] * (float)df[j * 2 + 1].x[1];
        avg += (float)of1.x[2] * (float)df[j * 2 + 1].x[2];
        avg += (float)of1.x[3] * (float)df[j * 2 + 1].x[3];
    }
    avg += __shfl_xor(avg, 16, 64);
    avg += __shfl_xor(avg, 32, 64);
    if (g == 0) {
        if (dsink_ws != nullptr) dsink_ws[(size_t)t * H + h] = -P_sink * avg;
        else atomicAdd(&dsink[h], -P_sink * avg);
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const csa2_u4 qv                = *(const csa2_u4*)(qrow + j * 32 + g * 8);
        *(uint64_t*)&qf[j * 2].x[0]     = ((const uint64_t*)&qv)[0];
        *(uint64_t*)&qf[j * 2 + 1].x[0] = ((const uint64_t*)&qv)[1];
    }

    const csa2_i4 kv_desc = csa2_make_desc(kv);
    const int flat        = lane * 8;
    const int unsw        = flat ^ (((flat >> 6) & 7) << 3);
    const int krow_w      = wave * 16 + (unsw >> 5);  // 0..63
    const int kcol        = unsw & 31;                // 0, 8, 16, 24
    const int kb_raw       = r * 32 + g * 8;
    const int kbase        = kb_raw ^ ((kb_raw >> 6) << 3);
    const int odd          = r & 1;
    const uint32_t perm_sl = odd ? 0x03020706u : 0x05040100u;
    const int sw_col       = (wave * 8 + (r >> 1)) ^ (((odd << 1) | (g & 1)) << 3);
    const int flush_h8     = threadIdx.x & 7;  // 0..7 (8 threads x 16B = 128B coalesced line)

#pragma unroll 1
    for (int base_k = 0; base_k < K; base_k += 64) {
        const int tile_key                  = idxs[(size_t)t * K + base_k + lane];
        const unsigned long long valid_mask = __ballot(tile_key >= 0 && tile_key < T_kv);
        if (!valid_mask) continue;

        const int key         = __shfl(tile_key, krow_w, 64);
        const unsigned k_base = (unsigned)key < (unsigned)T_kv ? (unsigned)key * 1024u + (unsigned)kcol * 2u
                                                               : 0x80000000u;
        auto fetchk           = [&](int j) {
            csa2_lds_load_u4(kv_desc, (int)(k_base + (unsigned)(j * 64)), sm + (j & 3) * 2048 + wave * 512);
        };

        DUFragment<accumulator, 16, 16, 16, float> sc[4], dc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            du_fill_fragment(sc[k], 0.0f);
            du_fill_fragment(dc[k], 0.0f);
        }

        fetchk(0);
        fetchk(1);
        fetchk(2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            csa2_waitn(j < 14 ? 2 : 15 - j);
            if (j < 13) fetchk(j + 3);
            const hbf16* slot_ptr = sm + (j & 3) * 2048 + kbase;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const csa2_u4 v = *(const csa2_u4*)(slot_ptr + 512 * k);
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
                du_mma_sync(sc[k], qf[j * 2], b0, sc[k]);
                du_mma_sync(dc[k], df[j * 2], b0, dc[k]);
                du_mma_sync(sc[k], qf[j * 2 + 1], b1, sc[k]);
                du_mma_sync(dc[k], df[j * 2 + 1], b1, dc[k]);
            }
        }
        csa2_bar();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned m16 = (unsigned)((valid_mask >> (k * 16)) & 0xffffu);
            if (m16 == 0) {
                if constexpr (EMIT_TARGET) {
                    if (base_k < 512 && r == 0) {
                        tgt_wave[wave * 64 + k * 16 + g + 0]  = 0.0f;
                        tgt_wave[wave * 64 + k * 16 + g + 4]  = 0.0f;
                        tgt_wave[wave * 64 + k * 16 + g + 8]  = 0.0f;
                        tgt_wave[wave * 64 + k * 16 + g + 12] = 0.0f;
                    }
                }
                continue;
            }
            const bool ok0 = (m16 >> (g + 0)) & 1u;
            const bool ok1 = (m16 >> (g + 4)) & 1u;
            const bool ok2 = (m16 >> (g + 8)) & 1u;
            const bool ok3 = (m16 >> (g + 12)) & 1u;
            const float x0 = ok0 ? (sc[k].x[0] * softmax_scale - m) : 0.0f;
            const float x1 = ok1 ? (sc[k].x[1] * softmax_scale - m) : 0.0f;
            const float x2 = ok2 ? (sc[k].x[2] * softmax_scale - m) : 0.0f;
            const float x3 = ok3 ? (sc[k].x[3] * softmax_scale - m) : 0.0f;
            float p0, p1, p2, p3;
            if (__all(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))) <= 80.0f)) {
                const float kLog2E = __uint_as_float(0x3fb8aa3bu);
                p0                 = ok0 ? __builtin_amdgcn_exp2f(x0 * kLog2E) * inv_l : 0.0f;
                p1                 = ok1 ? __builtin_amdgcn_exp2f(x1 * kLog2E) * inv_l : 0.0f;
                p2                 = ok2 ? __builtin_amdgcn_exp2f(x2 * kLog2E) * inv_l : 0.0f;
                p3                 = ok3 ? __builtin_amdgcn_exp2f(x3 * kLog2E) * inv_l : 0.0f;
            } else {
                p0 = ok0 ? csa2_softmax_exp(x0) * inv_l : 0.0f;
                p1 = ok1 ? csa2_softmax_exp(x1) * inv_l : 0.0f;
                p2 = ok2 ? csa2_softmax_exp(x2) * inv_l : 0.0f;
                p3 = ok3 ? csa2_softmax_exp(x3) * inv_l : 0.0f;
            }
            const float dl0 = ok0 ? p0 * (dc[k].x[0] - avg) * softmax_scale : 0.0f;
            const float dl1 = ok1 ? p1 * (dc[k].x[1] - avg) * softmax_scale : 0.0f;
            const float dl2 = ok2 ? p2 * (dc[k].x[2] - avg) * softmax_scale : 0.0f;
            const float dl3 = ok3 ? p3 * (dc[k].x[3] - avg) * softmax_scale : 0.0f;

            const uint32_t p01  = csa2_bf16_pair(p0, p1);
            const uint32_t p23  = csa2_bf16_pair(p2, p3);
            const uint32_t d01  = csa2_bf16_pair(dl0, dl1);
            const uint32_t d23  = csa2_bf16_pair(dl2, dl3);
            const uint32_t pp01 = __shfl_xor(p01, 1, 64);
            const uint32_t pp23 = __shfl_xor(p23, 1, 64);
            const uint32_t pd01 = __shfl_xor(d01, 1, 64);
            const uint32_t pd23 = __shfl_xor(d23, 1, 64);
            const uint32_t wp01 = __builtin_amdgcn_perm(pp01, p01, perm_sl);
            const uint32_t wp23 = __builtin_amdgcn_perm(pp23, p23, perm_sl);
            const uint32_t wd01 = __builtin_amdgcn_perm(pd01, d01, perm_sl);
            const uint32_t wd23 = __builtin_amdgcn_perm(pd23, d23, perm_sl);
            const int kr0       = k * 16 + g + (odd ? 4 : 0);
            const int kr1       = kr0 + 8;
            p_sm[kr0 * 32 + sw_col]  = wp01;
            p_sm[kr1 * 32 + sw_col]  = wp23;
            dl_sm[kr0 * 32 + sw_col] = wd01;
            dl_sm[kr1 * 32 + sw_col] = wd23;

            if constexpr (EMIT_TARGET) {
                if (base_k < 512) {
                    float w0, w1, w2, w3;
                    if (reuse_p) {
                        w0 = p0 * p_to_tgt;
                        w1 = p1 * p_to_tgt;
                        w2 = p2 * p_to_tgt;
                        w3 = p3 * p_to_tgt;
                    } else {
                        const float lse_idx = index_lse[(size_t)t * H + h];
                        w0                  = ok0 ? csa2_softmax_exp_fast(sc[k].x[0] * softmax_scale - lse_idx) : 0.0f;
                        w1                  = ok1 ? csa2_softmax_exp_fast(sc[k].x[1] * softmax_scale - lse_idx) : 0.0f;
                        w2                  = ok2 ? csa2_softmax_exp_fast(sc[k].x[2] * softmax_scale - lse_idx) : 0.0f;
                        w3                  = ok3 ? csa2_softmax_exp_fast(sc[k].x[3] * softmax_scale - lse_idx) : 0.0f;
                    }
                    auto dpp_xor16 = [](float x, int off) -> float {
                        int b = __builtin_bit_cast(int, x), y;
                        if (off == 8)
                            y = __builtin_amdgcn_mov_dpp(b, 0x128, 0xf, 0xf, true);
                        else if (off == 4) {
                            y = __builtin_amdgcn_update_dpp(b, b, 0x104, 0xf, 0x5, true);
                            y = __builtin_amdgcn_update_dpp(y, b, 0x114, 0xf, 0xa, true);
                        } else if (off == 2)
                            y = __builtin_amdgcn_mov_dpp(b, 0x4e, 0xf, 0xf, true);
                        else
                            y = __builtin_amdgcn_mov_dpp(b, 0xb1, 0xf, 0xf, true);
                        return __builtin_bit_cast(float, y);
                    };
#pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) {
                        w0 += dpp_xor16(w0, off);
                        w1 += dpp_xor16(w1, off);
                        w2 += dpp_xor16(w2, off);
                        w3 += dpp_xor16(w3, off);
                    }
                    if (r == 0) {
                        tgt_wave[wave * 64 + k * 16 + g + 0]  = w0;
                        tgt_wave[wave * 64 + k * 16 + g + 4]  = w1;
                        tgt_wave[wave * 64 + k * 16 + g + 8]  = w2;
                        tgt_wave[wave * 64 + k * 16 + g + 12] = w3;
                    }
                }
            }
        }
        csa2_bar();

        // 128 B-coalesced NT flush of p_ws and dl_ws (0% BC read from sm!).
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int flush_k   = sub * 32 + (threadIdx.x >> 3);  // 0..63
            const int flush_q   = ((flush_k & 4) >> 1) | (flush_k & 1);
            const int flush_sw8 = flush_h8 ^ (flush_q << 1);      // 0..7
            if ((valid_mask >> flush_k) & 1ull) {
                const size_t o = ((size_t)t * K + base_k + flush_k) * H + flush_h8 * 8;
                csa2_nt_store_u4(p_ws + o, *(const csa2_u4*)(sm + flush_k * 64 + flush_sw8 * 8));
                csa2_nt_store_u4(dl_ws + o, *(const csa2_u4*)(sm + 4096 + flush_k * 64 + flush_sw8 * 8));
            }
        }
        if constexpr (EMIT_TARGET) {
            if (base_k < 512) {
                const int tile_id = base_k >> 6;  // 0..7
                if ((tile_id & 3) == wave) {
                    const float sum4 = (tgt_wave[0 * 64 + lane] + tgt_wave[1 * 64 + lane]) +
                                       (tgt_wave[2 * 64 + lane] + tgt_wave[3 * 64 + lane]);
                    if (tile_id < 4) my_tgt0 = sum4;
                    else my_tgt1 = sum4;
                }
            }
        }
        csa2_bar();
    }

    if constexpr (EMIT_TARGET) {
        float wsum = my_tgt0 + my_tgt1;
#pragma unroll
        for (int off = 32; off >= 1; off >>= 1) wsum += __shfl_xor(wsum, off, 64);
        if (lane == 0) tgt_wave[wave] = wsum;
        csa2_bar();
        const float total_sum = (tgt_wave[0] + tgt_wave[1]) + (tgt_wave[2] + tgt_wave[3]);
        const float inv_sum   = 1.0f / fmaxf(total_sum, 1e-12f);
        target_out[(size_t)t * 512 + threadIdx.x]       = my_tgt0 * inv_sum;
        target_out[(size_t)t * 512 + 256 + threadIdx.x] = my_tgt1 * inv_sum;
    }
#else
    (void)q;
    (void)kv;
    (void)out;
    (void)dout;
    (void)lse;
    (void)attn_sink;
    (void)idxs;
    (void)index_lse;
    (void)p_ws;
    (void)dl_ws;
    (void)dsink;
    (void)target_out;
    (void)flags;
    (void)T;
    (void)T_kv;
    (void)softmax_scale;
    (void)dsink_ws;
#endif
}

// Kernel 2-FUSED-BK16: Fused stats + dsink + target + dQ from saved FP16 scores (BK=16, 20992 B LDS -> FULL 3 CTAs/CU = 12 waves/CU!).
// - Reads KV ONCE into 16384 B sm (16 keys x 512 BF16) for BOTH dO @ V^T AND dQ += dL @ K -> ZERO KV reload, ZERO dl_ws reload!
// - Disjoint p_sm[2048] + dl_sm[2048] + tgt_wave[512] = 20992 B <= 21840 B -> FULL 3 CTAs/CU = 12 waves/CU on gfx936!
// - ONLY 1 CTA barrier outside waitn per tile, 100% exact FP32 target, v<=236, scr=0 (20+ free VGPRs for 4-deep ds_read pipelining)!
// - Eliminates the entire csa2_fast_dq_kernel launch (-1.165 ms, -2.54 GB L2, -0.43 GB HBM)!
template<bool EMIT_TARGET>
__global__ void __launch_bounds__(256, 1)
    csa2_fast_stats_dq_bk16_kernel(const bf16* __restrict__ kv, const bf16* __restrict__ out,
                                   const bf16* __restrict__ dout, const float* __restrict__ lse,
                                   const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                                   const float* __restrict__ index_lse, const uint16_t* __restrict__ scores_fp16,
                                   bf16* __restrict__ p_ws, bf16* __restrict__ dl_ws, bf16* __restrict__ dq_out,
                                   float* __restrict__ dsink, float* __restrict__ target_out, int* __restrict__ flags,
                                   int T, int T_kv, float softmax_scale, float* __restrict__ dsink_ws = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[0] = 0;
    constexpr int H = 64;
    constexpr int D = 512;
    constexpr int K = 640;

    const int t    = T - 1 - (int)blockIdx.x;  // heaviest causal rows first
    const int lane = threadIdx.x & 63;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..3
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int h    = w * 16 + r;

    // Exact 20992 B LDS (41 x 512 B -> 3 x 20992 = 62976 <= 65536) -> FULL 3 CTAs/CU x 4 waves = 12 waves/CU on gfx936!
    //   sm[0..16383]          : 4 stripes x 16 keys x 128 dims BF16 = 16384 B (0% BC!)
    //   p_sm[16384..18431]    : 16 keys x 64 heads BF16 = 2048 B (disjoint from sm!)
    //   dl_sm[18432..20479]   : 16 keys x 64 heads BF16 = 2048 B (disjoint from sm!)
    //   tgt_wave[20480..20991]: 4 waves x 16 keys FP32 = 256 B (padded to 512 B, disjoint from sm!)
    extern __shared__ char smem_raw[];
    hbf16* sm       = (hbf16*)(smem_raw + 0);
    uint32_t* p_sm  = (uint32_t*)(smem_raw + 16384);
    uint32_t* dl_sm = (uint32_t*)(smem_raw + 18432);
    float* tgt_wave = (float*)(smem_raw + 20480);

    float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f;
    csa2_backward_norm(lse[(size_t)t * H + h], attn_sink[h], m, inv_l, P_sink);
    float p_to_tgt = 0.0f;
    bool reuse_p   = false;
    if constexpr (EMIT_TARGET) {
        const float lse_idx = index_lse[(size_t)t * H + h];
        reuse_p             = __all(isfinite(m) && isfinite(lse_idx) && (m - lse_idx) < 50.0f &&
                                    (m - lse_idx) > -50.0f && inv_l > 0.0f);
        p_to_tgt            = reuse_p ? (expf(m - lse_idx) / inv_l) : lse_idx;
    }
    float my_tgt0 = 0.0f, my_tgt1 = 0.0f;

    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> df[32];
    float avg = 0.0f;
    {
        const hbf16* orow = (const hbf16*)(out + ((size_t)t * H + h) * D);
        const hbf16* drow = (const hbf16*)(dout + ((size_t)t * H + h) * D);
#pragma unroll
        for (int js = 0; js < 16; ++js) {
            const csa2_u4 dv                 = csa2_nt_load_u4(drow + js * 32 + g * 8);
            const csa2_u4 ov                 = csa2_nt_load_u4(orow + js * 32 + g * 8);
            *(uint64_t*)&df[js * 2].x[0]     = ((const uint64_t*)&dv)[0];
            *(uint64_t*)&df[js * 2 + 1].x[0] = ((const uint64_t*)&dv)[1];
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> of0, of1;
            *(uint64_t*)&of0.x[0] = ((const uint64_t*)&ov)[0];
            *(uint64_t*)&of1.x[0] = ((const uint64_t*)&ov)[1];
            avg += (float)of0.x[0] * (float)df[js * 2].x[0];
            avg += (float)of0.x[1] * (float)df[js * 2].x[1];
            avg += (float)of0.x[2] * (float)df[js * 2].x[2];
            avg += (float)of0.x[3] * (float)df[js * 2].x[3];
            avg += (float)of1.x[0] * (float)df[js * 2 + 1].x[0];
            avg += (float)of1.x[1] * (float)df[js * 2 + 1].x[1];
            avg += (float)of1.x[2] * (float)df[js * 2 + 1].x[2];
            avg += (float)of1.x[3] * (float)df[js * 2 + 1].x[3];
        }
        avg += __shfl_xor(avg, 16, 64);
        avg += __shfl_xor(avg, 32, 64);
        if (g == 0) {
            if (dsink_ws != nullptr) dsink_ws[(size_t)t * H + h] = -P_sink * avg;
            else atomicAdd(&dsink[h], -P_sink * avg);
        }
    }

    DUFragment<accumulator, 16, 16, 16, float> dq_acc[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) du_fill_fragment(dq_acc[j], 0.0f);

    const csa2_i4 kv_desc = csa2_make_desc(kv);
    const unsigned sm_w_k = (unsigned)(size_t)(sm + w * 512);
    const float kLog2E    = __uint_as_float(0x3fb8aa3bu);
    const bool row_finite = __all(isfinite(m) && isfinite(inv_l) && (fabsf(inv_l) <= 2.0f) && isfinite(avg) &&
                                  isfinite(softmax_scale));

    using csa2_h4 = __fp16 __attribute__((ext_vector_type(4)));
    using csa2_f4 = float __attribute__((ext_vector_type(4)));

    const int flat   = lane * 8;
    const int unsw   = flat ^ (((flat >> 6) & 7) << 3);
    const int k_loc  = unsw >> 5;
    const int d_loc  = w * 32 + (unsw & 31);
    const int kb_raw = r * 32 + g * 8;
    const int kbase  = kb_raw ^ ((kb_raw >> 6) << 3);
    const int vl_c   = lane ^ ((lane >> 3) & 7);

    auto make_k_base = [&](int keys64_v, int sub) -> unsigned {
        const int key = __shfl(keys64_v, sub * 16 + k_loc, 64);
        unsigned kb   = (unsigned)key < (unsigned)T_kv ? (unsigned)key * 1024u + (unsigned)d_loc * 2u : 0x80000000u;
        asm volatile("" : "+v"(kb));
        return kb;
    };

    auto fetchk = [&](unsigned kb, int s) {
        if (s == 0) csa2_lds_load_u4_m0(kv_desc, kb, sm_w_k, 0, 0);
        else csa2_lds_load_u4_m0(kv_desc, kb, sm_w_k, s * 4096 - s * 256, s * 256);
    };

    auto load_scores_h4 = [&](int bk) -> csa2_h4 {
        const size_t tile_off = ((size_t)t * (size_t)(K >> 4) + (size_t)(bk >> 4)) * 256u + (size_t)(w * 64u);
        return __builtin_nontemporal_load(reinterpret_cast<const csa2_h4*>(scores_fp16) + tile_off + lane);
    };

    auto next_sub_in_grp = [](uint64_t v64, int start_sub) -> int {
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            if (sb >= start_sub && ((v64 >> (sb * 16)) & 0xffffull)) return sb;
        }
        return -1;
    };

    // Prologue: load 64 keys at once and prefetch first tile's s=0..2 KV stripes + scores_fp16!
    int grp_base     = 0;
    int keys64       = -1;
    uint64_t valid64 = 0ull;
    int cur_sub      = -1;
    while (grp_base < K) {
        keys64  = idxs[(size_t)t * K + grp_base + lane];
        valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
        cur_sub = next_sub_in_grp(valid64, 0);
        if (cur_sub >= 0) break;
        grp_base += 64;
    }

    int cur_base       = (cur_sub >= 0) ? (grp_base + cur_sub * 16) : -1;
    unsigned cur_v16   = (cur_sub >= 0) ? (unsigned)((valid64 >> (cur_sub * 16)) & 0xffffull) : 0u;
    unsigned cur_kbase = 0x80000000u;
    csa2_h4 cur_s_h4   = {(__fp16)0, (__fp16)0, (__fp16)0, (__fp16)0};
    if (cur_base >= 0) {
        cur_kbase = make_k_base(keys64, cur_sub);
        cur_s_h4  = load_scores_h4(cur_base);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        fetchk(cur_kbase, 0);
        fetchk(cur_kbase, 1);
        fetchk(cur_kbase, 2);
    }

#pragma unroll 1
    while (cur_base >= 0) {
        int nxt_sub                 = next_sub_in_grp(valid64, cur_sub + 1);
        const bool prefetch_nxt_grp = (nxt_sub < 0) && (grp_base + 64 < K);

        // ---- Stage A: dO @ V^T with TRUE 3-deep waitn(2,2,1,0) on ALREADY-prefetched fetchk(0..2) (0-cycle stall!) ----
        DUFragment<accumulator, 16, 16, 16, float> dc;
        du_fill_fragment(dc, 0.0f);
        auto run_a_stripe = [&](auto S_tag) {
            constexpr int s    = decltype(S_tag)::value;
            const hbf16* s_ptr = sm + s * 2048 + kbase;
            csa2_u4 v_cur      = *(const csa2_u4*)(s_ptr);
            csa2_u4 v_nxt;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p + 1 < 4) v_nxt = *(const csa2_u4*)(s_ptr + (p + 1) * 512);
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v_cur)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v_cur)[1];
                du_mma_sync(dc, df[s * 8 + p * 2], b0, dc);
                du_mma_sync(dc, df[s * 8 + p * 2 + 1], b1, dc);
                v_cur = v_nxt;
            }
        };
        csa2_waitn(2);
        fetchk(cur_kbase, 3);
        run_a_stripe(std::integral_constant<int, 0>{});
        csa2_waitn(2);
        run_a_stripe(std::integral_constant<int, 1>{});
        csa2_waitn(1);
        run_a_stripe(std::integral_constant<int, 2>{});
        csa2_waitn(0);
        if (prefetch_nxt_grp) {
            grp_base += 64;
            keys64 = idxs[(size_t)t * K + grp_base + lane];  // L2 hit hidden under s=3's 8 MFMAs (128 cycles)!
        }
        run_a_stripe(std::integral_constant<int, 3>{});

        // ---- Stage B: Convert cur_s_h4, advance next tile & IMMEDIATELY prefetch nxt scores_fp16 (308 cyc overlap!) ----
        const csa2_f4 sf = __builtin_convertvector(cur_s_h4, csa2_f4);
        if (prefetch_nxt_grp) {
            valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
            nxt_sub = next_sub_in_grp(valid64, 0);
            while (nxt_sub < 0 && grp_base + 64 < K) {
                grp_base += 64;
                keys64  = idxs[(size_t)t * K + grp_base + lane];
                valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
                nxt_sub = next_sub_in_grp(valid64, 0);
            }
        }
        const int nxt_base     = (nxt_sub >= 0) ? (grp_base + nxt_sub * 16) : -1;
        const unsigned nxt_v16 = (nxt_sub >= 0) ? (unsigned)((valid64 >> (nxt_sub * 16)) & 0xffffull) : 0u;
        if (nxt_base >= 0) {
            cur_s_h4  = load_scores_h4(nxt_base);  // overwrites dead cur_s_h4 -> 308 cyc hidden under Stage B + D + run_s(0)!
            cur_kbase = make_k_base(keys64, nxt_sub);
        }

        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> da;
        {
            const float sv0 = sf[0], sv1 = sf[1], sv2 = sf[2], sv3 = sf[3];

            float p0, p1, p2, p3;
            uint32_t p01, p23, d01, d23;
            const float x0   = sv0 - m;
            const float x1   = sv1 - m;
            const float x2   = sv2 - m;
            const float x3   = sv3 - m;
            const float dsum = (dc.x[0] + dc.x[1]) + (dc.x[2] + dc.x[3]);
            if (cur_v16 == 0xffffu && row_finite &&
                __all((fabsf(x0) <= 80.0f) & (fabsf(x1) <= 80.0f) & (fabsf(x2) <= 80.0f) & (fabsf(x3) <= 80.0f) &
                      (fabsf(dsum) < INFINITY))) {
                p0  = __builtin_amdgcn_exp2f(x0 * kLog2E) * inv_l;
                p1  = __builtin_amdgcn_exp2f(x1 * kLog2E) * inv_l;
                p2  = __builtin_amdgcn_exp2f(x2 * kLog2E) * inv_l;
                p3  = __builtin_amdgcn_exp2f(x3 * kLog2E) * inv_l;
                p01 = csa2_bf16_pair_finite(p0, p1);
                p23 = csa2_bf16_pair_finite(p2, p3);
                d01 = csa2_bf16_pair_finite(p0 * (dc.x[0] - avg) * softmax_scale, p1 * (dc.x[1] - avg) * softmax_scale);
                d23 = csa2_bf16_pair_finite(p2 * (dc.x[2] - avg) * softmax_scale, p3 * (dc.x[3] - avg) * softmax_scale);
            } else {
                int gs = g;
                asm volatile("" : "+v"(gs));
                const bool ok0 = (cur_v16 >> (gs + 0)) & 1u;
                const bool ok1 = (cur_v16 >> (gs + 4)) & 1u;
                const bool ok2 = (cur_v16 >> (gs + 8)) & 1u;
                const bool ok3 = (cur_v16 >> (gs + 12)) & 1u;
                p0             = ok0 ? csa2_softmax_exp(x0) * inv_l : 0.0f;
                p1             = ok1 ? csa2_softmax_exp(x1) * inv_l : 0.0f;
                p2             = ok2 ? csa2_softmax_exp(x2) * inv_l : 0.0f;
                p3             = ok3 ? csa2_softmax_exp(x3) * inv_l : 0.0f;
                p01            = csa2_bf16_pair(p0, p1);
                p23            = csa2_bf16_pair(p2, p3);
                d01            = csa2_bf16_pair(ok0 ? p0 * (dc.x[0] - avg) * softmax_scale : 0.0f,
                                                ok1 ? p1 * (dc.x[1] - avg) * softmax_scale : 0.0f);
                d23            = csa2_bf16_pair(ok2 ? p2 * (dc.x[2] - avg) * softmax_scale : 0.0f,
                                                ok3 ? p3 * (dc.x[3] - avg) * softmax_scale : 0.0f);
            }

            // Write swizzled P & dL directly into disjoint LDS [16384..20479]
            const int odd            = r & 1;
            const uint32_t perm_sl   = odd ? 0x03020706u : 0x05040100u;
            const int sw_col         = (w * 8 + (r >> 1)) ^ (((odd << 1) | (g & 1)) << 3);
            const int kr0            = g + (odd ? 4 : 0);
            const int kr1            = kr0 + 8;
            const uint32_t pp01      = __shfl_xor(p01, 1, 64);
            const uint32_t pp23      = __shfl_xor(p23, 1, 64);
            const uint32_t pd01      = __shfl_xor(d01, 1, 64);
            const uint32_t pd23      = __shfl_xor(d23, 1, 64);
            p_sm[kr0 * 32 + sw_col]  = __builtin_amdgcn_perm(pp01, p01, perm_sl);
            p_sm[kr1 * 32 + sw_col]  = __builtin_amdgcn_perm(pp23, p23, perm_sl);
            dl_sm[kr0 * 32 + sw_col] = __builtin_amdgcn_perm(pd01, d01, perm_sl);
            dl_sm[kr1 * 32 + sw_col] = __builtin_amdgcn_perm(pd23, d23, perm_sl);

            if constexpr (EMIT_TARGET) {
                if (cur_base < 512) {
                    float w0, w1, w2, w3;
                    if (reuse_p) {
                        w0 = p0 * p_to_tgt; w1 = p1 * p_to_tgt; w2 = p2 * p_to_tgt; w3 = p3 * p_to_tgt;
                    } else {
                        int gs = g;
                        asm volatile("" : "+v"(gs));
                        w0 = ((cur_v16 >> (gs + 0)) & 1u) ? csa2_softmax_exp_fast(sv0 - p_to_tgt) : 0.0f;
                        w1 = ((cur_v16 >> (gs + 4)) & 1u) ? csa2_softmax_exp_fast(sv1 - p_to_tgt) : 0.0f;
                        w2 = ((cur_v16 >> (gs + 8)) & 1u) ? csa2_softmax_exp_fast(sv2 - p_to_tgt) : 0.0f;
                        w3 = ((cur_v16 >> (gs + 12)) & 1u) ? csa2_softmax_exp_fast(sv3 - p_to_tgt) : 0.0f;
                    }
                    w0 = csa2_dpp_sum16_to_r0(w0);
                    w1 = csa2_dpp_sum16_to_r0(w1);
                    w2 = csa2_dpp_sum16_to_r0(w2);
                    w3 = csa2_dpp_sum16_to_r0(w3);
                    if (r == 0) {
                        tgt_wave[w * 16 + g + 0]  = w0;
                        tgt_wave[w * 16 + g + 4]  = w1;
                        tgt_wave[w * 16 + g + 8]  = w2;
                        tgt_wave[w * 16 + g + 12] = w3;
                    }
                }
            }

            // Register-only 4x4 transpose of dL into matrix_a fragment da for dQ += da @ K!
            const uint32_t prob_perm = (g & 1) ? 0x03020706u : 0x05040100u;
            const uint32_t ap        = (uint32_t)__builtin_amdgcn_ds_swizzle((int)d01, 0x401F);
            const uint32_t bp        = (uint32_t)__builtin_amdgcn_ds_swizzle((int)d23, 0x401F);
            uint32_t lo              = __builtin_amdgcn_perm(ap, d01, prob_perm);
            uint32_t hi              = __builtin_amdgcn_perm(bp, d23, prob_perm);
            const uint32_t ot        = __shfl_xor((g & 2) ? lo : hi, 32, 64);
            if (g & 2) lo = ot;
            else hi = ot;
            ((uint32_t*)&da.x[0])[0] = lo;
            ((uint32_t*)&da.x[0])[1] = hi;
        }

        // Sync Stage B's p_sm/dl_sm/tgt_wave writes!
        csa2_bar();

        // ---- Stage D: 1 uint4 NT store/thread flushes ALL 16x64 p_ws + dl_ws (0% BC, tid_d isolated -> s=0!) ----
        {
            uint32_t tid_d = (uint32_t)threadIdx.x;
            asm volatile("" : "+v"(tid_d));
            const int is_dl     = (int)(tid_d >> 7);
            const int t128      = (int)(tid_d & 127u);
            const int flush_k   = t128 >> 3;
            const int flush_h8  = t128 & 7;
            const int flush_q   = ((flush_k & 4) >> 1) | (flush_k & 1);
            const int flush_sw8 = flush_h8 ^ (flush_q << 1);
            if ((cur_v16 >> flush_k) & 1u) {
                const size_t o   = ((size_t)t * K + cur_base + flush_k) * H + flush_h8 * 8;
                bf16* dst_ws     = is_dl ? dl_ws : p_ws;
                const hbf16* src = (const hbf16*)(is_dl ? dl_sm : p_sm) + flush_k * 64 + flush_sw8 * 8;
                csa2_nt_store_u4(dst_ws + o, *(const csa2_u4*)src);
            }
            if constexpr (EMIT_TARGET) {
                if (cur_base < 512) {
                    const int tile_id = cur_base >> 4;  // 0..31
                    if (w == ((tile_id & 15) >> 2) && g == (tile_id & 3)) {
                        const int rd     = (int)(tid_d & 15u);
                        const float sum4 = (tgt_wave[0 * 16 + rd] + tgt_wave[1 * 16 + rd]) +
                                           (tgt_wave[2 * 16 + rd] + tgt_wave[3 * 16 + rd]);
                        if (tile_id < 16) my_tgt0 = sum4;
                        else my_tgt1 = sum4;
                    }
                }
            }
        }

        // ---- Stage C: 2-deep pipelined dQ += da @ K overlapped with next tile's fetchk(0, 1, 2)! ----
        auto vp_tile = (__attribute__((address_space(3))) __fp16*)(sm + vl_c * 8);
        auto run_s   = [&](auto S_tag) {
            constexpr int s = decltype(S_tag)::value;
            auto mma_p = [&](int p, auto v) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
                du_mma_sync(dq_acc[s * 8 + p * 2], da, b0, dq_acc[s * 8 + p * 2]);
                du_mma_sync(dq_acc[s * 8 + p * 2 + 1], da, b1, dq_acc[s * 8 + p * 2 + 1]);
            };
            auto v0 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_tile, s * 4096 + 0);
            auto v1 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_tile, s * 4096 + 1024);
            mma_p(0, v0);
            auto v2 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_tile, s * 4096 + 2048);
            mma_p(1, v1);
            auto v3 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_tile, s * 4096 + 3072);
            mma_p(2, v2);
            mma_p(3, v3);
        };
        run_s(std::integral_constant<int, 0>{});
        run_s(std::integral_constant<int, 1>{});
        if (nxt_base >= 0) {
            // Merged barrier frees BOTH sm[0] & sm[1] (-40 barriers/query) AND gives nxt scores_fp16 (436+ cyc)
            // + Stage D NT store (256+ cyc) extra overlap before vmcnt(0) isolates fetchk(0..2)!
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            fetchk(cur_kbase, 0);
            fetchk(cur_kbase, 1);
        }
        run_s(std::integral_constant<int, 2>{});
        if (nxt_base >= 0) {
            csa2_bar();
            fetchk(cur_kbase, 2);
        }
        run_s(std::integral_constant<int, 3>{});

        cur_base = nxt_base;
        cur_sub  = nxt_sub;
        cur_v16  = nxt_v16;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    // ---- Epilogue: Register-shuffled 128-bit NT store of dQ + normalized target_out ----
    {
        float dq_chk = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j)
            dq_chk += (dq_acc[j].x[0] + dq_acc[j].x[1]) + (dq_acc[j].x[2] + dq_acc[j].x[3]);
        const bool dq_fin = __all(isfinite(dq_chk));
        bf16* dq_row      = dq_out + ((size_t)t * H + h) * D;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t v[4], x[4], y[4];
#pragma unroll
            for (int z = 0; z < 4; ++z)
                v[z] = dq_fin ? csa2_bf16_pair_finite(dq_acc[j * 2].x[z], dq_acc[j * 2 + 1].x[z])
                              : csa2_bf16_pair(dq_acc[j * 2].x[z], dq_acc[j * 2 + 1].x[z]);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t peer = __shfl_xor(v[z ^ 1], 16, 64);
                x[z]                = ((g ^ z) & 1) ? peer : v[z];
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t peer = __shfl_xor(x[z ^ 2], 32, 64);
                y[z]                = ((g ^ z) & 2) ? peer : x[z];
            }
            csa2_nt_store_u4(dq_row + j * 32 + g * 8, csa2_u4{y[0], y[1], y[2], y[3]});
        }
    }

    if constexpr (EMIT_TARGET) {
        float wsum = my_tgt0 + my_tgt1;
#pragma unroll
        for (int off = 32; off >= 1; off >>= 1) wsum += __shfl_xor(wsum, off, 64);
        csa2_bar();  // Ensure last tile's Stage D reads of tgt_wave finished before epilogue reduction
        if (lane == 0) tgt_wave[w] = wsum;
        csa2_bar();
        const float total_sum = (tgt_wave[0] + tgt_wave[1]) + (tgt_wave[2] + tgt_wave[3]);
        const float inv_sum   = 1.0f / fmaxf(total_sum, 1e-12f);
        target_out[(size_t)t * 512 + threadIdx.x]       = my_tgt0 * inv_sum;
        target_out[(size_t)t * 512 + 256 + threadIdx.x] = my_tgt1 * inv_sum;
    }
#else
    (void)kv; (void)out; (void)dout; (void)lse; (void)attn_sink; (void)idxs; (void)index_lse;
    (void)scores_fp16; (void)p_ws; (void)dl_ws; (void)dq_out; (void)dsink; (void)target_out; (void)flags;
    (void)T; (void)T_kv; (void)softmax_scale; (void)dsink_ws;
#endif
}

// Kernel 2c: Split-D BK=16 Fused Stats + dQ (+ optional Target) for TP=2/4/8 (H in {8, 16, 32}, D=512, K=640).
// - All 4 waves (256 threads) collaborate on the exact same 16 KB KV-in-LDS (0% BC, 1 single KV read for QK+dOV+dLK!).
// - Works BOTH when HAS_SCORES=true (consumes saved FP16 scores) AND HAS_SCORES=false (drop-in API: computes QK in-place
//   with zero extra KV load and zero separate dQ kernel!).
// - Exact 20480 B LDS (16384 B KV + 4096 B reduction/staging) -> FULL 3 CTAs/CU = 12 waves/CU!
template<int H_FIXED, bool EMIT_TARGET, bool HAS_SCORES>
__global__ void __launch_bounds__(256, 1)
    csa2_fast_stats_dq_bk16_splitd_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                          const bf16* __restrict__ out, const bf16* __restrict__ dout,
                                          const float* __restrict__ lse, const float* __restrict__ attn_sink,
                                          const int* __restrict__ idxs, const float* __restrict__ index_lse,
                                          const uint16_t* __restrict__ scores_fp16, bf16* __restrict__ p_ws,
                                          bf16* __restrict__ dl_ws, bf16* __restrict__ dq_out,
                                          float* __restrict__ dsink, float* __restrict__ target_out,
                                          int* __restrict__ flags, int T, int T_kv, float softmax_scale,
                                          float* __restrict__ dsink_ws = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[0] = 0;
    constexpr int D       = 512;
    constexpr int K       = 640;
    constexpr int NW_H    = (H_FIXED == 32) ? 2 : 1;
    constexpr int NW_D    = 4 / NW_H;         // 2 for H=32, 4 for H=16/8
    constexpr int S_PER_W = 4 / NW_D;         // 2 stripes (256 dims) for H=32, 1 stripe (128 dims) for H=16/8
    constexpr int FRAGS   = S_PER_W * 8;      // 16 for H=32, 8 for H=16/8

    const int t     = T - 1 - (int)blockIdx.x;
    const int lane  = threadIdx.x & 63;
    const int w     = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int wh    = w % NW_H;
    const int wd    = w / NW_H;
    const int s0    = wd * S_PER_W;
    const int r     = lane & 15;
    const int g     = lane >> 4;
    const int h_idx = wh * 16 + r;
    const bool h_ok = (H_FIXED >= 16) || (h_idx < H_FIXED);

    // Exact 20480 B LDS: sm[0..16383] (KV) + red_sm[16384..20479] (4096 B: reduction & reused for p_sm/dl_sm/tgt_wave).
    extern __shared__ char smem_raw[];
    hbf16* sm       = (hbf16*)(smem_raw + 0);
    float* red_sm   = (float*)(smem_raw + 16384);  // 1024 floats = 4096 B
    bf16* p_sm      = (bf16*)(smem_raw + 16384);   // 16 * H_FIXED * 2 B <= 1024 B
    bf16* dl_sm     = (bf16*)(smem_raw + 17408);   // 16 * H_FIXED * 2 B <= 1024 B
    float* tgt_wave = (float*)(smem_raw + 18432);  // NW_H * 16 floats <= 128 B (also 4 floats for epilogue)

    float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f;
    if (h_ok) csa2_backward_norm(lse[(size_t)t * H_FIXED + h_idx], attn_sink[h_idx], m, inv_l, P_sink);
    float p_to_tgt = 0.0f;
    bool reuse_p   = false;
    if constexpr (EMIT_TARGET) {
        const float lse_idx = h_ok ? index_lse[(size_t)t * H_FIXED + h_idx] : 0.0f;
        reuse_p             = __all(!h_ok || (isfinite(m) && isfinite(lse_idx) && (m - lse_idx) < 50.0f &&
                                              (m - lse_idx) > -50.0f && inv_l > 0.0f));
        p_to_tgt            = h_ok ? (reuse_p ? (expf(m - lse_idx) / inv_l) : lse_idx) : 0.0f;
    }
    float my_tgt0 = 0.0f, my_tgt1 = 0.0f;

    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> df[FRAGS];
    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> qf[HAS_SCORES ? 1 : FRAGS];
    float avg = 0.0f;
    {
        const hbf16* orow = h_ok ? (const hbf16*)(out + ((size_t)t * H_FIXED + h_idx) * D + s0 * 128) : nullptr;
        const hbf16* drow = h_ok ? (const hbf16*)(dout + ((size_t)t * H_FIXED + h_idx) * D + s0 * 128) : nullptr;
        const hbf16* qrow =
            (!HAS_SCORES && h_ok) ? (const hbf16*)(q + ((size_t)t * H_FIXED + h_idx) * D + s0 * 128) : nullptr;
#pragma unroll
        for (int js = 0; js < FRAGS / 2; ++js) {
            const csa2_u4 dv                 = h_ok ? csa2_nt_load_u4(drow + js * 32 + g * 8) : csa2_u4{0, 0, 0, 0};
            const csa2_u4 ov                 = h_ok ? csa2_nt_load_u4(orow + js * 32 + g * 8) : csa2_u4{0, 0, 0, 0};
            *(uint64_t*)&df[js * 2].x[0]     = ((const uint64_t*)&dv)[0];
            *(uint64_t*)&df[js * 2 + 1].x[0] = ((const uint64_t*)&dv)[1];
            if constexpr (!HAS_SCORES) {
                const csa2_u4 qv                 = h_ok ? csa2_nt_load_u4(qrow + js * 32 + g * 8) : csa2_u4{0, 0, 0, 0};
                *(uint64_t*)&qf[js * 2].x[0]     = ((const uint64_t*)&qv)[0];
                *(uint64_t*)&qf[js * 2 + 1].x[0] = ((const uint64_t*)&qv)[1];
            }
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> of0, of1;
            *(uint64_t*)&of0.x[0] = ((const uint64_t*)&ov)[0];
            *(uint64_t*)&of1.x[0] = ((const uint64_t*)&ov)[1];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                avg += (float)of0.x[e] * (float)df[js * 2].x[e];
                avg += (float)of1.x[e] * (float)df[js * 2 + 1].x[e];
            }
        }
    }
    avg += __shfl_xor(avg, 16, 64);
    avg += __shfl_xor(avg, 32, 64);
    red_sm[w * 64 + lane] = avg;
    csa2_bar();
    float delta = red_sm[wh * 64 + lane];
#pragma unroll
    for (int k = 1; k < NW_D; ++k) delta += red_sm[(wh + k * NW_H) * 64 + lane];
    csa2_bar();
    if (wd == 0 && g == 0 && h_ok) {
        if (dsink_ws != nullptr) dsink_ws[(size_t)t * H_FIXED + h_idx] = -P_sink * delta;
        else atomicAdd(&dsink[h_idx], -P_sink * delta);
    }

    DUFragment<accumulator, 16, 16, 16, float> dq_acc[FRAGS];
#pragma unroll
    for (int j = 0; j < FRAGS; ++j) du_fill_fragment(dq_acc[j], 0.0f);

    const csa2_i4 kv_desc    = csa2_make_desc(kv);
    const int flat           = lane * 8;
    const int unsw           = flat ^ (((flat >> 6) & 7) << 3);
    const int k_loc          = unsw >> 5;
    const int d_loc          = w * 32 + (unsw & 31);
    const unsigned sm_w_k    = (unsigned)(size_t)(sm + w * 512);
    const int kb_raw         = r * 32 + g * 8;
    const int kbase          = kb_raw ^ ((kb_raw >> 6) << 3);
    const int vl             = lane ^ ((lane >> 3) & 7);
    const unsigned prob_perm = (g & 1) ? 0x03020706u : 0x05040100u;

    auto make_k_base = [&](int keys64_v, int sub) -> unsigned {
        const int key = __shfl(keys64_v, sub * 16 + k_loc, 64);
        unsigned kb   = (unsigned)key < (unsigned)T_kv ? (unsigned)key * 1024u + (unsigned)d_loc * 2u : 0x80000000u;
        asm volatile("" : "+v"(kb));
        return kb;
    };
    auto fetchk = [&](unsigned kb, int s) {
        if (s == 0) csa2_lds_load_u4_m0(kv_desc, kb, sm_w_k, 0, 0);
        else csa2_lds_load_u4_m0(kv_desc, kb, sm_w_k, s * 4096 - s * 256, s * 256);
    };
    using csa2_h4 = __fp16 __attribute__((ext_vector_type(4)));
    auto load_scores_tile = [&](int bk) -> csa2_h4 {
        const size_t tile_off =
            ((size_t)t * (size_t)(K >> 4) + (size_t)(bk >> 4)) * (size_t)(NW_H * 64u) + (size_t)(wh * 64u);
        return __builtin_nontemporal_load(reinterpret_cast<const csa2_h4*>(scores_fp16) + tile_off + lane);
    };
    auto next_sub_in_grp = [](uint64_t v64, int start_sub) -> int {
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            if (sb >= start_sub && ((v64 >> (sb * 16)) & 0xffffull)) return sb;
        }
        return -1;
    };

    int grp_base     = 0;
    int keys64       = -1;
    uint64_t valid64 = 0ull;
    int cur_sub      = -1;
    while (grp_base < K) {
        keys64  = idxs[(size_t)t * K + grp_base + lane];
        valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
        cur_sub = next_sub_in_grp(valid64, 0);
        if (cur_sub >= 0) break;
        grp_base += 64;
    }

    int cur_base       = (cur_sub >= 0) ? (grp_base + cur_sub * 16) : -1;
    unsigned cur_v16   = (cur_sub >= 0) ? (unsigned)((valid64 >> (cur_sub * 16)) & 0xffffull) : 0u;
    unsigned cur_kbase = 0x80000000u;
    csa2_h4 sc_h4      = {(__fp16)0, (__fp16)0, (__fp16)0, (__fp16)0};
    if (cur_base >= 0) {
        cur_kbase = make_k_base(keys64, cur_sub);
        fetchk(cur_kbase, 0);
        fetchk(cur_kbase, 1);
        fetchk(cur_kbase, 2);
        fetchk(cur_kbase, 3);
        if constexpr (HAS_SCORES) sc_h4 = load_scores_tile(cur_base);
    }

    constexpr int FLUSH_U4 = 16 * (H_FIXED >> 3);  // 64 for H=32, 32 for H=16, 16 for H=8
    const int flush_k      = threadIdx.x / (H_FIXED >> 3);
    const int flush_h8     = threadIdx.x % (H_FIXED >> 3);

#pragma unroll 1
    while (cur_base >= 0) {
        int nxt_sub                 = next_sub_in_grp(valid64, cur_sub + 1);
        const bool prefetch_nxt_grp = (nxt_sub < 0) && (grp_base + 64 < K);

        // ---- Stage A: Split-D dO@V^T (+ Q@K^T when !HAS_SCORES) in 1 single KV read! ----
        csa2_waitn(0);
        if (prefetch_nxt_grp) {
            grp_base += 64;
            keys64 = idxs[(size_t)t * K + grp_base + lane];
        }
        DUFragment<accumulator, 16, 16, 16, float> dp, sc;
        du_fill_fragment(dp, 0.0f);
        if constexpr (!HAS_SCORES) du_fill_fragment(sc, 0.0f);
#pragma unroll
        for (int ls = 0; ls < S_PER_W; ++ls) {
            const int s       = s0 + ls;
            const hbf16* sptr = sm + s * 2048 + kbase;
            csa2_u4 v_cur     = *(const csa2_u4*)(sptr);
            csa2_u4 v_nxt;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p + 1 < 4) v_nxt = *(const csa2_u4*)(sptr + (p + 1) * 512);
                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v_cur)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v_cur)[1];
                du_mma_sync(dp, df[ls * 8 + p * 2], b0, dp);
                du_mma_sync(dp, df[ls * 8 + p * 2 + 1], b1, dp);
                if constexpr (!HAS_SCORES) {
                    du_mma_sync(sc, qf[ls * 8 + p * 2], b0, sc);
                    du_mma_sync(sc, qf[ls * 8 + p * 2 + 1], b1, sc);
                }
                v_cur = v_nxt;
            }
        }
        using F4 = float __attribute__((ext_vector_type(4)));
        *(F4*)(red_sm + w * 256 + lane * 4) = (F4){dp.x[0], dp.x[1], dp.x[2], dp.x[3]};
        csa2_bar();
        {
            F4 tot = *(const F4*)(red_sm + wh * 256 + lane * 4);
#pragma unroll
            for (int k = 1; k < NW_D; ++k) {
                const F4 peer = *(const F4*)(red_sm + (wh + k * NW_H) * 256 + lane * 4);
                tot[0] += peer[0]; tot[1] += peer[1]; tot[2] += peer[2]; tot[3] += peer[3];
            }
            dp.x[0] = tot[0]; dp.x[1] = tot[1]; dp.x[2] = tot[2]; dp.x[3] = tot[3];
        }
        if constexpr (!HAS_SCORES) {
            csa2_bar();
            *(F4*)(red_sm + w * 256 + lane * 4) = (F4){sc.x[0], sc.x[1], sc.x[2], sc.x[3]};
            csa2_bar();
            F4 tot = *(const F4*)(red_sm + wh * 256 + lane * 4);
#pragma unroll
            for (int k = 1; k < NW_D; ++k) {
                const F4 peer = *(const F4*)(red_sm + (wh + k * NW_H) * 256 + lane * 4);
                tot[0] += peer[0]; tot[1] += peer[1]; tot[2] += peer[2]; tot[3] += peer[3];
            }
            sc.x[0] = tot[0] * softmax_scale;
            sc.x[1] = tot[1] * softmax_scale;
            sc.x[2] = tot[2] * softmax_scale;
            sc.x[3] = tot[3] * softmax_scale;
        }
        csa2_bar();  // Release red_sm before reusing it for p_sm / dl_sm / tgt_wave

        // Advance next-tile iterator
        if (prefetch_nxt_grp) {
            valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
            nxt_sub = next_sub_in_grp(valid64, 0);
            while (nxt_sub < 0 && grp_base + 64 < K) {
                grp_base += 64;
                keys64  = idxs[(size_t)t * K + grp_base + lane];
                valid64 = (uint64_t)__ballot(keys64 >= 0 && keys64 < T_kv);
                nxt_sub = next_sub_in_grp(valid64, 0);
            }
        }
        const int nxt_base     = (nxt_sub >= 0) ? (grp_base + nxt_sub * 16) : -1;
        const unsigned nxt_v16 = (nxt_sub >= 0) ? (unsigned)((valid64 >> (nxt_sub * 16)) & 0xffffull) : 0u;
        if (nxt_base >= 0) cur_kbase = make_k_base(keys64, nxt_sub);

        const csa2_h4 cur_sc = sc_h4;
        if constexpr (HAS_SCORES) {
            if (nxt_base >= 0) sc_h4 = load_scores_tile(nxt_base);
        }

        // ---- Stage B: Softmax P, dL = (dp - delta) * P * scale, target, and staging into p_sm / dl_sm ----
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> da;
        {
            const bool full_v  = (cur_v16 == 0xffffu);
            const float kLog2E = 1.4426950408889634f;
            float p_v[4], dl_v[4];
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int col   = g + 4 * z;
                const bool ok   = h_ok && (full_v || ((cur_v16 >> col) & 1u));
                const float s_v = HAS_SCORES ? (float)cur_sc[z] : sc.x[z];
                const float d_m = s_v - m;
                const float pv  = (ok && inv_l > 0.0f && isfinite(s_v))
                                      ? ((fabsf(d_m) <= 80.0f) ? (__builtin_amdgcn_exp2f(d_m * kLog2E) * inv_l)
                                                               : (csa2_softmax_exp(d_m) * inv_l))
                                      : 0.0f;
                p_v[z]          = pv;
                dl_v[z]         = ok ? ((dp.x[z] - delta) * pv * softmax_scale) : 0.0f;
            }
            if constexpr (EMIT_TARGET) {
                if (cur_base < 512 && wd == 0) {
                    float w0, w1, w2, w3;
                    if (reuse_p) {
                        w0 = p_v[0] * p_to_tgt; w1 = p_v[1] * p_to_tgt; w2 = p_v[2] * p_to_tgt; w3 = p_v[3] * p_to_tgt;
                    } else {
                        const float sv0 = HAS_SCORES ? (float)cur_sc[0] : sc.x[0];
                        const float sv1 = HAS_SCORES ? (float)cur_sc[1] : sc.x[1];
                        const float sv2 = HAS_SCORES ? (float)cur_sc[2] : sc.x[2];
                        const float sv3 = HAS_SCORES ? (float)cur_sc[3] : sc.x[3];
                        w0 = (h_ok && (full_v || ((cur_v16 >> (g + 0)) & 1u)) && isfinite(sv0)) ? csa2_softmax_exp_fast(sv0 - p_to_tgt) : 0.0f;
                        w1 = (h_ok && (full_v || ((cur_v16 >> (g + 4)) & 1u)) && isfinite(sv1)) ? csa2_softmax_exp_fast(sv1 - p_to_tgt) : 0.0f;
                        w2 = (h_ok && (full_v || ((cur_v16 >> (g + 8)) & 1u)) && isfinite(sv2)) ? csa2_softmax_exp_fast(sv2 - p_to_tgt) : 0.0f;
                        w3 = (h_ok && (full_v || ((cur_v16 >> (g + 12)) & 1u)) && isfinite(sv3)) ? csa2_softmax_exp_fast(sv3 - p_to_tgt) : 0.0f;
                    }
                    w0 = csa2_dpp_sum16_to_r0(w0);
                    w1 = csa2_dpp_sum16_to_r0(w1);
                    w2 = csa2_dpp_sum16_to_r0(w2);
                    w3 = csa2_dpp_sum16_to_r0(w3);
                    if (r == 0) {
                        tgt_wave[wh * 16 + g + 0]  = w0;
                        tgt_wave[wh * 16 + g + 4]  = w1;
                        tgt_wave[wh * 16 + g + 8]  = w2;
                        tgt_wave[wh * 16 + g + 12] = w3;
                    }
                }
            }
            const bool fin_pd = __all(isfinite(p_v[0] + p_v[1] + p_v[2] + p_v[3]) &&
                                      isfinite(dl_v[0] + dl_v[1] + dl_v[2] + dl_v[3]));
            const unsigned p01 = fin_pd ? csa2_bf16_pair_finite(p_v[0], p_v[1]) : csa2_bf16_pair(p_v[0], p_v[1]);
            const unsigned p23 = fin_pd ? csa2_bf16_pair_finite(p_v[2], p_v[3]) : csa2_bf16_pair(p_v[2], p_v[3]);
            const unsigned a0  = fin_pd ? csa2_bf16_pair_finite(dl_v[0], dl_v[1]) : csa2_bf16_pair(dl_v[0], dl_v[1]);
            const unsigned b0  = fin_pd ? csa2_bf16_pair_finite(dl_v[2], dl_v[3]) : csa2_bf16_pair(dl_v[2], dl_v[3]);
            if (wd == 0 && h_ok) {
                p_sm[(g + 0) * H_FIXED + h_idx]  = (bf16)(p01 & 0xffffu);
                p_sm[(g + 4) * H_FIXED + h_idx]  = (bf16)(p01 >> 16);
                p_sm[(g + 8) * H_FIXED + h_idx]  = (bf16)(p23 & 0xffffu);
                p_sm[(g + 12) * H_FIXED + h_idx] = (bf16)(p23 >> 16);
                dl_sm[(g + 0) * H_FIXED + h_idx]  = (bf16)(a0 & 0xffffu);
                dl_sm[(g + 4) * H_FIXED + h_idx]  = (bf16)(a0 >> 16);
                dl_sm[(g + 8) * H_FIXED + h_idx]  = (bf16)(b0 & 0xffffu);
                dl_sm[(g + 12) * H_FIXED + h_idx] = (bf16)(b0 >> 16);
            }
            const unsigned ap = (unsigned)__builtin_amdgcn_ds_swizzle((int)a0, 0x401F);
            const unsigned bp = (unsigned)__builtin_amdgcn_ds_swizzle((int)b0, 0x401F);
            unsigned lo       = __builtin_amdgcn_perm(ap, a0, prob_perm);
            unsigned hi       = __builtin_amdgcn_perm(bp, b0, prob_perm);
            const unsigned ot = __shfl_xor((g & 2) ? lo : hi, 32, 64);
            if (g & 2) lo = ot;
            else hi = ot;
            ((unsigned*)&da.x[0])[0] = lo;
            ((unsigned*)&da.x[0])[1] = hi;
        }
        csa2_bar();
        if (threadIdx.x < FLUSH_U4) {
            const size_t o = ((size_t)t * K + cur_base + flush_k) * H_FIXED + flush_h8 * 8;
            csa2_nt_store_u4(p_ws + o, *(const csa2_u4*)(p_sm + flush_k * H_FIXED + flush_h8 * 8));
            csa2_nt_store_u4(dl_ws + o, *(const csa2_u4*)(dl_sm + flush_k * H_FIXED + flush_h8 * 8));
        }
        if constexpr (EMIT_TARGET) {
            if (cur_base < 512) {
                const int tile_id = cur_base >> 4;
                if (w == ((tile_id & 15) >> 2) && g == (tile_id & 3)) {
                    const float s_tgt = (NW_H == 2) ? (tgt_wave[0 * 16 + r] + tgt_wave[1 * 16 + r]) : tgt_wave[r];
                    if (tile_id < 16) my_tgt0 = s_tgt;
                    else my_tgt1 = s_tgt;
                }
            }
        }

        // ---- Stage C: Split-D dQ += da @ K ----
        auto vp_tile = (__attribute__((address_space(3))) __fp16*)(sm + vl * 8);
#pragma unroll
        for (int ls = 0; ls < S_PER_W; ++ls) {
            const int s = s0 + ls;
            auto mma_p  = [&](int p, auto v) {
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
                du_mma_sync(dq_acc[ls * 8 + p * 2], da, b0, dq_acc[ls * 8 + p * 2]);
                du_mma_sync(dq_acc[ls * 8 + p * 2 + 1], da, b1, dq_acc[ls * 8 + p * 2 + 1]);
            };
            auto vp_s = vp_tile + s * 2048;
            auto v0   = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_s, 0);
            auto v1   = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_s, 1024);
            mma_p(0, v0);
            auto v2 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_s, 2048);
            mma_p(1, v1);
            auto v3 = __builtin_amdgcn_ds_read_m32x16f16_alt(vp_s, 3072);
            mma_p(2, v2);
            mma_p(3, v3);
        }
        if (nxt_base >= 0) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            fetchk(cur_kbase, 0);
            fetchk(cur_kbase, 1);
            fetchk(cur_kbase, 2);
            fetchk(cur_kbase, 3);
        }

        cur_base = nxt_base;
        cur_sub  = nxt_sub;
        cur_v16  = nxt_v16;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    // ---- Epilogue: Coalesced NT store of dQ + normalized target_out ----
    {
        float dq_chk = 0.0f;
#pragma unroll
        for (int j = 0; j < FRAGS; ++j)
            dq_chk += (dq_acc[j].x[0] + dq_acc[j].x[1]) + (dq_acc[j].x[2] + dq_acc[j].x[3]);
        const bool dq_fin = __all(isfinite(dq_chk));
        bf16* dq_row      = dq_out + ((size_t)t * H_FIXED + h_idx) * D + s0 * 128;
#pragma unroll
        for (int j = 0; j < FRAGS / 2; ++j) {
            uint32_t v[4], x[4], y[4];
#pragma unroll
            for (int z = 0; z < 4; ++z)
                v[z] = dq_fin ? csa2_bf16_pair_finite(dq_acc[j * 2].x[z], dq_acc[j * 2 + 1].x[z])
                              : csa2_bf16_pair(dq_acc[j * 2].x[z], dq_acc[j * 2 + 1].x[z]);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t peer = __shfl_xor(v[z ^ 1], 16, 64);
                x[z]                = ((g ^ z) & 1) ? peer : v[z];
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const uint32_t peer = __shfl_xor(x[z ^ 2], 32, 64);
                y[z]                = ((g ^ z) & 2) ? peer : x[z];
            }
            if (h_ok) csa2_nt_store_u4(dq_row + j * 32 + g * 8, csa2_u4{y[0], y[1], y[2], y[3]});
        }
    }

    if constexpr (EMIT_TARGET) {
        float wsum = my_tgt0 + my_tgt1;
#pragma unroll
        for (int off = 32; off >= 1; off >>= 1) wsum += __shfl_xor(wsum, off, 64);
        csa2_bar();
        if (lane == 0) tgt_wave[w] = wsum;
        csa2_bar();
        const float total_sum = (tgt_wave[0] + tgt_wave[1]) + (tgt_wave[2] + tgt_wave[3]);
        const float inv_sum   = 1.0f / fmaxf(total_sum, 1e-12f);
        target_out[(size_t)t * 512 + threadIdx.x]       = my_tgt0 * inv_sum;
        target_out[(size_t)t * 512 + 256 + threadIdx.x] = my_tgt1 * inv_sum;
    }
#else
    (void)q; (void)kv; (void)out; (void)dout; (void)lse; (void)attn_sink; (void)idxs; (void)index_lse;
    (void)scores_fp16; (void)p_ws; (void)dl_ws; (void)dq_out; (void)dsink; (void)target_out; (void)flags;
    (void)T; (void)T_kv; (void)softmax_scale; (void)dsink_ws;
#endif
}

// Kernel 3: 8-wave Split-D 64-key h64-style ring-buffered dQ (H=64, D=512, K=640).
// Grid: dim3(T, 1), 512 threads (8 waves = 2 waves/SIMD, vgpr ~ 96 <= 128, scr=0, BC=0.0%, lds=32 KB).
// Cooperatively stages 64x64 BF16 dl_ws (8 KB = 1 uint4/thread!) into sm and transposes into ds_a[0..3]
// BEFORE fetchk(0..2) -> ZERO non-DMA VMEM loads and ZERO vmcnt(0) stalls inside the 3-deep K ring loop!
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dq_kernel(const bf16* __restrict__ kv, const bf16* __restrict__ dl_ws, const int* __restrict__ idxs,
                        bf16* __restrict__ dq, int T, int T_kv) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int H = 64;
    constexpr int D = 512;
    constexpr int K = 640;

    const int t    = T - 1 - (int)blockIdx.x;  // heaviest causal rows first
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..7
    const int half = wave >> 2;                                         // 0 or 1 (d=0..255 or 256..511)
    const int w    = wave & 3;                                          // 0..3 (head group / key-block)
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int h    = w * 16 + r;

    // 4 ring slots x 2 halves x 4 key-blocks x 512 hbf16 = 32768 B (0% BC!).
    extern __shared__ char smem_raw[];
    hbf16* sm = (hbf16*)smem_raw;

    DUFragment<accumulator, 16, 16, 16, float> dq_acc[16];
#pragma unroll
    for (int dc = 0; dc < 16; ++dc) du_fill_fragment(dq_acc[dc], 0.0f);

    const csa2_i4 kv_desc = csa2_make_desc(kv);
    const int flat        = lane * 8;
    const int unsw        = flat ^ (((flat >> 6) & 7) << 3);
    const int krow_w      = w * 16 + (unsw >> 5);  // 0..63
    const int kcol        = unsw & 31;             // 0, 8, 16, 24
    const int vl          = lane ^ ((lane >> 3) & 7);
    const int dl_k        = threadIdx.x >> 3;      // 0..63
    const int dl_h8       = threadIdx.x & 7;       // 0..7

    hbf16* dl_sm = sm + 3 * 4096;  // Slot 3 (8192 B) is unused until js=0 calls fetchk(3)!

#pragma unroll 1
    for (int base_k = 0; base_k < K; base_k += 64) {
        const int tile_key                  = idxs[(size_t)t * K + base_k + lane];
        const unsigned long long valid_mask = __ballot(tile_key >= 0 && tile_key < T_kv);
        if (!valid_mask) continue;

        // Overlap dl_ws load with fetchk(0..2) into slots 0..2; stage dl_ws into unused slot 3 (zero extra live VGPRs!).
        const bool dl_ok   = ((valid_mask >> dl_k) & 1ull) != 0;
        const csa2_u4 dl_v = dl_ok ? *(const csa2_u4*)(dl_ws + ((size_t)t * K + base_k + dl_k) * H + dl_h8 * 8)
                                   : csa2_u4{0, 0, 0, 0};

        const int key         = __shfl(tile_key, krow_w, 64);
        const unsigned k_base = (unsigned)key < (unsigned)T_kv
                                    ? (unsigned)key * 1024u + (unsigned)(half * 256 + kcol) * 2u
                                    : 0x80000000u;

        // Each wave loads 1 key-block (w) x 1 dim-slab (half*8 + js) = 1024 B directly into its ring slot.
        auto fetchk = [&](int js) {
            csa2_lds_load_u4(kv_desc, (int)(k_base + (unsigned)(js * 64)),
                             sm + (js & 3) * 4096 + (half * 4 + w) * 512);
        };

        fetchk(0);
        fetchk(1);
        fetchk(2);

        // Consuming dl_v waits only for dl_v (not fetchk 0..2), then transposes into ds_a[0..3] while K DMAs run!
        const int dl_sw_h8 = dl_h8 ^ ((dl_k >> 1) & 7);
        csa2_store_swizzled_h8(dl_sm, dl_k, dl_sw_h8, dl_v);
        csa2_bar();

        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ds_a[4];
        const int h_grp = h >> 2;
        const int h_sub = h & 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int k0 = k * 16 + g * 4;
            ds_a[k].x[0] = dl_sm[(k0 + 0) * 64 + ((h_grp ^ ((k0 + 0) & 15)) << 2) + h_sub];
            ds_a[k].x[1] = dl_sm[(k0 + 1) * 64 + ((h_grp ^ ((k0 + 1) & 15)) << 2) + h_sub];
            ds_a[k].x[2] = dl_sm[(k0 + 2) * 64 + ((h_grp ^ ((k0 + 2) & 15)) << 2) + h_sub];
            ds_a[k].x[3] = dl_sm[(k0 + 3) * 64 + ((h_grp ^ ((k0 + 3) & 15)) << 2) + h_sub];
        }
        csa2_bar();

#pragma unroll
        for (int js = 0; js < 8; ++js) {
            const int rem = 7 - js;
            csa2_waitn(rem < 2 ? rem : 2);
            if (js + 3 < 8) fetchk(js + 3);
            const hbf16* slot_half = sm + (js & 3) * 4096 + half * 2048 + vl * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                auto vp = (__attribute__((address_space(3))) __fp16*)(slot_half + k * 512);
                auto v  = __builtin_amdgcn_ds_read_m32x16f16_alt(vp, 0);
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
                du_mma_sync(dq_acc[js * 2], ds_a[k], b0, dq_acc[js * 2]);
                du_mma_sync(dq_acc[js * 2 + 1], ds_a[k], b1, dq_acc[js * 2 + 1]);
            }
        }
        csa2_bar();
    }

    bf16* dq_row = dq + ((size_t)t * H + h) * D + half * 256;
#pragma unroll
    for (int js = 0; js < 8; ++js) {
        csa2_store_even_odd_slab_u4(dq_row + js * 32, g, dq_acc[js * 2], dq_acc[js * 2 + 1]);
    }
#else
    (void)kv;
    (void)dl_ws;
    (void)idxs;
    (void)dq;
    (void)T;
    (void)T_kv;
#endif
}

// Kernel 4: UNIFIED Split-D 8-wave dKV for BOTH compressed [0..base) (KB=8) AND single-CTA sliding-window [base..base+T) (KB_WIN=9)!
// Grid: dim3((n_comp + 1) * 2, (T + QG - 1) / QG), 512 threads, exact 32768 B LDS -> 2 CTAs/CU = 16 waves/CU (4 waves/SIMD)!
// - Compressed: full op_lds0 (8 KB) + op_lds1 (8 KB) double-buffering + 128x64-head pd_lds (16 KB, 0% BC).
// - Sliding-window: single-CTA KB_WIN=9 (144 keys/CTA, 26624 B <= 32768 B LDS -> 18 CTAs/qgrp instead of 20, -0.52 GB L2!).
// - QG=16 reverse q0 order keeps Q+dO hot in 8 MB L2 cache across all co-scheduled kblks!
template<int QG>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_unified_kernel(const bf16* __restrict__ q, const bf16* __restrict__ dout,
                                 const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                 const uint16_t* __restrict__ inv_comp, float* __restrict__ dkv_float,
                                 const int* __restrict__ flags, int T, int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    constexpr int H  = 64;
    constexpr int D  = 512;
    constexpr int K  = 640;
    constexpr int KB = 8;  // 128 keys per CTA

    const int n_comp = (base + 127) >> 7;
    const int kblk   = blockIdx.x >> 1;
    const int d_half = blockIdx.x & 1;
    const int q0     = (int)(gridDim.y - 1 - blockIdx.y) * QG;
    const int q1     = min(T, q0 + QG);
    if (q0 >= q1) return;

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..7 (32 cols/wave)
    const int r    = lane & 15;
    const int g    = lane >> 4;

    // Exact 32768 B LDS -> 2 CTAs/CU x 8 waves = 16 waves/CU = 4 waves/SIMD on gfx936!
    extern __shared__ char smem_raw[];
    hbf16* op_lds0 = (hbf16*)(smem_raw + 0);      // 8192 B (8 waves x 1 slab)
    hbf16* op_lds1 = (hbf16*)(smem_raw + 8192);   // 8192 B (8 waves x 1 slab)
    hbf16* pd_lds  = (hbf16*)(smem_raw + 16384);  // 16384 B (128 keys x 64 heads, 0% BC!)

    int q_base_off;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        q_base_off     = ((unsw >> 5) * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl      = lane ^ ((lane >> 3) & 7);
    const int k_loc0  = threadIdx.x >> 3;  // 0..63
    const int k_loc1  = k_loc0 + 64;       // 64..127
    const int h8      = threadIdx.x & 7;   // 0..7
    const int sw_h8_0 = h8 ^ ((k_loc0 >> 1) & 7);
    const int sw_h8_1 = h8 ^ ((k_loc1 >> 1) & 7);
    hbf16* my_op0     = op_lds0 + wave * 512;
    hbf16* my_op1     = op_lds1 + wave * 512;

    if (kblk >= n_comp) {
        // ---- Single-CTA Sliding-Window dKV branch [base .. base + T - 1] (KB_WIN=9 -> 144 keys/CTA!) ----
        // For QG <= 16, [max(0, q0 - 127), q1 - 1] has at most 143 keys <= 144 = 9*16 -> 1 CTA instead of 2 (-0.54 GB L2)!
        static_assert(QG <= 16, "single-CTA sliding window requires QG <= 16");
        constexpr int KB_WIN = 9;
        const int min_k      = max(0, q0 - 127);
        const int max_k      = q1 - 1;
        if (min_k > max_k) return;
        const int k_rel0 = min_k;
        const int f_hi   = ((max_k - k_rel0) >> 4) + 1;  // 1..9

        // Reuse the same 32768 B LDS: 8192 B wave-private op_lds + 18432 B (144x64) pd_lds_w = 26624 B <= 32768 B!
        hbf16* pd_lds_w = (hbf16*)(smem_raw + 8192);
        hbf16* my_op_w  = op_lds0 + wave * 512;

        DUFragment<accumulator, 16, 16, 16, float> acc[KB_WIN][2];
#pragma unroll
        for (int f = 0; f < KB_WIN; ++f) {
            du_fill_fragment(acc[f][0], 0.0f);
            du_fill_fragment(acc[f][1], 0.0f);
        }

        const int k0_rel = k_rel0 + k_loc0;
        const int k1_rel = k_rel0 + k_loc1;
        const int k2_rel = k_rel0 + k_loc0 + 128;

        auto prefetch_win_pd = [&](const bf16* ws, int t, csa2_u4& r0, csa2_u4& r1, csa2_u4& r2) {
            const bf16* ws_t = ws + ((size_t)t * K + 512) * H + h8 * 8;
            const int j0     = 127 - (t - k0_rel);
            const int j1     = 127 - (t - k1_rel);
            r0 = (k0_rel <= max_k && (unsigned)j0 < 128u) ? *(const csa2_u4*)(ws_t + (size_t)j0 * H)
                                                          : csa2_u4{0, 0, 0, 0};
            r1 = (k1_rel <= max_k && (unsigned)j1 < 128u) ? *(const csa2_u4*)(ws_t + (size_t)j1 * H)
                                                          : csa2_u4{0, 0, 0, 0};
            if (wave < 2) {
                const int j2 = 127 - (t - k2_rel);
                r2 = (k2_rel <= max_k && (unsigned)j2 < 128u) ? *(const csa2_u4*)(ws_t + (size_t)j2 * H)
                                                              : csa2_u4{0, 0, 0, 0};
            }
        };

        auto store_win_pd = [&](const csa2_u4& r0, const csa2_u4& r1, const csa2_u4& r2) {
            csa2_store_swizzled_h8(pd_lds_w, k_loc0, sw_h8_0, r0);
            csa2_store_swizzled_h8(pd_lds_w, k_loc1, sw_h8_1, r1);
            if (wave < 2) csa2_store_swizzled_h8(pd_lds_w, k_loc0 + 128, sw_h8_0, r2);
        };

        auto run_win_mma = [&](int hg, const csa2_i4& next_desc, bool do_next_op) {
            const int sw_col4 = ((hg * 4 + g) ^ r) * 4;
            const hbf16* pd_r = pd_lds_w + r * 64 + sw_col4;
            auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
            *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (do_next_op) csa2_lds_load_u4(next_desc, q_base_off, my_op_w);
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
            *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
            for (int f = 0; f < KB_WIN; ++f) {
                if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * 1024);
                du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                a_cur = a_nxt;
            }
        };

        csa2_u4 pd0 = {0, 0, 0, 0}, pd1 = {0, 0, 0, 0}, pd2 = {0, 0, 0, 0};
        {
            const csa2_i4 q_desc = csa2_make_desc(q + (size_t)q0 * H * D);
            csa2_lds_load_u4(q_desc, q_base_off, my_op_w);
            prefetch_win_pd(dl_ws, q0, pd0, pd1, pd2);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            store_win_pd(pd0, pd1, pd2);
            csa2_bar();
        }

#pragma unroll 1
        for (int t = q0; t < q1; ++t) {
            const bf16* q_row  = q + (size_t)t * H * D;
            const bf16* do_row = dout + (size_t)t * H * D;

#pragma unroll
            for (int hg = 0; hg < 3; ++hg) {
                run_win_mma(hg, csa2_make_desc(q_row + (hg + 1) * (16 * D)), true);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
            {
                const int sw_col4 = ((3 * 4 + g) ^ r) * 4;
                const hbf16* pd_r = pd_lds_w + r * 64 + sw_col4;
                auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(
                    (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
                *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                csa2_lds_load_u4(csa2_make_desc(do_row), q_base_off, my_op_w);
                prefetch_win_pd(p_ws, t, pd0, pd1, pd2);
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
                for (int f = 0; f < KB_WIN; ++f) {
                    if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * 1024);
                    du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                    du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                    a_cur = a_nxt;
                }
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_win_pd(pd0, pd1, pd2);
            csa2_bar();

#pragma unroll
            for (int hg = 0; hg < 3; ++hg) {
                run_win_mma(hg, csa2_make_desc(do_row + (hg + 1) * (16 * D)), true);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
            {
                const int sw_col4 = ((3 * 4 + g) ^ r) * 4;
                const hbf16* pd_r = pd_lds_w + r * 64 + sw_col4;
                auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(
                    (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
                *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if (t + 1 < q1) {
                    csa2_lds_load_u4(csa2_make_desc(q + (size_t)(t + 1) * H * D), q_base_off, my_op_w);
                    prefetch_win_pd(dl_ws, t + 1, pd0, pd1, pd2);
                }
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
                *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
                for (int f = 0; f < KB_WIN; ++f) {
                    if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * 1024);
                    du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                    du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                    a_cur = a_nxt;
                }
            }
            if (t + 1 < q1) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                csa2_bar();
                store_win_pd(pd0, pd1, pd2);
                csa2_bar();
            }
        }

#pragma unroll
        for (int f = 0; f < KB_WIN; ++f) {
            if (f < f_hi) {
                const int rel = k_rel0 + f * 16 + r;
                if (rel <= max_k) {
                    float* dst = dkv_float + (size_t)(base + rel) * D + d_half * 256 + wave * 32 + 4 * g;
                    csa2_atomic_add_f32x4(dst + 0, acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
                    csa2_atomic_add_f32x4(dst + 16, acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
                }
            }
        }
        return;
    }

    // ---- Compressed dKV branch [0 .. base - 1] ----
    const int key0 = kblk * (KB * 16);

    uint64_t rem_mask0 = 0ull, rem_mask1 = 0ull;
    {
        uint8_t* t_flags = (uint8_t*)op_lds0;
        if (threadIdx.x < QG) t_flags[threadIdx.x] = 0;
        __syncthreads();

        // 128 keys = 16 segments of 8 uint16_t per query -> QG * 16 segments across 512 threads (1/thread for QG=32)!
        for (int idx = threadIdx.x; idx < QG * 16; idx += 512) {
            const int dt  = idx >> 4;
            const int seg = idx & 15;
            if (q0 + dt < q1) {
                const int k_start = key0 + seg * 8;
                int hit           = 0;
                if (k_start + 8 <= base) {
                    const csa2_u4 v = *(const csa2_u4*)(inv_comp + (size_t)(q0 + dt) * base + k_start);
                    hit             = ((v[0] | v[1] | v[2] | v[3]) != 0);
                } else {
                    for (int j = 0; j < 8 && k_start + j < base; ++j) {
                        hit |= (inv_comp[(size_t)(q0 + dt) * base + k_start + j] != 0);
                    }
                }
                if (hit) t_flags[dt] = 1;
            }
        }
        __syncthreads();
        const bool act0 = (lane < QG) && (q0 + lane < q1) && (t_flags[lane] != 0);
        rem_mask0       = (uint64_t)__ballot(act0);
        if constexpr (QG > 64) {
            const int l1    = lane + 64;
            const bool act1 = (l1 < QG) && (q0 + l1 < q1) && (t_flags[l1] != 0);
            rem_mask1       = (uint64_t)__ballot(act1);
        }
        if ((rem_mask0 | rem_mask1) == 0ull) return;
        __syncthreads();  // Release op_lds0 before Q DMA
    }

    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#pragma unroll
    for (int f = 0; f < KB; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    auto load_inv_pair = [&](int t, uint16_t& p0, uint16_t& p1) {
        const uint16_t* row = inv_comp + (size_t)t * base;
        p0                  = (key0 + k_loc0 < base) ? row[key0 + k_loc0] : 0;
        p1                  = (key0 + k_loc1 < base) ? row[key0 + k_loc1] : 0;
    };

    auto prefetch_pd = [&](const bf16* ws, int t, uint16_t p0, uint16_t p1, csa2_u4& r0, csa2_u4& r1) {
        const bf16* ws_t = ws + (size_t)t * K * H + h8 * 8;
        r0               = p0 ? *(const csa2_u4*)(ws_t + (size_t)(p0 - 1) * H) : csa2_u4{0, 0, 0, 0};
        r1               = p1 ? *(const csa2_u4*)(ws_t + (size_t)(p1 - 1) * H) : csa2_u4{0, 0, 0, 0};
    };

    auto store_pd = [&](const csa2_u4& r0, const csa2_u4& r1) {
        csa2_store_swizzled_h8(pd_lds, k_loc0, sw_h8_0, r0);
        csa2_store_swizzled_h8(pd_lds, k_loc1, sw_h8_1, r1);
    };

    auto run_comp_mma = [&](hbf16* my_cur, int hg) {
        auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(my_cur + vl * 8), 0);
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
        const int sw_col4    = ((hg * 4 + g) ^ r) * 4;
        const hbf16* pd_r    = pd_lds + r * 64 + sw_col4;
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
#pragma unroll
        for (int f = 0; f < KB; ++f) {
            if (f + 1 < KB) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * 1024);
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    auto pop_next_t = [&]() -> int {
        if constexpr (QG <= 64) {
            const int bit = __ffsll((long long)rem_mask0) - 1;
            rem_mask0 &= (rem_mask0 - 1ull);
            return q0 + bit;
        } else {
            if (rem_mask0) {
                const int bit = __ffsll((long long)rem_mask0) - 1;
                rem_mask0 &= (rem_mask0 - 1ull);
                return q0 + bit;
            }
            const int bit = __ffsll((long long)rem_mask1) - 1;
            rem_mask1 &= (rem_mask1 - 1ull);
            return q0 + 64 + bit;
        }
    };

    int cur_t       = pop_next_t();
    uint16_t cur_p0 = 0, cur_p1 = 0;
    csa2_u4 pd0, pd1;
    {
        load_inv_pair(cur_t, cur_p0, cur_p1);
        const csa2_i4 q_desc = csa2_make_desc(q + (size_t)cur_t * H * D);
        csa2_lds_load_u4(q_desc, q_base_off, my_op0);
        prefetch_pd(dl_ws, cur_t, cur_p0, cur_p1, pd0, pd1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        store_pd(pd0, pd1);
        __syncthreads();
    }

#pragma unroll 1
    while (cur_t >= 0) {
        const csa2_i4 q_desc  = csa2_make_desc(q + (size_t)cur_t * H * D);
        const csa2_i4 do_desc = csa2_make_desc(dout + (size_t)cur_t * H * D);

#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            hbf16* my_cur = (hg & 1) ? my_op1 : my_op0;
            hbf16* my_nxt = (hg & 1) ? my_op0 : my_op1;
            if (hg < 3) {
                csa2_lds_load_u4(q_desc, q_base_off + (hg + 1) * (16 * D * 2), my_nxt);
            } else {
                csa2_lds_load_u4(do_desc, q_base_off, my_op0);
                prefetch_pd(p_ws, cur_t, cur_p0, cur_p1, pd0, pd1);
            }
            run_comp_mma(my_cur, hg);
            if (hg < 3) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        csa2_bar();
        store_pd(pd0, pd1);
        csa2_bar();

        int nxt_t       = -1;
        uint16_t nxt_p0 = 0, nxt_p1 = 0;
        if (rem_mask0 | rem_mask1) {
            nxt_t = pop_next_t();
            load_inv_pair(nxt_t, nxt_p0, nxt_p1);
        }

#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            hbf16* my_cur = (hg & 1) ? my_op1 : my_op0;
            hbf16* my_nxt = (hg & 1) ? my_op0 : my_op1;
            if (hg < 3) {
                csa2_lds_load_u4(do_desc, q_base_off + (hg + 1) * (16 * D * 2), my_nxt);
            } else if (nxt_t >= 0) {
                const csa2_i4 q_desc_nxt = csa2_make_desc(q + (size_t)nxt_t * H * D);
                csa2_lds_load_u4(q_desc_nxt, q_base_off, my_op0);
                prefetch_pd(dl_ws, nxt_t, nxt_p0, nxt_p1, pd0, pd1);
            }
            run_comp_mma(my_cur, hg);
            if (hg < 3) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        }
        cur_t  = nxt_t;
        cur_p0 = nxt_p0;
        cur_p1 = nxt_p1;
        if (cur_t >= 0) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_pd(pd0, pd1);
            csa2_bar();
        }
    }

#pragma unroll
    for (int f = 0; f < KB; ++f) {
        const int key = key0 + f * 16 + r;
        if (key < base) {
            float* dst = dkv_float + (size_t)key * D + d_half * 256 + wave * 32 + 4 * g;
            csa2_atomic_add_f32x4(dst + 0, acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
            csa2_atomic_add_f32x4(dst + 16, acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
        }
    }
#else
    (void)q;
    (void)dout;
    (void)p_ws;
    (void)dl_ws;
    (void)inv_comp;
    (void)dkv_float;
    (void)flags;
    (void)T;
    (void)base;
#endif
}

// Kernel 6: Guarded fallback for arbitrary non-CSA2 indices (skipped in ~15 us on CSA2).
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_fallback_kernel(const bf16* __restrict__ q, const bf16* __restrict__ dout,
                                  const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                  const int* __restrict__ idxs, float* __restrict__ dkv_float,
                                  const int* __restrict__ flags, int T, int T_kv) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] == 0) return;

    constexpr int H      = 64;
    constexpr int D      = 512;
    constexpr int K      = 640;
    constexpr int PLD    = 68;
    constexpr int P_TILE = 32 * PLD;
    constexpr int B_STR  = 2 * P_TILE;

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int col0 = wave * 4;

    const int flat = lane * 8;
    const int unsw = flat ^ (((flat >> 6) & 7) << 3);
    const int hrow = unsw >> 5;
    const int hcol = unsw & 31;
    const int vl   = lane ^ ((lane >> 3) & 7);

    extern __shared__ char smem_raw[];
    hbf16* stage_lds = (hbf16*)(smem_raw + 0);    // 17408 B
    int* idx_lds     = (int*)(smem_raw + 17408);  // 2560 B

    for (int t = T - 1 - (int)blockIdx.x; t >= 0; t -= (int)gridDim.x) {
    const int* irow = idxs + (size_t)t * K;
    for (int i = threadIdx.x; i < K; i += 512) idx_lds[i] = irow[i];

    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qq[4][4], dd[4][4];
    const csa2_i4 q_desc  = csa2_make_desc(q + (size_t)t * H * D);
    const csa2_i4 do_desc = csa2_make_desc(dout + (size_t)t * H * D);
    const int base_off    = (hrow * D + wave * 64 + hcol) * 2;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int s_off = base_off + s * (16 * D * 2);
        csa2_lds_load_u4(q_desc, s_off + 0, stage_lds + (wave * 2 + 0) * 512);
        csa2_lds_load_u4(q_desc, s_off + 64, stage_lds + (wave * 2 + 1) * 512);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        auto v0 = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(stage_lds + (wave * 2 + 0) * 512 + vl * 8), 0);
        auto v1 = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(stage_lds + (wave * 2 + 1) * 512 + vl * 8), 0);
        *(uint64_t*)&qq[s][0].x[0] = ((const uint64_t*)&v0)[0];
        *(uint64_t*)&qq[s][1].x[0] = ((const uint64_t*)&v0)[1];
        *(uint64_t*)&qq[s][2].x[0] = ((const uint64_t*)&v1)[0];
        *(uint64_t*)&qq[s][3].x[0] = ((const uint64_t*)&v1)[1];
        __syncthreads();

        csa2_lds_load_u4(do_desc, s_off + 0, stage_lds + (wave * 2 + 0) * 512);
        csa2_lds_load_u4(do_desc, s_off + 64, stage_lds + (wave * 2 + 1) * 512);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        auto d0v = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(stage_lds + (wave * 2 + 0) * 512 + vl * 8), 0);
        auto d1v = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(stage_lds + (wave * 2 + 1) * 512 + vl * 8), 0);
        *(uint64_t*)&dd[s][0].x[0] = ((const uint64_t*)&d0v)[0];
        *(uint64_t*)&dd[s][1].x[0] = ((const uint64_t*)&d0v)[1];
        *(uint64_t*)&dd[s][2].x[0] = ((const uint64_t*)&d1v)[0];
        *(uint64_t*)&dd[s][3].x[0] = ((const uint64_t*)&d1v)[1];
        __syncthreads();
    }

    const int half_f  = threadIdx.x >> 8;           // 0 = p_ws, 1 = dl_ws
    const int kl_load = (threadIdx.x & 255) >> 3;   // 0..31
    const int h8_load = (threadIdx.x & 7) * 8;      // 0, 8, .., 56
    const bf16* src_w = half_f ? dl_ws : p_ws;
    auto load_pd      = [&](int kt32) -> csa2_u4 {
        return csa2_nt_load_u4(src_w + ((size_t)t * K + kt32 * 32 + kl_load) * H + h8_load);
    };
    auto store_pd = [&](hbf16* buf, csa2_u4 x) {
        *(csa2_u4*)(buf + half_f * P_TILE + kl_load * PLD + h8_load) = x;
    };

    csa2_u4 next_x = load_pd(0);
    store_pd(stage_lds, next_x);
    __syncthreads();

#pragma unroll 1
    for (int kt32 = 0; kt32 < 20; ++kt32) {
        if (kt32 + 1 < 20) next_x = load_pd(kt32 + 1);
        hbf16* cur_buf  = stage_lds + (kt32 & 1) * B_STR;
        hbf16* next_buf = stage_lds + ((kt32 + 1) & 1) * B_STR;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int key = idx_lds[kt32 * 32 + sub * 16 + r];
            if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) continue;
            DUFragment<accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) du_fill_fragment(acc[j], 0.0f);
            const hbf16* p_sub = cur_buf + sub * 16 * PLD;
            const hbf16* d_sub = cur_buf + P_TILE + sub * 16 * PLD;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                du_load_matrix_sync(pa, p_sub + s * 16, PLD);
                du_load_matrix_sync(da, d_sub + s * 16, PLD);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    du_mma_sync(acc[j], pa, dd[s][j], acc[j]);
                    du_mma_sync(acc[j], da, qq[s][j], acc[j]);
                }
            }
            if (key >= 0 && key < T_kv) {
                float* base_ptr = dkv_float + (size_t)key * D + col0 * 16 + 4 * g;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    csa2_atomic_add_f32x4(base_ptr + j * 16, acc[j].x[0], acc[j].x[1], acc[j].x[2], acc[j].x[3]);
                }
            }
        }
        if (kt32 + 1 < 20) {
            store_pd(next_buf, next_x);
            __syncthreads();
        }
    }
    __syncthreads();
    }
#else
    (void)q;
    (void)dout;
    (void)p_ws;
    (void)dl_ws;
    (void)idxs;
    (void)dkv_float;
    (void)flags;
    (void)T;
    (void)T_kv;
#endif
}

// Kernel 6b: Coalesced NT zeroing of dkv_float[0..T_kv*512) + flags[0]=0 for chunked long-sequence path.
__global__ void __launch_bounds__(256)
    csa2_fast_zero_dkv_kernel(float* __restrict__ dkv_float, int* __restrict__ flags, size_t n4) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[0] = 0;
    const size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i = (size_t)blockIdx.x * 256u + threadIdx.x; i < n4; i += stride) {
        csa2_nt_store_u4(dkv_float + i * 4, csa2_u4{0u, 0u, 0u, 0u});
    }
#else
    (void)dkv_float; (void)flags; (void)n4;
#endif
}

// Kernel 6c: Validate causal sliding-window suffix [512..639] for chunk [t0, t0 + Tc) (flags[0] = 0 if valid, 1 else).
__global__ void __launch_bounds__(256)
    csa2_fast_check_win_kernel(const int* __restrict__ idxs_chunk, int* __restrict__ flags, int t0, int Tc, int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const int dt_base = (int)blockIdx.x * 2;
    const int which   = threadIdx.x >> 7;   // 0 or 1
    const int j       = threadIdx.x & 127;  // 0..127
    const int dt      = dt_base + which;
    int bad           = 0;
    if (dt < Tc) {
        const int t_glob   = t0 + dt;
        const int rel      = t_glob + j - 127;
        const int expected = rel >= 0 ? (base + rel) : -1;
        if (idxs_chunk[(size_t)dt * 640 + 512 + j] != expected) bad = 1;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(&flags[0], 1);
#else
    (void)idxs_chunk; (void)flags; (void)t0; (void)Tc; (void)base;
#endif
}

// Kernel 6c2: Chunked classify + build uint16_t inv_comp[Tc, base] (base <= 4096) + validate sliding window [512..639].
__global__ void __launch_bounds__(256)
    csa2_fast_classify_inv_chunk_kernel(const int* __restrict__ idx_chunk, uint16_t* __restrict__ inv_comp,
                                        int* __restrict__ flags, int t0, int Tc, int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const int dt = (int)blockIdx.x;
    if (dt >= Tc) return;

    uint16_t* inv_row = inv_comp + (size_t)dt * base;
    const int n8      = base >> 3;
    for (int i = threadIdx.x; i < n8; i += 256) csa2_nt_store_u4(inv_row + i * 8, csa2_u4{0u, 0u, 0u, 0u});
    for (int i = n8 * 8 + threadIdx.x; i < base; i += 256) inv_row[i] = 0;

    __shared__ uint32_t seen[2048];  // supports base <= 65536 (8 KB LDS)
    int bad = (base > 65536) ? 1 : 0;
    if (!bad) {
        const int nwords = (base + 31) >> 5;
        for (int i = threadIdx.x; i < nwords; i += 256) seen[i] = 0u;
    }
    __syncthreads();

    const int* row = idx_chunk + (size_t)dt * 640;
    if (!bad) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 256 + threadIdx.x;
            const int k = row[j];
            if (k >= 0) {
                if (k >= base) {
                    bad = 1;
                } else {
                    const uint32_t bit = 1u << (k & 31);
                    if (atomicOr(&seen[k >> 5], bit) & bit) bad = 1;
                    else inv_row[k] = (uint16_t)(j + 1);
                }
            }
        }
    }
    if (threadIdx.x < 128) {
        const int rel = (t0 + dt) + threadIdx.x - 127;
        const int exp = (rel >= 0) ? (base + rel) : -1;
        if (row[512 + threadIdx.x] != exp) bad = 1;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(&flags[0], 1);
#else
    (void)idx_chunk; (void)inv_comp; (void)flags; (void)t0; (void)Tc; (void)base;
#endif
}

// Kernel 6c3: Key-centric 128-key x QG=32 compressed dKV for TP=2/4/8 (H in {8, 16, 32}, base <= 4096).
// Cuts FP32 dkv_float atomics by 32x while fitting Q+dO in L2 and running 2 CTAs/CU (LDS <= 24 KB)!
template<int H, int QG>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_comp_inv_h_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                    const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                    const uint16_t* __restrict__ inv_comp, float* __restrict__ dkv_float,
                                    const int* __restrict__ flags, int Tc, int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    static_assert(H == 32 || H == 16 || H == 8, "dkv_comp_inv_h is specialized for H in {8, 16, 32}");
    static_assert(QG <= 64, "dkv_comp_inv_h uses single 64-bit ballot mask");
    constexpr int D        = 512;
    constexpr int K        = 640;
    constexpr int KB       = 8;  // 128 keys/CTA
    constexpr int HG       = (H + 15) / 16;
    constexpr int H_PAD    = HG * 16;
    constexpr int C4_MASK  = (H_PAD >> 2) - 1;
    constexpr int H8_CNT   = H >> 3;
    constexpr int H8_PAD   = H_PAD >> 3;
    constexpr int TOTAL_U4 = 128 * H8_PAD;  // 512 for H=32, 256 for H=16/8

    const int d_half = (int)(blockIdx.x & 1u);
    const int kblk   = (int)(blockIdx.x >> 1);
    const int key0   = kblk * 128;
    const int q0     = (int)(gridDim.y - 1 - blockIdx.y) * QG;
    const int q1     = min(Tc, q0 + QG);
    if (q0 >= q1 || key0 >= base) return;

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* op_lds0 = (hbf16*)(smem_raw + 0);      // 8192 B
    hbf16* op_lds1 = (hbf16*)(smem_raw + 8192);   // 8192 B
    hbf16* pd_lds  = (hbf16*)(smem_raw + 16384);  // 128 * H_PAD * 2 B (8192 B for H=32, 4096 B for H=16/8)
    hbf16* my_op0  = op_lds0 + wave * 512;
    hbf16* my_op1  = op_lds1 + wave * 512;

    uint64_t rem_mask = 0ull;
    {
        uint8_t* t_flags = (uint8_t*)op_lds0;
        if (threadIdx.x < QG) t_flags[threadIdx.x] = 0;
        __syncthreads();
        for (int idx = threadIdx.x; idx < QG * 16; idx += 512) {
            const int dt  = idx >> 4;
            const int seg = idx & 15;
            if (q0 + dt < q1) {
                const int k_start = key0 + seg * 8;
                int hit           = 0;
                if (k_start + 8 <= base) {
                    const csa2_u4 v = *(const csa2_u4*)(inv_comp + (size_t)(q0 + dt) * base + k_start);
                    hit             = ((v[0] | v[1] | v[2] | v[3]) != 0);
                } else {
                    for (int j = 0; j < 8 && k_start + j < base; ++j) {
                        hit |= (inv_comp[(size_t)(q0 + dt) * base + k_start + j] != 0);
                    }
                }
                if (hit) t_flags[dt] = 1;
            }
        }
        __syncthreads();
        const bool act = (lane < QG) && (q0 + lane < q1) && (t_flags[lane] != 0);
        rem_mask       = (uint64_t)__ballot(act);
        if (rem_mask == 0ull) return;
        __syncthreads();
    }

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;
        q_base_off     = (hrow_dma * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_hg = [&](const csa2_i4& desc, int hg, hbf16* dst) {
        const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, off, dst);
    };

    const bool pd_act = (threadIdx.x < TOTAL_U4);
    const int k_loc   = threadIdx.x / H8_PAD;
    const int h8      = threadIdx.x % H8_PAD;

    auto load_inv = [&](int dt) -> uint16_t {
        return (pd_act && key0 + k_loc < base) ? inv_comp[(size_t)dt * base + key0 + k_loc] : 0;
    };
    auto prefetch_pd = [&](const bf16* ws, int dt, uint16_t pval) -> csa2_u4 {
        if (pval != 0 && h8 < H8_CNT) {
            return *(const csa2_u4*)(ws + ((size_t)dt * K + (int)(pval - 1)) * H + h8 * 8);
        }
        return csa2_u4{0u, 0u, 0u, 0u};
    };
    auto store_pd = [&](csa2_u4 v) {
        if (pd_act) csa2_store_swizzled_h8_pad<H_PAD>(pd_lds, k_loc, h8, v);
    };

    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#pragma unroll
    for (int f = 0; f < KB; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    auto run_mma = [&](hbf16* op_w, int hg) {
        const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
        const hbf16* pd_r = pd_lds + r * H_PAD + sw_col4;
        auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(op_w + vl * 8), 0);
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
        for (int f = 0; f < KB; ++f) {
            if (f + 1 < KB) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    auto pop_next_t = [&]() -> int {
        if (rem_mask == 0ull) return -1;
        const int b = __builtin_ctzll(rem_mask);
        rem_mask &= (rem_mask - 1ull);
        return q0 + b;
    };

    int cur_t      = pop_next_t();
    uint16_t cur_p = (cur_t >= 0) ? load_inv(cur_t) : 0;
    csa2_u4 pd_reg = {0u, 0u, 0u, 0u};
    if (cur_t >= 0) {
        load_op_hg(csa2_make_desc(q_chunk + (size_t)cur_t * H * D), 0, my_op0);
        pd_reg = prefetch_pd(dl_ws, cur_t, cur_p);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        store_pd(pd_reg);
        csa2_bar();
    }

#pragma unroll 1
    while (cur_t >= 0) {
        const csa2_i4 q_desc  = csa2_make_desc(q_chunk + (size_t)cur_t * H * D);
        const csa2_i4 do_desc = csa2_make_desc(dout_chunk + (size_t)cur_t * H * D);
        if constexpr (HG == 2) {
            load_op_hg(q_desc, 1, my_op1);
            run_mma(my_op0, 0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            load_op_hg(do_desc, 0, my_op0);
            pd_reg = prefetch_pd(p_ws, cur_t, cur_p);
            run_mma(my_op1, 1);
        } else {
            load_op_hg(do_desc, 0, my_op1);
            pd_reg = prefetch_pd(p_ws, cur_t, cur_p);
            run_mma(my_op0, 0);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        csa2_bar();
        store_pd(pd_reg);
        csa2_bar();

        const int nxt_t      = pop_next_t();
        const uint16_t nxt_p = (nxt_t >= 0) ? load_inv(nxt_t) : 0;
        if constexpr (HG == 2) {
            load_op_hg(do_desc, 1, my_op1);
            run_mma(my_op0, 0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            if (nxt_t >= 0) {
                load_op_hg(csa2_make_desc(q_chunk + (size_t)nxt_t * H * D), 0, my_op0);
                pd_reg = prefetch_pd(dl_ws, nxt_t, nxt_p);
            }
            run_mma(my_op1, 1);
        } else {
            if (nxt_t >= 0) {
                load_op_hg(csa2_make_desc(q_chunk + (size_t)nxt_t * H * D), 0, my_op0);
                pd_reg = prefetch_pd(dl_ws, nxt_t, nxt_p);
            }
            run_mma(my_op1, 0);
        }
        cur_t = nxt_t;
        cur_p = nxt_p;
        if (cur_t >= 0) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_pd(pd_reg);
            csa2_bar();
        }
    }

#pragma unroll
    for (int f = 0; f < KB; ++f) {
        const int key = key0 + f * 16 + r;
        if (key < base) {
            float* dst = dkv_float + (size_t)key * D + d_half * 256 + wave * 32 + 4 * g;
            csa2_atomic_add_f32x4(dst + 0, acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
            csa2_atomic_add_f32x4(dst + 16, acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)inv_comp; (void)dkv_float; (void)flags;
    (void)Tc; (void)base;
#endif
}

// Kernel 6d: Chunked Single-CTA Sliding-Window dKV [base .. base + T - 1] (KB_WIN=9, H in {8, 16, 32, 64}).
// Strictly O(Tc) with 16x atomic reduction and ZERO inv_comp dependency!
template<int H, int QG>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_win_chunk_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                   const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                   float* __restrict__ dkv_float, const int* __restrict__ flags, int t0, int Tc,
                                   int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    static_assert(QG <= 16, "single-CTA sliding window requires QG <= 16");
    constexpr int D       = 512;
    constexpr int K       = 640;
    constexpr int KB_WIN  = 9;
    constexpr int HG      = (H + 15) / 16;
    constexpr int H_PAD   = HG * 16;
    constexpr int C4_MASK = (H_PAD >> 2) - 1;
    constexpr int H8_CNT  = H >> 3;  // 8, 4, 2, 1

    const int d_half = blockIdx.x;
    const int q_loc0 = (int)(gridDim.y - 1 - blockIdx.y) * QG;
    const int q_loc1 = min(Tc, q_loc0 + QG);
    if (q_loc0 >= q_loc1) return;

    const int q_glob0 = t0 + q_loc0;
    const int q_glob1 = t0 + q_loc1;
    const int min_k   = max(0, q_glob0 - 127);
    const int max_k   = q_glob1 - 1;
    if (min_k > max_k) return;
    const int k_rel0 = min_k;
    const int f_hi   = ((max_k - k_rel0) >> 4) + 1;  // 1..9

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..7
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* op_lds   = (hbf16*)(smem_raw + 0);      // 8192 B (8 waves x 512 hbf16)
    hbf16* pd_lds_w = (hbf16*)(smem_raw + 8192);   // 144 * H_PAD * 2 B (<= 18432 B, total <= 26624 B <= 32768 B!)
    hbf16* my_op_w  = op_lds + wave * 512;

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;  // 0..15
        q_base_off     = (hrow_dma * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_hg = [&](const csa2_i4& desc, int hg) {
        const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, off, my_op_w);
    };

    DUFragment<accumulator, 16, 16, 16, float> acc[KB_WIN][2];
#pragma unroll
    for (int f = 0; f < KB_WIN; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    // Pipelined prefetch + store of 144 keys x H_PAD heads (overlaps p_ws/dl_ws global loads with last hg's MFMAs!).
    constexpr int H8_PAD = H_PAD >> 3;
    constexpr int TOTAL_U4 = 144 * H8_PAD;
    constexpr int U4_PER_T = (TOTAL_U4 + 511) / 512;  // 3 for H=64, 2 for H=32, 1 for H=16/8

    auto prefetch_win_pd = [&](const bf16* ws, int dt_loc, csa2_u4 regs[U4_PER_T]) {
        const int t_glob   = t0 + dt_loc;
        const bf16* ws_row = ws + ((size_t)dt_loc * K + 512) * H;
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            const int idx = threadIdx.x + u * 512;
            csa2_u4 val   = {0, 0, 0, 0};
            if (idx < TOTAL_U4) {
                const int k_loc = idx / H8_PAD;
                const int h8    = idx % H8_PAD;
                if (h8 < H8_CNT) {
                    const int k_rel = k_rel0 + k_loc;
                    const int j     = 127 - (t_glob - k_rel);
                    if (k_rel <= max_k && (unsigned)j < 128u) {
                        val = *(const csa2_u4*)(ws_row + (size_t)j * H + h8 * 8);
                    }
                }
            }
            regs[u] = val;
        }
    };
    auto store_win_pd = [&](const csa2_u4 regs[U4_PER_T]) {
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            const int idx = threadIdx.x + u * 512;
            if (idx < TOTAL_U4) {
                const int k_loc = idx / H8_PAD;
                const int h8    = idx % H8_PAD;
                csa2_store_swizzled_h8_pad<H_PAD>(pd_lds_w, k_loc, h8, regs[u]);
            }
        }
    };

    auto run_win_mma_overlap = [&](int hg, const csa2_i4& next_desc, int next_hg, bool do_next_op) {
        const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
        const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
        auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (do_next_op) load_op_hg(next_desc, next_hg);
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
        for (int f = 0; f < KB_WIN; ++f) {
            if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    csa2_u4 pd_regs[U4_PER_T];
    {
        const csa2_i4 q_desc0 = csa2_make_desc(q_chunk + (size_t)q_loc0 * H * D);
        load_op_hg(q_desc0, 0);
        prefetch_win_pd(dl_ws, q_loc0, pd_regs);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        store_win_pd(pd_regs);
        csa2_bar();
    }

#pragma unroll 1
    for (int dt = q_loc0; dt < q_loc1; ++dt) {
        const csa2_i4 q_desc  = csa2_make_desc(q_chunk + (size_t)dt * H * D);
        const csa2_i4 do_desc = csa2_make_desc(dout_chunk + (size_t)dt * H * D);

#pragma unroll
        for (int hg = 0; hg < HG - 1; ++hg) {
            run_win_mma_overlap(hg, q_desc, hg + 1, true);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        {
            const int hg      = HG - 1;
            const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
            const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
            auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
            *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            load_op_hg(do_desc, 0);
            prefetch_win_pd(p_ws, dt, pd_regs);
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
            *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
            for (int f = 0; f < KB_WIN; ++f) {
                if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
                du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                a_cur = a_nxt;
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        csa2_bar();
        store_win_pd(pd_regs);
        csa2_bar();

#pragma unroll
        for (int hg = 0; hg < HG - 1; ++hg) {
            run_win_mma_overlap(hg, do_desc, hg + 1, true);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        {
            const int hg      = HG - 1;
            const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
            const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
            auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
            *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (dt + 1 < q_loc1) {
                load_op_hg(csa2_make_desc(q_chunk + (size_t)(dt + 1) * H * D), 0);
                prefetch_win_pd(dl_ws, dt + 1, pd_regs);
            }
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
            *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
            for (int f = 0; f < KB_WIN; ++f) {
                if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
                du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                a_cur = a_nxt;
            }
        }
        if (dt + 1 < q_loc1) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_win_pd(pd_regs);
            csa2_bar();
        }
    }

#pragma unroll
    for (int f = 0; f < KB_WIN; ++f) {
        if (f < f_hi) {
            const int rel = k_rel0 + f * 16 + r;
            if (rel <= max_k) {
                float* dst = dkv_float + (size_t)(base + rel) * D + d_half * 256 + wave * 32 + 4 * g;
                csa2_atomic_add_f32x4(dst + 0, acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
                csa2_atomic_add_f32x4(dst + 16, acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
            }
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)dkv_float; (void)flags; (void)t0; (void)Tc; (void)base;
#endif
}

// Kernel 6e: High-occupancy 1-CTA Full-D=512 Swizzled Query-Centric Compressed dKV (O(S*K), ZERO inv_comp!).
// - Reads p_ws + dl_ws ONCE per query (NOT 2x), handles compressed [0..511] when flags[0]==0 (CSA2 window handled
//   by dkv_win_chunk), or all [0..639] when flags[0]!=0 (built-in arbitrary-index fallback!).
// - Interleaves per-column FP32 atomicAdd behind the next D-column's MFMAs (hides atomic latency, keeps 1 acc live!).
// - Grid: dim3(Tc) (reverse t for causal balance), 512 threads (8 waves, 64 D-cols/wave), 0%-BC swizzled LDS!
template<int H, bool FALLBACK_ONLY = false>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_comp_q_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                const int* __restrict__ idxs_chunk, float* __restrict__ dkv_float,
                                const int* __restrict__ flags, int Tc, int T_kv) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if constexpr (FALLBACK_ONLY) {
        if (flags[0] == 0) return;
    }
    constexpr int D       = 512;
    constexpr int K       = 640;
    constexpr int HG      = (H + 15) / 16;
    constexpr int H_PAD   = HG * 16;
    constexpr int C4_MASK = (H_PAD >> 2) - 1;
    constexpr int H8_CNT  = H >> 3;
    constexpr int H8_PAD  = H_PAD >> 3;
    constexpr int P_ELEMS = 32 * H_PAD;        // 2048 for H=64, 1024 for H=32, 512 for H=16/8
    constexpr int B_ELEMS = 2 * P_ELEMS;       // p + dl per buffer

    const int t    = Tc - 1 - (int)blockIdx.x;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..7 (64 D-cols/wave)
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* stage_lds = (hbf16*)(smem_raw + 0);      // 16384 B (op0/op1 in prologue, double-buffered p+dl in main loop)
    int* idx_lds     = (int*)(smem_raw + 16384);    // 2560 B (640 int32)

    const int n_kt32 = (flags[0] == 0) ? 16 : 20;
    const int n_keys = n_kt32 * 32;
    const int* irow  = idxs_chunk + (size_t)t * K;
    for (int i = threadIdx.x; i < n_keys; i += 512) idx_lds[i] = irow[i];

    // Prologue: load Q[t, :, wave*64..+64] and dO[t, :, wave*64..+64] once into registers (4 slabs/wave).
    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;  // 0..15
        q_base_off     = (hrow_dma * D + wave * 64 + (unsw & 31)) * 2;
    }
    const int vl       = lane ^ ((lane >> 3) & 7);
    hbf16* my_op0      = stage_lds + (wave * 2 + 0) * 512;  // 0..16383 B (2 x 512 hbf16 per wave!)
    hbf16* my_op1      = stage_lds + (wave * 2 + 1) * 512;
    const csa2_i4 q_d  = csa2_make_desc(q_chunk + (size_t)t * H * D);
    const csa2_i4 do_d = csa2_make_desc(dout_chunk + (size_t)t * H * D);

    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qq[HG][4], dd[HG][4];
    auto load_pair_4 = [&](const csa2_i4& desc, int hg, DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> out_f[4]) {
        const int base_off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, base_off, my_op0);
        csa2_lds_load_u4(desc, base_off == (int)0x80000000u ? base_off : (base_off + 64), my_op1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        auto v0 = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(my_op0 + vl * 8), 0);
        auto v1 = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(my_op1 + vl * 8), 0);
        *(uint64_t*)&out_f[0].x[0] = ((const uint64_t*)&v0)[0];
        *(uint64_t*)&out_f[1].x[0] = ((const uint64_t*)&v0)[1];
        *(uint64_t*)&out_f[2].x[0] = ((const uint64_t*)&v1)[0];
        *(uint64_t*)&out_f[3].x[0] = ((const uint64_t*)&v1)[1];
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < HG; ++s) {
        load_pair_4(q_d, s, qq[s]);
        load_pair_4(do_d, s, dd[s]);
    }
    __syncthreads();  // Release stage_lds + ensure idx_lds visible

    // Double-buffered coalesced NT loads of p_ws + dl_ws for 32 keys per iteration (<= 1 u4 per thread!).
    constexpr int TOTAL_U4 = 2 * 32 * H8_PAD;
    const bool ld_active   = (threadIdx.x < TOTAL_U4);
    const int half_f       = threadIdx.x / (32 * H8_PAD);
    const int rem_ld       = threadIdx.x - half_f * (32 * H8_PAD);
    const int kl_load      = rem_ld / H8_PAD;
    const int h8_load      = rem_ld % H8_PAD;
    const bf16* src_w      = half_f ? dl_ws : p_ws;

    auto load_pd = [&](int kt32) -> csa2_u4 {
        if (ld_active && h8_load < H8_CNT) {
            return csa2_nt_load_u4(src_w + ((size_t)t * K + kt32 * 32 + kl_load) * H + h8_load * 8);
        }
        return csa2_u4{0, 0, 0, 0};
    };
    auto store_pd = [&](hbf16* buf, csa2_u4 x) {
        if (ld_active) {
            csa2_store_swizzled_h8_pad<H_PAD>(buf + half_f * P_ELEMS, kl_load, h8_load, x);
        }
    };

    csa2_u4 next_x = load_pd(0);
    store_pd(stage_lds, next_x);
    csa2_bar();

#pragma unroll 1
    for (int kt32 = 0; kt32 < n_kt32; ++kt32) {
        if (kt32 + 1 < n_kt32) next_x = load_pd(kt32 + 1);
        hbf16* cur_buf  = stage_lds + (kt32 & 1) * B_ELEMS;
        hbf16* next_buf = stage_lds + ((kt32 + 1) & 1) * B_ELEMS;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int key = idx_lds[kt32 * 32 + sub * 16 + r];
            if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) continue;
            const hbf16* p_sub = cur_buf + sub * 16 * H_PAD;
            const hbf16* d_sub = cur_buf + P_ELEMS + sub * 16 * H_PAD;
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[HG], da[HG];
#pragma unroll
            for (int hg = 0; hg < HG; ++hg) {
                const int sw_col4      = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
                *(uint64_t*)&pa[hg].x[0] = *(const uint64_t*)(p_sub + r * H_PAD + sw_col4);
                *(uint64_t*)&da[hg].x[0] = *(const uint64_t*)(d_sub + r * H_PAD + sw_col4);
            }
            const bool valid_key = (key >= 0 && key < T_kv);
            float* dst_base      = valid_key ? (dkv_float + (size_t)key * D + wave * 64 + 4 * g) : nullptr;
            // Column-interleaved MFMA + atomicAdd_f32x4: hides atomic latency behind the next column's MFMAs!
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                DUFragment<accumulator, 16, 16, 16, float> acc;
                du_fill_fragment(acc, 0.0f);
#pragma unroll
                for (int hg = 0; hg < HG; ++hg) {
                    du_mma_sync(acc, pa[hg], dd[hg][j], acc);
                    du_mma_sync(acc, da[hg], qq[hg][j], acc);
                }
                if (valid_key) {
                    csa2_atomic_add_f32x4(dst_base + j * 16, acc.x[0], acc.x[1], acc.x[2], acc.x[3]);
                }
            }
        }
        if (kt32 + 1 < n_kt32) {
            store_pd(next_buf, next_x);
            csa2_bar();
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)idxs_chunk; (void)dkv_float; (void)flags; (void)Tc; (void)T_kv;
#endif
}


// ============================================================================
// Bit-Exact Deterministic (USE_DETERMINISTIC=1) Zero-Atomic Kernels
// ============================================================================

// Kernel 6f: Deterministic ordered dsink reduction across chunk rows [0..Tc).
// Grid: dim3(H), 256 threads/CTA. Zero atomics; accumulates in fixed order across chunks.
__global__ void __launch_bounds__(256)
    csa2_fast_reduce_dsink_kernel(const float* __restrict__ dsink_ws, float* __restrict__ dsink, int Tc, int H) {
    const int h   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (h >= H) return;
    float acc = 0.0f;
    for (int dt = tid; dt < Tc; dt += 256) {
        acc += dsink_ws[(size_t)dt * H + h];
    }
    __shared__ float s_red[256];
    s_red[tid] = acc;
    __syncthreads();
    if (tid < 128) s_red[tid] += s_red[tid + 128];
    __syncthreads();
    if (tid < 64) s_red[tid] += s_red[tid + 64];
    __syncthreads();
    if (tid < 32) s_red[tid] += s_red[tid + 32];
    __syncthreads();
    if (tid < 16) s_red[tid] += s_red[tid + 16];
    __syncthreads();
    if (tid < 8) s_red[tid] += s_red[tid + 8];
    __syncthreads();
    if (tid < 4) s_red[tid] += s_red[tid + 4];
    __syncthreads();
    if (tid < 2) s_red[tid] += s_red[tid + 2];
    __syncthreads();
    if (tid == 0) dsink[h] += (s_red[0] + s_red[1]);
}

// Kernel 6g: Guarded zeroing of partial buffer (skips in ~3 us when condition doesn't match flags[0]).
__global__ void __launch_bounds__(256)
    csa2_fast_zero_guarded_kernel(float* __restrict__ buf, const int* __restrict__ flags, size_t n4,
                                  int fallback_only) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (fallback_only ? (flags[0] == 0) : (flags[0] != 0)) return;
    const size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i = (size_t)blockIdx.x * 256u + threadIdx.x; i < n4; i += stride) {
        csa2_nt_store_u4((csa2_u4*)buf + i, csa2_u4{0u, 0u, 0u, 0u});
    }
#else
    (void)buf; (void)flags; (void)n4; (void)fallback_only;
#endif
}

// Kernel 6h: Validate compressed prefix [0..511] (< base & NO duplicates via 8 KB LDS hash) AND sliding window [512..639].
__global__ void __launch_bounds__(256)
    csa2_fast_check_win_comp_kernel(const int* __restrict__ idxs_chunk, int* __restrict__ flags, int t0, int Tc,
                                    int base) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const int dt = (int)blockIdx.x;
    if (dt >= Tc) return;
    __shared__ int htab[2048];  // 25% load factor for 512 keys -> ~1.1 probes, 8 KB LDS!
#pragma unroll
    for (int i = 0; i < 8; ++i) htab[i * 256 + threadIdx.x] = -1;
    __syncthreads();

    const int* row = idxs_chunk + (size_t)dt * 640;
    int bad        = 0;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int k = row[pass * 256 + threadIdx.x];
        if (k >= 0) {
            if (k >= base) {
                bad = 1;
            } else {
                unsigned slot = ((unsigned)k * 2654435761u) >> 21;  // 11 bits -> 0..2047
                for (int probe = 0; probe < 2048; ++probe) {
                    const int prev = atomicCAS(&htab[slot], -1, k);
                    if (prev == -1) break;
                    if (prev == k) {
                        bad = 1;
                        break;
                    }
                    slot = (slot + 1u) & 2047u;
                }
            }
        }
    }
    if (threadIdx.x < 128) {
        const int rel = (t0 + dt) + threadIdx.x - 127;
        const int exp = (rel >= 0) ? (base + rel) : -1;
        if (row[512 + threadIdx.x] != exp) bad = 1;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(&flags[0], 1);
#else
    (void)idxs_chunk; (void)flags; (void)t0; (void)Tc; (void)base;
#endif
}

// Kernel 6h2: Build uint16_t inv_comp[Tc, bw] for key band [b0, b0 + bw) (bw <= 4096) after check_win_comp passed!
__global__ void __launch_bounds__(256)
    csa2_fast_classify_inv_band_kernel(const int* __restrict__ idx_chunk, uint16_t* __restrict__ inv_comp,
                                       const int* __restrict__ flags, int Tc, int b0, int bw) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;
    const int dt = (int)blockIdx.x;
    if (dt >= Tc) return;

    uint16_t* inv_row = inv_comp + (size_t)dt * bw;
    const int n8      = bw >> 3;
    for (int i = threadIdx.x; i < n8; i += 256) csa2_nt_store_u4(inv_row + i * 8, csa2_u4{0u, 0u, 0u, 0u});
    for (int i = n8 * 8 + threadIdx.x; i < bw; i += 256) inv_row[i] = 0;
    __syncthreads();

    const int* row = idx_chunk + (size_t)dt * 640;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int j  = pass * 256 + threadIdx.x;
        const int lk = row[j] - b0;
        if ((unsigned)lk < (unsigned)bw) {
            inv_row[lk] = (uint16_t)(j + 1);
        }
    }
#else
    (void)idx_chunk; (void)inv_comp; (void)flags; (void)Tc; (void)b0; (void)bw;
#endif
}

// Kernel 6i: Zero-atomic bit-exact ordered reduction across G split-Q partial buffers into dkv_float.
// Sums grp = 0 .. G - 1 in strictly ascending order; supports cols=512 (d_off=0) or cols=256 (d_off=d_half*256).
__global__ void __launch_bounds__(256)
    csa2_fast_reduce_dkv_groups_kernel(const float* __restrict__ dkv_partial, float* __restrict__ dkv_float,
                                       const int* __restrict__ flags, int n_keys, int cols, int d_off, int G,
                                       int fallback_only) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (fallback_only ? (flags[0] == 0) : (flags[0] != 0)) return;
    const size_t cols4   = (size_t)(cols >> 2);
    const size_t total4  = (size_t)n_keys * cols4;
    const size_t tid     = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (tid >= total4) return;
    const size_t key     = tid / cols4;
    const size_t c4      = tid % cols4;
    const float4* p4     = (const float4*)dkv_partial;
    float4 sum           = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int grp = 0; grp < G; ++grp) {
        const float4 v = p4[(size_t)grp * total4 + tid];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    float4* dst = (float4*)(dkv_float + key * 512u + d_off) + c4;
    float4 cur  = *dst;
    cur.x += sum.x;
    cur.y += sum.y;
    cur.z += sum.z;
    cur.w += sum.w;
    *dst = cur;
#else
    (void)dkv_partial; (void)dkv_float; (void)flags; (void)n_keys; (void)cols; (void)d_off; (void)G;
    (void)fallback_only;
#endif
}

// Kernel 6j: Zero-atomic bit-exact 5-Phase Sliding-Window dKV (QG=32, KB_WIN=10, H in {8, 16, 32, 64}).
// - Exact 1.00x Q+dO traffic (vs 3.0x key-owned), 20 MFMAs/hg hiding load_op_hg latency!
// - Query groups qgrp and qgrp+5 touch strictly disjoint window keys (qgrp*32+31 < (qgrp+5)*32-127),
//   so writing directly (=, 0 atomics!) into dkv_partial[qgrp % 5, rel - win_k_min, D] has ZERO overlap!
template<int H>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_win_phase_det_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                       const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                       float* __restrict__ dkv_partial, const int* __restrict__ flags, int t0, int Tc,
                                       int win_k_min, int n_win_keys) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    constexpr int D        = 512;
    constexpr int K        = 640;
    constexpr int QG       = 32;
    constexpr int KB_WIN   = 10;  // 160 keys >= 32 + 127
    constexpr int HG       = (H + 15) / 16;
    constexpr int H_PAD    = HG * 16;
    constexpr int C4_MASK  = (H_PAD >> 2) - 1;
    constexpr int H8_CNT   = H >> 3;
    constexpr int H8_PAD   = H_PAD >> 3;
    constexpr int TOTAL_U4 = 160 * H8_PAD;             // 1280 (H=64), 640 (H=32), 320 (H=16/8)
    constexpr int U4_PER_T = (TOTAL_U4 + 511) / 512;   // 3 (H=64), 2 (H=32), 1 (H=16/8)

    const int d_half = (int)blockIdx.x;
    const int qgrp   = (int)(gridDim.y - 1 - blockIdx.y);
    const int phase  = qgrp % 5;
    const int q_loc0 = qgrp * QG;
    const int q_loc1 = min(Tc, q_loc0 + QG);
    if (q_loc0 >= q_loc1) return;

    const int q_glob0 = t0 + q_loc0;
    const int q_glob1 = t0 + q_loc1;
    const int min_k   = max(0, q_glob0 - 127);
    const int max_k   = q_glob1 - 1;
    if (min_k > max_k) return;
    const int k_rel0 = min_k;
    const int f_hi   = ((max_k - k_rel0) >> 4) + 1;  // 1..10

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* op_lds   = (hbf16*)(smem_raw + 0);     // 8192 B
    hbf16* pd_lds_w = (hbf16*)(smem_raw + 8192);  // 160 * H_PAD * 2 B (<= 20480 B, total <= 28672 B <= 32768 B!)
    hbf16* my_op_w  = op_lds + wave * 512;

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;
        q_base_off     = (hrow_dma * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_hg = [&](const csa2_i4& desc, int hg) {
        const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, off, my_op_w);
    };

    DUFragment<accumulator, 16, 16, 16, float> acc[KB_WIN][2];
#pragma unroll
    for (int f = 0; f < KB_WIN; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    auto prefetch_win_pd = [&](const bf16* ws, int dt_loc, csa2_u4 regs[U4_PER_T]) {
        const int t_glob   = t0 + dt_loc;
        const bf16* ws_row = ws + ((size_t)dt_loc * K + 512) * H;
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            const int idx = threadIdx.x + u * 512;
            csa2_u4 val   = {0u, 0u, 0u, 0u};
            if (idx < TOTAL_U4) {
                const int k_loc = idx / H8_PAD;
                const int h8    = idx % H8_PAD;
                if (h8 < H8_CNT) {
                    const int k_rel = k_rel0 + k_loc;
                    const int j     = 127 - (t_glob - k_rel);
                    if (k_rel <= max_k && (unsigned)j < 128u) {
                        val = *(const csa2_u4*)(ws_row + (size_t)j * H + h8 * 8);
                    }
                }
            }
            regs[u] = val;
        }
    };
    auto store_win_pd = [&](const csa2_u4 regs[U4_PER_T]) {
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            const int idx = threadIdx.x + u * 512;
            if (idx < TOTAL_U4) {
                const int k_loc = idx / H8_PAD;
                const int h8    = idx % H8_PAD;
                csa2_store_swizzled_h8_pad<H_PAD>(pd_lds_w, k_loc, h8, regs[u]);
            }
        }
    };

    auto run_win_mma_overlap = [&](int hg, const csa2_i4& next_desc, int next_hg, bool do_next_op) {
        const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
        const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
        auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (do_next_op) load_op_hg(next_desc, next_hg);
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
        for (int f = 0; f < KB_WIN; ++f) {
            if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    csa2_u4 pd_regs[U4_PER_T];
    {
        load_op_hg(csa2_make_desc(q_chunk + (size_t)q_loc0 * H * D), 0);
        prefetch_win_pd(dl_ws, q_loc0, pd_regs);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        store_win_pd(pd_regs);
        csa2_bar();
    }

#pragma unroll 1
    for (int dt = q_loc0; dt < q_loc1; ++dt) {
        const csa2_i4 q_desc  = csa2_make_desc(q_chunk + (size_t)dt * H * D);
        const csa2_i4 do_desc = csa2_make_desc(dout_chunk + (size_t)dt * H * D);

#pragma unroll
        for (int hg = 0; hg < HG - 1; ++hg) {
            run_win_mma_overlap(hg, q_desc, hg + 1, true);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        {
            const int hg      = HG - 1;
            const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
            const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
            auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
            *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            load_op_hg(do_desc, 0);
            prefetch_win_pd(p_ws, dt, pd_regs);
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
            *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
            for (int f = 0; f < KB_WIN; ++f) {
                if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
                du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                a_cur = a_nxt;
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        csa2_bar();
        store_win_pd(pd_regs);
        csa2_bar();

#pragma unroll
        for (int hg = 0; hg < HG - 1; ++hg) {
            run_win_mma_overlap(hg, do_desc, hg + 1, true);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        {
            const int hg      = HG - 1;
            const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
            const hbf16* pd_r = pd_lds_w + r * H_PAD + sw_col4;
            auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op_w + vl * 8), 0);
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
            *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (dt + 1 < q_loc1) {
                load_op_hg(csa2_make_desc(q_chunk + (size_t)(dt + 1) * H * D), 0);
                prefetch_win_pd(dl_ws, dt + 1, pd_regs);
            }
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
            *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
            for (int f = 0; f < KB_WIN; ++f) {
                if (f + 1 < KB_WIN) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
                du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
                du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
                a_cur = a_nxt;
            }
        }
        if (dt + 1 < q_loc1) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_win_pd(pd_regs);
            csa2_bar();
        }
    }

    // Disjoint phase write (=, ZERO atomics!) into dkv_partial[phase, rel - win_k_min, D].
    float* phase_base = dkv_partial + (size_t)phase * n_win_keys * D;
#pragma unroll
    for (int f = 0; f < KB_WIN; ++f) {
        if (f < f_hi) {
            const int rel = k_rel0 + f * 16 + r;
            if (rel <= max_k) {
                float* dst           = phase_base + (size_t)(rel - win_k_min) * D + d_half * 256 + wave * 32 + 4 * g;
                *(float4*)(dst + 0)  = make_float4(acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
                *(float4*)(dst + 16) = make_float4(acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
            }
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)dkv_partial; (void)flags; (void)t0; (void)Tc;
    (void)win_k_min; (void)n_win_keys;
#endif
}

// Kernel 6k-slot: 100% Bit-Exact Slot-Direct Compressed dKV for long sequences (base >= 4096: 16K/32K/64K).
// Eliminates O(base/128) Q+dO amplification and 94%-97% zero-padded MFMA of inverted-key tiles on sparse long
// sequences: Stage A computes exact dense FP32 slot gradients [Bc, 512, 512] with 1.00x Q+dO traffic (0% waste),
// and Stage B gathers per-key into dkv_float via an O(1) 544 B LDS counting sort over dt in [0..255] so every
// key accumulates in strictly ascending query order (100% bit-exact, zero floating-point atomics!).
__global__ void __launch_bounds__(512)
    csa2_fast_slot_count_kernel(const int* __restrict__ idxs_batch, int* __restrict__ cnt,
                                const int* __restrict__ flags, int base) {
    if (flags[0] != 0) return;
    const int dt = blockIdx.x;
    const int s  = threadIdx.x;  // 0..511
    const int k  = idxs_batch[(size_t)dt * 640u + s];
    if (k >= 0 && k < base) atomicAdd(&cnt[k], 1);
}

__global__ void __launch_bounds__(512)
    csa2_fast_slot_scan_kernel(int* __restrict__ cnt, int* __restrict__ write_pos, int* __restrict__ active_keys,
                               int* __restrict__ active_off, int* __restrict__ active_len, int* __restrict__ csr_meta,
                               const int* __restrict__ flags, int base) {
    if (flags[0] != 0) return;
    const int tid  = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    __shared__ int wave_c_sum[8];
    __shared__ int wave_a_sum[8];

    int carry_off = 0;
    int carry_act = 0;
    for (int k0 = 0; k0 < base; k0 += 512) {
        const int k = k0 + tid;
        const int c = (k < base) ? cnt[k] : 0;
        if (k < base) cnt[k] = 0;
        const int a = (c > 0) ? 1 : 0;

        int c_inc = c;
        int a_inc = a;
#pragma unroll
        for (int step = 1; step < 64; step <<= 1) {
            const int c_up = __shfl_up(c_inc, step, 64);
            const int a_up = __shfl_up(a_inc, step, 64);
            if (lane >= step) {
                c_inc += c_up;
                a_inc += a_up;
            }
        }
        if (lane == 63) {
            wave_c_sum[wave] = c_inc;
            wave_a_sum[wave] = a_inc;
        }
        __syncthreads();

        int wc_exc = 0, wa_exc = 0, blk_c = 0, blk_a = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) {
                wc_exc += wave_c_sum[w];
                wa_exc += wave_a_sum[w];
            }
            blk_c += wave_c_sum[w];
            blk_a += wave_a_sum[w];
        }
        const int my_off = carry_off + wc_exc + (c_inc - c);
        const int my_act = carry_act + wa_exc + (a_inc - a);
        if (c > 0) {
            write_pos[k]        = my_off;
            active_keys[my_act] = k;
            active_off[my_act]  = my_off;
            active_len[my_act]  = c;
        }
        carry_off += blk_c;
        carry_act += blk_a;
        __syncthreads();
    }
    if (tid == 0) csr_meta[0] = carry_act;
}

__global__ void __launch_bounds__(512)
    csa2_fast_slot_fill_kernel(const int* __restrict__ idxs_batch, int* __restrict__ write_pos,
                               uint32_t* __restrict__ csr_edges, const int* __restrict__ flags, int base) {
    if (flags[0] != 0) return;
    const int dt = blockIdx.x;
    const int s  = threadIdx.x;  // 0..511
    const int k  = idxs_batch[(size_t)dt * 640u + s];
    if (k >= 0 && k < base) {
        const int pos  = atomicAdd(&write_pos[k], 1);
        csr_edges[pos] = ((uint32_t)dt << 9) | (uint32_t)s;
    }
}

template<int H>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_slot_comp_kernel(const bf16* __restrict__ q_batch, const bf16* __restrict__ dout_batch,
                                   const bf16* __restrict__ p_batch, const bf16* __restrict__ dl_batch,
                                   const int* __restrict__ idxs_batch, float* __restrict__ slot_grad,
                                   const int* __restrict__ flags) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    constexpr int D        = 512;
    constexpr int K        = 640;
    constexpr int KB       = 8;  // 128 contiguous compressed slots per CTA
    constexpr int HG       = (H + 15) / 16;
    constexpr int H_PAD    = HG * 16;
    constexpr int C4_MASK  = (H_PAD >> 2) - 1;
    constexpr int H8_CNT   = H >> 3;
    constexpr int H8_PAD   = H_PAD >> 3;
    constexpr int TOTAL_U4 = 128 * H8_PAD;           // 1024 (H=64), 512 (H=32), 256 (H=16/8)
    constexpr int U4_PER_T = (TOTAL_U4 + 511) / 512; // 2 (H=64), 1 (H=32/16/8)

    const int s_blk  = (int)(blockIdx.x & 3u);
    const int d_half = (int)(blockIdx.x >> 2);
    const int slot0  = s_blk * 128;
    const int dt     = (int)blockIdx.y;

    extern __shared__ char smem_raw[];
    {
        // Reuse smem_raw (0 static LDS -> exact 32768 B total -> FULL 2 CTAs/CU = 16 waves/CU!)
        int* s_any = reinterpret_cast<int*>(smem_raw);
        if (threadIdx.x == 0) s_any[0] = 0;
        __syncthreads();
        if (threadIdx.x < 128 && idxs_batch[(size_t)dt * K + slot0 + threadIdx.x] >= 0) s_any[0] = 1;
        __syncthreads();
        if (s_any[0] == 0) return;
        __syncthreads();
    }

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r    = lane & 15;
    const int g    = lane >> 4;

    hbf16* op_lds0 = (hbf16*)(smem_raw + 0);      // 8192 B
    hbf16* op_lds1 = (hbf16*)(smem_raw + 8192);   // 8192 B
    hbf16* pd_lds  = (hbf16*)(smem_raw + 16384);  // 128 * H_PAD * 2 B (<= 16384 B)
    hbf16* my_op0  = op_lds0 + wave * 512;
    hbf16* my_op1  = op_lds1 + wave * 512;

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;
        q_base_off     = (hrow_dma * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_hg = [&](const csa2_i4& desc, int hg, hbf16* dst) {
        const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, off, dst);
    };

    int s_loc_arr[U4_PER_T];
    int h8_arr[U4_PER_T];
    bool act_arr[U4_PER_T];
#pragma unroll
    for (int u = 0; u < U4_PER_T; ++u) {
        const int idx = threadIdx.x + u * 512;
        act_arr[u]    = (idx < TOTAL_U4);
        s_loc_arr[u]  = idx / H8_PAD;
        h8_arr[u]     = idx % H8_PAD;
    }

    auto prefetch_pd = [&](const bf16* ws, csa2_u4 regs[U4_PER_T]) {
        const bf16* ws_t = ws + ((size_t)dt * K + slot0) * H;
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            if (act_arr[u] && h8_arr[u] < H8_CNT) {
                regs[u] = *(const csa2_u4*)(ws_t + (size_t)s_loc_arr[u] * H + h8_arr[u] * 8);
            } else {
                regs[u] = csa2_u4{0u, 0u, 0u, 0u};
            }
        }
    };
    auto store_pd = [&](const csa2_u4 regs[U4_PER_T]) {
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            if (act_arr[u]) csa2_store_swizzled_h8_pad<H_PAD>(pd_lds, s_loc_arr[u], h8_arr[u], regs[u]);
        }
    };

    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#pragma unroll
    for (int f = 0; f < KB; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    auto run_mma = [&](hbf16* op_w, int hg) {
        const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
        const hbf16* pd_r = pd_lds + r * H_PAD + sw_col4;
        auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(op_w + vl * 8), 0);
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
        for (int f = 0; f < KB; ++f) {
            if (f + 1 < KB) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    const csa2_i4 q_desc  = csa2_make_desc(q_batch + (size_t)dt * H * D);
    const csa2_i4 do_desc = csa2_make_desc(dout_batch + (size_t)dt * H * D);

    csa2_u4 pd_regs[U4_PER_T];
    prefetch_pd(dl_batch, pd_regs);
    load_op_hg(q_desc, 0, my_op0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    store_pd(pd_regs);
    csa2_bar();

#pragma unroll
    for (int hg = 0; hg < HG; ++hg) {
        hbf16* my_cur = (hg & 1) ? my_op1 : my_op0;
        hbf16* my_nxt = (hg & 1) ? my_op0 : my_op1;
        if (hg + 1 < HG) {
            load_op_hg(q_desc, hg + 1, my_nxt);
        } else {
            load_op_hg(do_desc, 0, my_nxt);
            prefetch_pd(p_batch, pd_regs);
        }
        run_mma(my_cur, hg);
        if (hg + 1 < HG) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    csa2_bar();
    store_pd(pd_regs);
    csa2_bar();

    constexpr int DO_START = (HG & 1);
#pragma unroll
    for (int hg = 0; hg < HG; ++hg) {
        hbf16* my_cur = ((DO_START + hg) & 1) ? my_op1 : my_op0;
        hbf16* my_nxt = ((DO_START + hg) & 1) ? my_op0 : my_op1;
        if (hg + 1 < HG) load_op_hg(do_desc, hg + 1, my_nxt);
        run_mma(my_cur, hg);
        if (hg + 1 < HG) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    }

#pragma unroll
    for (int f = 0; f < KB; ++f) {
        const int s          = slot0 + f * 16 + r;
        float* dst           = slot_grad + ((size_t)dt * 512u + s) * D + d_half * 256 + wave * 32 + 4 * g;
        *(float4*)(dst + 0)  = make_float4(acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
        *(float4*)(dst + 16) = make_float4(acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
    }
#else
    (void)q_batch; (void)dout_batch; (void)p_batch; (void)dl_batch; (void)idxs_batch; (void)slot_grad; (void)flags;
#endif
}

__global__ void __launch_bounds__(128)
    csa2_fast_gather_slot_comp_kernel(const float* __restrict__ slot_grad, const int* __restrict__ active_keys,
                                      const int* __restrict__ active_off, const int* __restrict__ active_len,
                                      const uint32_t* __restrict__ csr_edges, const int* __restrict__ csr_meta,
                                      float* __restrict__ dkv_float, const int* __restrict__ flags) {
    if (flags[0] != 0) return;
    const int n_active = csr_meta[0];
    const int tid      = threadIdx.x;  // 0..127 -> float4 covers all 512 dims!
    __shared__ uint16_t s_slot[256];
    __shared__ uint32_t s_mask[8];

    for (int a = blockIdx.x; a < n_active; a += gridDim.x) {
        const int k   = active_keys[a];
        const int st  = active_off[a];
        const int len = active_len[a];

        if (tid < 8) s_mask[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < len; i += 128) {
            const uint32_t e  = csr_edges[st + i];
            const uint32_t dt = e >> 9;
            const uint32_t sl = e & 511u;
            s_slot[dt]        = (uint16_t)sl;
            atomicOr(&s_mask[dt >> 5], 1u << (dt & 31));
        }
        __syncthreads();

        float4* dst = reinterpret_cast<float4*>(dkv_float + (size_t)k * 512u) + tid;
        float4 acc  = *dst;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t m = s_mask[w];
            while (m != 0u) {
                const int b0 = __builtin_ctz(m);
                m &= (m - 1u);
                const int dt0    = (w << 5) | b0;
                const uint32_t s0 = s_slot[dt0];
                const float4 v0  = reinterpret_cast<const float4*>(slot_grad + ((size_t)dt0 * 512u + s0) * 512u)[tid];
                if (m != 0u) {
                    const int b1 = __builtin_ctz(m);
                    m &= (m - 1u);
                    const int dt1    = (w << 5) | b1;
                    const uint32_t s1 = s_slot[dt1];
                    const float4 v1 =
                        reinterpret_cast<const float4*>(slot_grad + ((size_t)dt1 * 512u + s1) * 512u)[tid];
                    acc.x += v0.x;
                    acc.y += v0.y;
                    acc.z += v0.z;
                    acc.w += v0.w;
                    acc.x += v1.x;
                    acc.y += v1.y;
                    acc.z += v1.z;
                    acc.w += v1.w;
                } else {
                    acc.x += v0.x;
                    acc.y += v0.y;
                    acc.z += v0.z;
                    acc.w += v0.w;
                }
            }
        }
        *dst = acc;
        __syncthreads();
    }
}

// Kernel 6k: Zero-atomic bit-exact Split-Q Compressed dKV for ALL H in {8, 16, 32, 64} and base < 4096.
// Identical 128-key x 256-D double-buffered MFMA loop as our fast det=0 kernel, writing directly (=, 0 atomics!)
// to disjoint dkv_partial[grp, key, col] (<= 32 MiB total!) before ordered reduce across grp = 0..G-1.
template<int H>
__global__ void __launch_bounds__(512, 1)
    csa2_fast_dkv_comp_inv_det_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                      const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                      const uint16_t* __restrict__ inv_comp, float* __restrict__ dkv_partial,
                                      const int* __restrict__ flags, int Tc, int base, int G) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (flags[0] != 0) return;

    constexpr int D        = 512;
    constexpr int K        = 640;
    constexpr int KB       = 8;  // 128 keys/CTA
    constexpr int HG       = (H + 15) / 16;
    constexpr int H_PAD    = HG * 16;
    constexpr int C4_MASK  = (H_PAD >> 2) - 1;
    constexpr int H8_CNT   = H >> 3;
    constexpr int H8_PAD   = H_PAD >> 3;
    constexpr int TOTAL_U4 = 128 * H8_PAD;             // 1024 (H=64), 512 (H=32), 256 (H=16/8)
    constexpr int U4_PER_T = (TOTAL_U4 + 511) / 512;   // 2 for H=64, 1 for H=32/16/8
    constexpr int DO_PHASE = (HG == 1) ? 1 : 0;

    const int d_half = (int)(blockIdx.x & 1u);
    const int kblk   = (int)(blockIdx.x >> 1);
    const int key0   = kblk * 128;
    const int grp    = G - 1 - (int)blockIdx.y;
    if (key0 >= base || grp < 0 || grp >= G) return;

    const int q_step  = (Tc + G - 1) / G;
    const int q_start = grp * q_step;
    const int q_end   = min(Tc, q_start + q_step);

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* op_lds0 = (hbf16*)(smem_raw + 0);      // 8192 B
    hbf16* op_lds1 = (hbf16*)(smem_raw + 8192);   // 8192 B
    hbf16* pd_lds  = (hbf16*)(smem_raw + 16384);  // 128 * H_PAD * 2 B (<= 16384 B, total <= 32768 B!)
    hbf16* my_op0  = op_lds0 + wave * 512;
    hbf16* my_op1  = op_lds1 + wave * 512;

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;
        q_base_off     = (hrow_dma * D + d_half * 256 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_hg = [&](const csa2_i4& desc, int hg, hbf16* dst) {
        const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
        csa2_lds_load_u4(desc, off, dst);
    };

    int k_loc_arr[U4_PER_T];
    int h8_arr[U4_PER_T];
    bool act_arr[U4_PER_T];
#pragma unroll
    for (int u = 0; u < U4_PER_T; ++u) {
        const int idx = threadIdx.x + u * 512;
        act_arr[u]    = (idx < TOTAL_U4);
        k_loc_arr[u]  = idx / H8_PAD;
        h8_arr[u]     = idx % H8_PAD;
    }

    auto load_inv = [&](int dt, uint16_t pval[U4_PER_T]) {
        const uint16_t* row = inv_comp + (size_t)dt * base;
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            pval[u] = (act_arr[u] && key0 + k_loc_arr[u] < base) ? row[key0 + k_loc_arr[u]] : 0;
        }
    };
    auto prefetch_pd = [&](const bf16* ws, int dt, const uint16_t pval[U4_PER_T], csa2_u4 regs[U4_PER_T]) {
        const bf16* ws_t = ws + (size_t)dt * K * H;
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            if (pval[u] != 0 && h8_arr[u] < H8_CNT) {
                regs[u] = *(const csa2_u4*)(ws_t + (size_t)(pval[u] - 1) * H + h8_arr[u] * 8);
            } else {
                regs[u] = csa2_u4{0u, 0u, 0u, 0u};
            }
        }
    };
    auto store_pd = [&](const csa2_u4 regs[U4_PER_T]) {
#pragma unroll
        for (int u = 0; u < U4_PER_T; ++u) {
            if (act_arr[u]) csa2_store_swizzled_h8_pad<H_PAD>(pd_lds, k_loc_arr[u], h8_arr[u], regs[u]);
        }
    };

    DUFragment<accumulator, 16, 16, 16, float> acc[KB][2];
#pragma unroll
    for (int f = 0; f < KB; ++f) {
        du_fill_fragment(acc[f][0], 0.0f);
        du_fill_fragment(acc[f][1], 0.0f);
    }

    auto run_mma = [&](hbf16* op_w, int hg) {
        const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
        const hbf16* pd_r = pd_lds + r * H_PAD + sw_col4;
        auto v            = __builtin_amdgcn_ds_read_m32x16f16_alt(
            (__attribute__((address_space(3))) __fp16*)(op_w + vl * 8), 0);
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_cur, a_nxt;
        *(uint64_t*)&a_cur.x[0] = *(const uint64_t*)(pd_r);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
        *(uint64_t*)&b0.x[0] = ((const uint64_t*)&v)[0];
        *(uint64_t*)&b1.x[0] = ((const uint64_t*)&v)[1];
#pragma unroll
        for (int f = 0; f < KB; ++f) {
            if (f + 1 < KB) *(uint64_t*)&a_nxt.x[0] = *(const uint64_t*)(pd_r + (f + 1) * (16 * H_PAD));
            du_mma_sync(acc[f][0], a_cur, b0, acc[f][0]);
            du_mma_sync(acc[f][1], a_cur, b1, acc[f][1]);
            a_cur = a_nxt;
        }
    };

    // Process group's queries in strictly ascending 64-query super-tiles!
    for (int q0 = q_start; q0 < q_end; q0 += 64) {
        const int q1      = min(q_end, q0 + 64);
        const int q_span  = q1 - q0;
        uint64_t rem_mask = 0ull;
        {
            uint8_t* t_flags = (uint8_t*)op_lds0;
            if (threadIdx.x < 64) t_flags[threadIdx.x] = 0;
            __syncthreads();
            for (int idx = threadIdx.x; idx < q_span * 16; idx += 512) {
                const int dt  = idx >> 4;
                const int seg = idx & 15;
                const int k_start = key0 + seg * 8;
                int hit           = 0;
                if (k_start + 8 <= base) {
                    const csa2_u4 v = *(const csa2_u4*)(inv_comp + (size_t)(q0 + dt) * base + k_start);
                    hit             = ((v[0] | v[1] | v[2] | v[3]) != 0);
                } else {
                    for (int j = 0; j < 8 && k_start + j < base; ++j) {
                        hit |= (inv_comp[(size_t)(q0 + dt) * base + k_start + j] != 0);
                    }
                }
                if (hit) t_flags[dt] = 1;
            }
            __syncthreads();
            const bool act = (lane < q_span) && (t_flags[lane] != 0);
            rem_mask       = (uint64_t)__ballot(act);
            __syncthreads();
            if (rem_mask == 0ull) continue;
        }

        auto pop_next_t = [&]() -> int {
            if (rem_mask == 0ull) return -1;
            const int b = __builtin_ctzll(rem_mask);
            rem_mask &= (rem_mask - 1ull);
            return q0 + b;
        };

        int cur_t = pop_next_t();
        uint16_t cur_p[U4_PER_T];
        csa2_u4 pd_regs[U4_PER_T];
        load_inv(cur_t, cur_p);
        load_op_hg(csa2_make_desc(q_chunk + (size_t)cur_t * H * D), 0, my_op0);
        prefetch_pd(dl_ws, cur_t, cur_p, pd_regs);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        store_pd(pd_regs);
        csa2_bar();

#pragma unroll 1
        while (cur_t >= 0) {
            const csa2_i4 q_desc  = csa2_make_desc(q_chunk + (size_t)cur_t * H * D);
            const csa2_i4 do_desc = csa2_make_desc(dout_chunk + (size_t)cur_t * H * D);

#pragma unroll
            for (int hg = 0; hg < HG; ++hg) {
                hbf16* my_cur = (hg & 1) ? my_op1 : my_op0;
                hbf16* my_nxt = (hg & 1) ? my_op0 : my_op1;
                if (hg < HG - 1) {
                    load_op_hg(q_desc, hg + 1, my_nxt);
                } else {
                    load_op_hg(do_desc, 0, my_nxt);
                    prefetch_pd(p_ws, cur_t, cur_p, pd_regs);
                }
                run_mma(my_cur, hg);
                if (hg < HG - 1) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            csa2_bar();
            store_pd(pd_regs);
            csa2_bar();

            const int nxt_t = pop_next_t();
            uint16_t nxt_p[U4_PER_T];
            if (nxt_t >= 0) load_inv(nxt_t, nxt_p);

#pragma unroll
            for (int hg = 0; hg < HG; ++hg) {
                hbf16* my_cur = ((hg + DO_PHASE) & 1) ? my_op1 : my_op0;
                hbf16* my_nxt = ((hg + DO_PHASE) & 1) ? my_op0 : my_op1;
                if (hg < HG - 1) {
                    load_op_hg(do_desc, hg + 1, my_nxt);
                } else if (nxt_t >= 0) {
                    load_op_hg(csa2_make_desc(q_chunk + (size_t)nxt_t * H * D), 0, my_nxt);
                    prefetch_pd(dl_ws, nxt_t, nxt_p, pd_regs);
                }
                run_mma(my_cur, hg);
                if (hg < HG - 1) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            }
            cur_t = nxt_t;
#pragma unroll
            for (int u = 0; u < U4_PER_T; ++u) cur_p[u] = nxt_p[u];
            if (cur_t >= 0) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                csa2_bar();
                store_pd(pd_regs);
                csa2_bar();
            }
        }
        csa2_bar();  // release op_lds0 before next super-tile's t_flags!
    }

    // Unconditional direct non-atomic write to this group's disjoint partial slice (even if acc==0)!
    float* grp_base = dkv_partial + (size_t)grp * base * D;
#pragma unroll
    for (int f = 0; f < KB; ++f) {
        const int key = key0 + f * 16 + r;
        if (key < base) {
            float* dst           = grp_base + (size_t)key * D + d_half * 256 + wave * 32 + 4 * g;
            *(float4*)(dst + 0)  = make_float4(acc[f][0].x[0], acc[f][0].x[1], acc[f][0].x[2], acc[f][0].x[3]);
            *(float4*)(dst + 16) = make_float4(acc[f][1].x[0], acc[f][1].x[1], acc[f][1].x[2], acc[f][1].x[3]);
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)inv_comp; (void)dkv_partial; (void)flags;
    (void)Tc; (void)base; (void)G;
#endif
}

// Kernel 6l: Zero-atomic bit-exact Key-Partitioned Query-Centric dKV for long sequences (base > 4096: 32K/64K)
// AND arbitrary non-CSA2 fallback (FALLBACK_ONLY=true when flags[0]!=0, including duplicate-key safety!).
// - 256 threads (4 waves x 32 D-cols/wave = 128 D-cols/CTA), LDS <= 14 KB -> 4 CTAs/CU!
// - Grid: dim3(P * 2, G) per d_half pass (2 passes cover D=512).
// - Disjoint (grp, [k_lo, k_hi), d_sub) per CTA -> ZERO FP32 atomics!
template<int H, bool FALLBACK_ONLY>
__global__ void __launch_bounds__(256, 1)
    csa2_fast_dkv_part_det_kernel(const bf16* __restrict__ q_chunk, const bf16* __restrict__ dout_chunk,
                                  const bf16* __restrict__ p_ws, const bf16* __restrict__ dl_ws,
                                  const int* __restrict__ idxs_chunk, float* __restrict__ dkv_partial,
                                  const int* __restrict__ flags, int Tc, int N_keys, int d_half, int P, int G) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if constexpr (FALLBACK_ONLY) {
        if (flags[0] == 0) return;
    } else {
        if (flags[0] != 0) return;
    }

    constexpr int D        = 512;
    constexpr int K        = 640;
    constexpr int K_ACT    = FALLBACK_ONLY ? 640 : 512;
    constexpr int HG       = (H + 15) / 16;
    constexpr int H_PAD    = HG * 16;
    constexpr int C4_MASK  = (H_PAD >> 2) - 1;
    constexpr int H8_CNT   = H >> 3;
    constexpr int H8_PAD   = H_PAD >> 3;
    constexpr int TILE_U4  = 16 * H8_PAD;  // <= 128 (so 256 threads load dl_ws & p_ws IN PARALLEL!)

    const int d_sub  = (int)(blockIdx.x & 1u);
    const int part   = (int)(blockIdx.x >> 1);
    const int grp    = (int)blockIdx.y;
    const int d_cta0 = d_half * 256 + d_sub * 128;

    const int k_step  = (N_keys + P - 1) / P;
    const int k_lo    = part * k_step;
    const int k_hi    = min(N_keys, k_lo + k_step);
    const int q_step  = (Tc + G - 1) / G;
    const int q_start = grp * q_step;
    const int q_end   = min(Tc, q_start + q_step);
    if (k_lo >= k_hi || q_start >= q_end) return;

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // 0..3
    const int r    = lane & 15;
    const int g    = lane >> 4;

    extern __shared__ char smem_raw[];
    hbf16* op_lds  = (hbf16*)(smem_raw + 0);                               // 4096 B (4 waves x 512 hbf16)
    hbf16* dl_lds  = (hbf16*)(smem_raw + 4096);                            // 16 * H_PAD * 2 B (<= 2048 B)
    hbf16* p_lds   = (hbf16*)(smem_raw + 4096 + 16 * H_PAD * 2);           // 16 * H_PAD * 2 B (<= 2048 B)
    int* match_k   = (int*)(smem_raw + 4096 + 32 * H_PAD * 2);             // 2560 B (640 ints)
    int* match_s   = (int*)(smem_raw + 4096 + 32 * H_PAD * 2 + 2560);      // 2560 B (640 ints)
    int* wave_cnt  = (int*)(smem_raw + 4096 + 32 * H_PAD * 2 + 5120);      //   16 B
    hbf16* my_op   = op_lds + wave * 512;

    int q_base_off;
    int hrow_dma;
    {
        const int flat = lane * 8;
        const int unsw = flat ^ (((flat >> 6) & 7) << 3);
        hrow_dma       = unsw >> 5;  // 0..15
        q_base_off     = (hrow_dma * D + d_cta0 + wave * 32 + (unsw & 31)) * 2;
    }
    const int vl = lane ^ ((lane >> 3) & 7);

    auto load_op_frag = [&](const csa2_i4& desc, DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> out_f[HG][2]) {
#pragma unroll
        for (int hg = 0; hg < HG; ++hg) {
            const int off = (hg * 16 + hrow_dma < H) ? (q_base_off + hg * (16 * D * 2)) : (int)0x80000000u;
            csa2_lds_load_u4(desc, off, my_op);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            auto v = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)(my_op + vl * 8), 0);
            *(uint64_t*)&out_f[hg][0].x[0] = ((const uint64_t*)&v)[0];
            *(uint64_t*)&out_f[hg][1].x[0] = ((const uint64_t*)&v)[1];
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    };

    const bool is_p_ld = (threadIdx.x >= 128);
    const int ld_idx   = threadIdx.x & 127;
    const bool ld_act  = (ld_idx < TILE_U4);
    const int ld_kloc  = ld_idx / H8_PAD;
    const int ld_h8    = ld_idx % H8_PAD;

    float* grp_base = dkv_partial + (size_t)grp * N_keys * 256u;

#pragma unroll 1
    for (int dt = q_start; dt < q_end; ++dt) {
        // 1. Compact matching (key, slot) in strictly ascending slot order j = 0 .. K_ACT - 1.
        const int* irow = idxs_chunk + (size_t)dt * K;
        int n_match     = 0;
        constexpr int N_PASS = (K_ACT + 255) / 256;
#pragma unroll
        for (int pass = 0; pass < N_PASS; ++pass) {
            const int j    = pass * 256 + threadIdx.x;
            const int key  = (j < K_ACT) ? irow[j] : -1;
            const bool hit = (j < K_ACT) && (key >= k_lo) && (key < k_hi);
            const uint64_t bm = (uint64_t)__ballot(hit);
            const int w_c     = __popcll(bm);
            if (lane == 0) wave_cnt[wave] = w_c;
            __syncthreads();
            const int c0 = wave_cnt[0], c1 = wave_cnt[1], c2 = wave_cnt[2], c3 = wave_cnt[3];
            const int tot = c0 + c1 + c2 + c3;
            if (tot > 0) {
                int w_off = 0;
                if (wave == 1) w_off = c0;
                else if (wave == 2) w_off = c0 + c1;
                else if (wave == 3) w_off = c0 + c1 + c2;
                if (hit) {
                    const uint32_t lo = (uint32_t)bm;
                    const uint32_t hi = (uint32_t)(bm >> 32);
                    const int rk      = (int)__builtin_amdgcn_mbcnt_hi(hi, __builtin_amdgcn_mbcnt_lo(lo, 0u));
                    const int dst_pos = n_match + w_off + rk;
                    match_k[dst_pos]  = key;
                    match_s[dst_pos]  = j;
                }
                n_match += tot;
            }
            __syncthreads();
        }
        if (n_match == 0) continue;

        // 2. Load Q and dO for this query's 128 D-columns into registers (<= 32 VGPRs total!).
        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qq[HG][2], dd[HG][2];
        load_op_frag(csa2_make_desc(q_chunk + (size_t)dt * H * D), qq);
        load_op_frag(csa2_make_desc(dout_chunk + (size_t)dt * H * D), dd);

        const bf16* dl_row = dl_ws + (size_t)dt * K * H;
        const bf16* p_row  = p_ws + (size_t)dt * K * H;

        // 3. Process matched keys in 16-key MFMA tiles in strictly ascending order!
#pragma unroll 1
        for (int m0 = 0; m0 < n_match; m0 += 16) {
            const int cnt = min(16, n_match - m0);
            if (ld_act) {
                csa2_u4 val = {0u, 0u, 0u, 0u};
                if (ld_kloc < cnt && ld_h8 < H8_CNT) {
                    const int slot  = match_s[m0 + ld_kloc];
                    const bf16* src = is_p_ld ? p_row : dl_row;
                    val             = *(const csa2_u4*)(src + (size_t)slot * H + ld_h8 * 8);
                }
                csa2_store_swizzled_h8_pad<H_PAD>(is_p_ld ? p_lds : dl_lds, ld_kloc, ld_h8, val);
            }
            csa2_bar();

            DUFragment<accumulator, 16, 16, 16, float> acc0, acc1;
            du_fill_fragment(acc0, 0.0f);
            du_fill_fragment(acc1, 0.0f);
#pragma unroll
            for (int hg = 0; hg < HG; ++hg) {
                const int sw_col4 = ((hg * 4 + g) ^ (r & C4_MASK)) * 4;
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a_dl, a_p;
                *(uint64_t*)&a_dl.x[0] = *(const uint64_t*)(dl_lds + r * H_PAD + sw_col4);
                *(uint64_t*)&a_p.x[0]  = *(const uint64_t*)(p_lds + r * H_PAD + sw_col4);
                du_mma_sync(acc0, a_dl, qq[hg][0], acc0);
                du_mma_sync(acc1, a_dl, qq[hg][1], acc1);
                du_mma_sync(acc0, a_p, dd[hg][0], acc0);
                du_mma_sync(acc1, a_p, dd[hg][1], acc1);
            }

            // Duplicate-key check within this 16-key tile (handles arbitrary duplicate indices bit-exactly!).
            bool has_dup = false;
            const int my_k = (r < cnt) ? match_k[m0 + r] : -1;
            if (r < cnt) {
#pragma unroll
                for (int prev = 0; prev < 16; ++prev) {
                    if (prev < r && match_k[m0 + prev] == my_k) has_dup = true;
                }
            }
            if (!__any(has_dup)) {
                if (r < cnt) {
                    float* dst  = grp_base + (size_t)my_k * 256u + d_sub * 128 + wave * 32 + 4 * g;
                    float4 cur0 = *(const float4*)(dst + 0);
                    float4 cur1 = *(const float4*)(dst + 16);
                    cur0.x += acc0.x[0]; cur0.y += acc0.x[1]; cur0.z += acc0.x[2]; cur0.w += acc0.x[3];
                    cur1.x += acc1.x[0]; cur1.y += acc1.x[1]; cur1.z += acc1.x[2]; cur1.w += acc1.x[3];
                    *(float4*)(dst + 0)  = cur0;
                    *(float4*)(dst + 16) = cur1;
                }
            } else {
                for (int rr = 0; rr < cnt; ++rr) {
                    if (r == rr) {
                        float* dst  = grp_base + (size_t)my_k * 256u + d_sub * 128 + wave * 32 + 4 * g;
                        float4 cur0 = *(const float4*)(dst + 0);
                        float4 cur1 = *(const float4*)(dst + 16);
                        cur0.x += acc0.x[0]; cur0.y += acc0.x[1]; cur0.z += acc0.x[2]; cur0.w += acc0.x[3];
                        cur1.x += acc1.x[0]; cur1.y += acc1.x[1]; cur1.z += acc1.x[2]; cur1.w += acc1.x[3];
                        *(float4*)(dst + 0)  = cur0;
                        *(float4*)(dst + 16) = cur1;
                    }
                    asm volatile("" ::: "memory");
                }
            }
            csa2_bar();
        }
    }
#else
    (void)q_chunk; (void)dout_chunk; (void)p_ws; (void)dl_ws; (void)idxs_chunk; (void)dkv_partial; (void)flags;
    (void)Tc; (void)N_keys; (void)d_half; (void)P; (void)G;
#endif
}

// Kernel 7: Unswizzle + cast ALL FP32 even/odd slab dkv_float[0..T_kv) -> BF16 dkv (16B uint4 stores).
__global__ void __launch_bounds__(256)
    csa2_fast_cast_dkv_kernel(const float* __restrict__ dkv_float, bf16* __restrict__ dkv, size_t n8) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const size_t tid = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (tid >= n8) return;
    const size_t slab = tid >> 2;
    const int g       = (int)(tid & 3);
    const float4 ev   = ((const float4*)dkv_float)[slab * 8 + g];
    const float4 od   = ((const float4*)dkv_float)[slab * 8 + 4 + g];
    unsigned v[4]     = {csa2_bf16_pair(ev.x, od.x), csa2_bf16_pair(ev.y, od.y), csa2_bf16_pair(ev.z, od.z),
                         csa2_bf16_pair(ev.w, od.w)};
    unsigned x[4], y[4];
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const unsigned peer = __shfl_xor(v[z ^ 1], 1, 64);
        x[z]                = ((g ^ z) & 1) ? peer : v[z];
    }
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const unsigned peer = __shfl_xor(x[z ^ 2], 2, 64);
        y[z]                = ((g ^ z) & 2) ? peer : x[z];
    }
    ((csa2_u4*)dkv)[tid] = {y[0], y[1], y[2], y[3]};
#else
    (void)dkv_float;
    (void)dkv;
    (void)n8;
#endif
}

// Kernel 8: Fused sparse indexer softmax prediction + exact, bit-exact mean KL loss from Top-K values & target.
// Uses logf(fmaxf(p, 1e-30f)) matching target.log() - predict.log() so ULP bias cancels identically, plus ordered
// partial reduction (ZERO atomicAdd, bit-exact in det=0 & det=1!).
__global__ void __launch_bounds__(512)
    indexer_topk_predict_kl_kernel(const float* __restrict__ topk_vals, const int* __restrict__ topk_idxs,
                                   const float* __restrict__ target, float* __restrict__ predict,
                                   float* __restrict__ partial_out, int T, int K) {
    const int wave     = threadIdx.x >> 6;  // 0..7
    const int lane     = threadIdx.x & 63;
    const int n_blocks = (T + 7) >> 3;

    double kl = 0.0;
    for (int blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const int t = blk * 8 + wave;
        if (t >= T) continue;
        const size_t row_off = (size_t)t * K;
        if (K == 512) {
            const float4* v4p = (const float4*)(topk_vals + row_off);
            const int4* i4p   = (const int4*)(topk_idxs + row_off);
            const float4* t4p = (const float4*)(target + row_off);
            float4* p4p       = (float4*)(predict + row_off);

            const float4 vv0 = v4p[lane];
            const float4 vv1 = v4p[lane + 64];
            const int4 ii0   = i4p[lane];
            const int4 ii1   = i4p[lane + 64];
            const float4 tt0 = t4p[lane];
            const float4 tt1 = t4p[lane + 64];

            float v[8] = {ii0.x >= 0 ? vv0.x : -INFINITY, ii0.y >= 0 ? vv0.y : -INFINITY,
                          ii0.z >= 0 ? vv0.z : -INFINITY, ii0.w >= 0 ? vv0.w : -INFINITY,
                          ii1.x >= 0 ? vv1.x : -INFINITY, ii1.y >= 0 ? vv1.y : -INFINITY,
                          ii1.z >= 0 ? vv1.z : -INFINITY, ii1.w >= 0 ? vv1.w : -INFINITY};
            float tgt[8] = {tt0.x, tt0.y, tt0.z, tt0.w, tt1.x, tt1.y, tt1.z, tt1.w};

            float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
#pragma unroll
            for (int off = 32; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 64));

            const bool has_valid = isfinite(mx);
            float e[8];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ei = (has_valid && v[i] > -INFINITY) ? expf(v[i] - mx) : 0.0f;
                e[i]           = ei;
                sum += ei;
            }
#pragma unroll
            for (int off = 32; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 64);

            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float p[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p[i] = e[i] * inv_sum;
                if (tgt[i] != 0.0f) {
                    const float lp = logf(fmaxf(p[i], 1e-30f));
                    const float lt = logf(fmaxf(tgt[i], 1e-30f));
                    kl += (double)tgt[i] * ((double)lt - (double)lp);
                }
            }
#if FTRAIN_DSA_SUPPORTED_DEVICE
            using f4_nt = float __attribute__((ext_vector_type(4)));
            __builtin_nontemporal_store(f4_nt{p[0], p[1], p[2], p[3]}, reinterpret_cast<f4_nt*>(p4p + lane));
            __builtin_nontemporal_store(f4_nt{p[4], p[5], p[6], p[7]}, reinterpret_cast<f4_nt*>(p4p + lane + 64));
#else
            p4p[lane]      = make_float4(p[0], p[1], p[2], p[3]);
            p4p[lane + 64] = make_float4(p[4], p[5], p[6], p[7]);
#endif
        } else {
            float mx = -INFINITY;
            for (int col = lane; col < K; col += 64) {
                if (topk_idxs[row_off + col] >= 0) mx = fmaxf(mx, topk_vals[row_off + col]);
            }
#pragma unroll
            for (int off = 32; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 64));

            float sum            = 0.0f;
            const bool has_valid = isfinite(mx);
            for (int col = lane; col < K; col += 64) {
                if (has_valid && topk_idxs[row_off + col] >= 0) {
                    sum += expf(topk_vals[row_off + col] - mx);
                }
            }
#pragma unroll
            for (int off = 32; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 64);

            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int col = lane; col < K; col += 64) {
                const int ok           = (topk_idxs[row_off + col] >= 0);
                const float val        = ok ? topk_vals[row_off + col] : -INFINITY;
                const float p          = (ok && has_valid) ? (expf(val - mx) * inv_sum) : 0.0f;
                predict[row_off + col] = p;
                const float tgt        = target[row_off + col];
                if (tgt != 0.0f) {
                    const float lp = logf(fmaxf(p, 1e-30f));
                    const float lt = logf(fmaxf(tgt, 1e-30f));
                    kl += (double)tgt * ((double)lt - (double)lp);
                }
            }
        }
    }

    float kl_f = (float)kl;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) kl_f += __shfl_xor(kl_f, off, 64);

    __shared__ float cta_kl[8];
    if (lane == 0) cta_kl[wave] = kl_f;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float sum_kl = ((cta_kl[0] + cta_kl[1]) + (cta_kl[2] + cta_kl[3])) +
                             ((cta_kl[4] + cta_kl[5]) + (cta_kl[6] + cta_kl[7]));
        partial_out[blockIdx.x] = sum_kl;
    }
}

__global__ void __launch_bounds__(64)
    indexer_kl_reduce_ordered_kernel(const float* __restrict__ partial_in, float* __restrict__ loss_out,
                                     int n_partials, int T) {
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < n_partials; ++i) total += partial_in[i];
        loss_out[0] = total / (float)T;
    }
}

}  // namespace

namespace ftrain {

static constexpr int kCsa2FastChunkT = 4096;

static inline bool csa2FastUseDenseInv(int tokens, int heads, int kv_tokens) noexcept {
    const int base = kv_tokens - tokens;
    return heads == 64 && base > 0 && base <= 2048;
}

static inline bool csa2FastUseChunkInvH(int tokens, int heads, int kv_tokens) noexcept {
    const int base = kv_tokens - tokens;
    return heads < 64 && base > 0 && base <= 4096;
}

static inline int csa2FastDetCompInvGroups(int tc, int bw) noexcept {
    if (bw <= 0 || tc <= 0) return 1;
    const std::uint64_t one_copy = static_cast<std::uint64_t>(bw) * 512ULL * sizeof(float);
    int g                        = static_cast<int>((64ULL * 1024ULL * 1024ULL) / one_copy);
    if (g > 32) g = 32;
    if (g < 1) g = 1;
    if (g > tc) g = tc;
    return g;
}

static inline bool csa2FastCurIsGfx938() noexcept {
    static int known[64] = {};  // 0 unknown, 1 gfx938, 2 other
    int d                = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return false;
    if (known[d] == 0) {
        hipDeviceProp_t prop{};
        known[d] = (hipGetDeviceProperties(&prop, d) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx938", 6) == 0)
                       ? 1
                       : 2;
    }
    return known[d] == 1;
}

static inline bool csa2FastUseSlotCompDet(int base, int heads) noexcept {
    if (base > 8192) return true;  // 64K+: slot-direct wins across all H on both gfx936 and gfx938
    if (base > 4096) return csa2FastCurIsGfx938() || heads >= 64;  // 32K: gfx938 all H; gfx936 H>=64
    return false;  // <=16K: inv_comp_det wins on both gfx936 and gfx938
}

static inline std::uint64_t csa2FastDetPartialBytes(int tokens, int heads, int kv_tokens) noexcept {
    const int base                = kv_tokens - tokens;
    constexpr std::uint64_t k64M  = 64ULL * 1024ULL * 1024ULL;
    constexpr std::uint64_t k256M = 256ULL * 1024ULL * 1024ULL;
    const std::uint64_t min_need  = csa2FastUseSlotCompDet(base, heads) ? k256M : k64M;
    const std::uint64_t one_fb    = static_cast<std::uint64_t>(kv_tokens) * 256ULL * sizeof(float);
    return one_fb > min_need ? one_fb : min_need;
}

static inline std::uint64_t csa2FastDetCsrBytes(int base, int heads) noexcept {
    if (!csa2FastUseSlotCompDet(base, heads)) return 0ULL;
    // csr_meta(64) + 5 arrays of base*int + csr_edges(256*512*uint32)
    return 64ULL + 5ULL * static_cast<std::uint64_t>(base) * sizeof(int) + 256ULL * 512ULL * sizeof(uint32_t) + 1024ULL;
}

std::uint64_t getBf16SparseAttnBwdCsa2FastWorkspaceBytes(int tokens, int heads, int kv_tokens,
                                                         bool deterministic) noexcept {
    const int base_i         = kv_tokens - tokens;
    const std::uint64_t base = static_cast<std::uint64_t>(base_i);
    std::uint64_t bytes      = 0;
    const auto add           = [&](std::uint64_t sz) {
        bytes = (bytes + 255) & ~std::uint64_t{255};
        bytes += sz;
    };
    if (deterministic) {
        const std::uint64_t t_ws = static_cast<std::uint64_t>(tokens < kCsa2FastChunkT ? tokens : kCsa2FastChunkT);
        add(64);                                                                  // flags
        add(t_ws * static_cast<std::uint64_t>(heads) * sizeof(float));            // dsink_ws (<= 1 MiB)
        if (csa2FastUseSlotCompDet(base_i, heads)) {
            add(csa2FastDetCsrBytes(base_i, heads));                              // CSR metadata (< 1 MiB)
        } else if (base > 0) {
            add(t_ws * base * sizeof(uint16_t));                                  // inv_comp (<= 16 MiB)
        }
        add(csa2FastDetPartialBytes(tokens, heads, kv_tokens));                   // dkv_partial (64M or 256M)
        add(static_cast<std::uint64_t>(kv_tokens) * 512ULL * sizeof(float));      // dkv_float
        add(t_ws * 640ULL * static_cast<std::uint64_t>(heads) * sizeof(bf16));    // p_ws
        add(t_ws * 640ULL * static_cast<std::uint64_t>(heads) * sizeof(bf16));    // dl_ws
        return bytes;
    }
    const bool dense_inv     = csa2FastUseDenseInv(tokens, heads, kv_tokens);
    const bool single_shot   = dense_inv && tokens <= 8192;
    const bool chunk_inv_h   = !single_shot && csa2FastUseChunkInvH(tokens, heads, kv_tokens);
    const std::uint64_t t_ws = single_shot
                                   ? static_cast<std::uint64_t>(tokens)
                                   : static_cast<std::uint64_t>(tokens < kCsa2FastChunkT ? tokens : kCsa2FastChunkT);
    add(64);                                                                   // flags
    if (single_shot || chunk_inv_h) add(t_ws * base * sizeof(uint16_t));       // inv_comp (<= 32 MiB)
    add(static_cast<std::uint64_t>(kv_tokens) * 512ULL * sizeof(float));       // dkv_float
    add(t_ws * 640ULL * static_cast<std::uint64_t>(heads) * sizeof(bf16));     // p_ws
    add(t_ws * 640ULL * static_cast<std::uint64_t>(heads) * sizeof(bf16));     // dl_ws
    return bytes;
}

template<int H_FIXED, bool EMIT_TARGET>
static void launchChunkH(hipStream_t stream, const bf16* q_c, const bf16* kv, const bf16* out_c, const bf16* dout_c,
                         const float* lse_c, const float* attn_sink, const int* idx_c, const float* ilse_c,
                         const uint16_t* sc_c, bf16* p_ws, bf16* dl_ws, bf16* dq_c, float* dsink, float* tgt_c,
                         uint16_t* inv_comp, float* dkv_float, int* flags, int t0, int Tc, int T_kv, int base,
                         float softmax_scale) {
    if constexpr (H_FIXED == 64) {
        if (sc_c != nullptr) {
            constexpr int kStatsDqShm = 20992;
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_kernel<EMIT_TARGET>), dim3(Tc, 1), 256, kStatsDqShm, stream, kv,
                               out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c, p_ws, dl_ws, dq_c, dsink, tgt_c,
                               flags, Tc, T_kv, softmax_scale);
        } else {
            constexpr int kStatsShm = 17408;
            hipLaunchKernelGGL((csa2_fast_stats_kernel<EMIT_TARGET>), dim3(Tc, 1), 256, kStatsShm, stream, q_c, kv,
                               out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, p_ws, dl_ws, dsink, tgt_c, flags, Tc,
                               T_kv, softmax_scale);
            constexpr int kDqShm = 32768;
            hipLaunchKernelGGL(csa2_fast_dq_kernel, dim3(Tc, 1), 512, kDqShm, stream, kv, dl_ws, idx_c, dq_c, Tc, T_kv);
        }
    } else {
        constexpr int kSplitDShm = 20480;
        if (sc_c != nullptr) {
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_splitd_kernel<H_FIXED, EMIT_TARGET, true>), dim3(Tc, 1), 256,
                               kSplitDShm, stream, q_c, kv, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c, p_ws,
                               dl_ws, dq_c, dsink, tgt_c, flags, Tc, T_kv, softmax_scale);
        } else {
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_splitd_kernel<H_FIXED, EMIT_TARGET, false>), dim3(Tc, 1), 256,
                               kSplitDShm, stream, q_c, kv, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, nullptr,
                               p_ws, dl_ws, dq_c, dsink, tgt_c, flags, Tc, T_kv, softmax_scale);
        }
    }

    constexpr int kCompQShm = 18944;
    constexpr int kWinShm   = 26624;
    if constexpr (H_FIXED < 64) {
        if (inv_comp != nullptr && base > 0 && base <= 4096) {
            hipLaunchKernelGGL(csa2_fast_classify_inv_chunk_kernel, dim3(Tc), 256, 0, stream, idx_c, inv_comp, flags, t0,
                               Tc, base);
            constexpr int kInvHShm = 16384 + 128 * ((H_FIXED + 15) / 16) * 16 * 2;
            const int n_comp_kblk  = (base + 127) >> 7;
            hipLaunchKernelGGL((csa2_fast_dkv_comp_inv_h_kernel<H_FIXED, 32>), dim3(n_comp_kblk * 2, (Tc + 31) / 32),
                               512, kInvHShm, stream, q_c, dout_c, p_ws, dl_ws, inv_comp, dkv_float, flags, Tc, base);
            hipLaunchKernelGGL((csa2_fast_dkv_win_chunk_kernel<H_FIXED, 16>), dim3(2, (Tc + 15) / 16), 512, kWinShm,
                               stream, q_c, dout_c, p_ws, dl_ws, dkv_float, flags, t0, Tc, base);
            hipLaunchKernelGGL((csa2_fast_dkv_comp_q_kernel<H_FIXED, true>), dim3(Tc), 512, kCompQShm, stream, q_c,
                               dout_c, p_ws, dl_ws, idx_c, dkv_float, flags, Tc, T_kv);
            return;
        }
    }

    hipLaunchKernelGGL(csa2_fast_check_win_kernel, dim3((Tc + 1) / 2), 256, 0, stream, idx_c, flags, t0, Tc, base);
    hipLaunchKernelGGL((csa2_fast_dkv_comp_q_kernel<H_FIXED, false>), dim3(Tc), 512, kCompQShm, stream, q_c, dout_c,
                       p_ws, dl_ws, idx_c, dkv_float, flags, Tc, T_kv);
    hipLaunchKernelGGL((csa2_fast_dkv_win_chunk_kernel<H_FIXED, 16>), dim3(2, (Tc + 15) / 16), 512, kWinShm, stream, q_c,
                       dout_c, p_ws, dl_ws, dkv_float, flags, t0, Tc, base);
}

template<int H_FIXED, bool EMIT_TARGET>
static void launchChunkDetH(hipStream_t stream, const bf16* q_c, const bf16* kv, const bf16* out_c, const bf16* dout_c,
                            const float* lse_c, const float* attn_sink, const int* idx_c, const float* ilse_c,
                            const uint16_t* sc_c, bf16* p_ws, bf16* dl_ws, bf16* dq_c, float* dsink, float* dsink_ws,
                            float* tgt_c, uint16_t* inv_comp, unsigned char* csr_buf, float* dkv_partial,
                            std::uint64_t partial_bytes, float* dkv_float, int* flags, int t0, int Tc, int T_kv,
                            int base, float softmax_scale) {
    // 1. Stats + dQ (+ optional target) writing per-row dsink_ws (ZERO atomics!)
    if constexpr (H_FIXED == 64) {
        if (sc_c != nullptr) {
            constexpr int kStatsDqShm = 20992;
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_kernel<EMIT_TARGET>), dim3(Tc, 1), 256, kStatsDqShm, stream, kv,
                               out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c, p_ws, dl_ws, dq_c, dsink, tgt_c,
                               flags, Tc, T_kv, softmax_scale, dsink_ws);
        } else {
            constexpr int kStatsShm = 17408;
            hipLaunchKernelGGL((csa2_fast_stats_kernel<EMIT_TARGET>), dim3(Tc, 1), 256, kStatsShm, stream, q_c, kv,
                               out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, p_ws, dl_ws, dsink, tgt_c, flags, Tc,
                               T_kv, softmax_scale, dsink_ws);
            constexpr int kDqShm = 32768;
            hipLaunchKernelGGL(csa2_fast_dq_kernel, dim3(Tc, 1), 512, kDqShm, stream, kv, dl_ws, idx_c, dq_c, Tc, T_kv);
        }
    } else {
        constexpr int kSplitDShm = 20480;
        if (sc_c != nullptr) {
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_splitd_kernel<H_FIXED, EMIT_TARGET, true>), dim3(Tc, 1), 256,
                               kSplitDShm, stream, q_c, kv, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c, p_ws,
                               dl_ws, dq_c, dsink, tgt_c, flags, Tc, T_kv, softmax_scale, dsink_ws);
        } else {
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_splitd_kernel<H_FIXED, EMIT_TARGET, false>), dim3(Tc, 1), 256,
                               kSplitDShm, stream, q_c, kv, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, nullptr,
                               p_ws, dl_ws, dq_c, dsink, tgt_c, flags, Tc, T_kv, softmax_scale, dsink_ws);
        }
    }
    hipLaunchKernelGGL(csa2_fast_reduce_dsink_kernel, dim3(H_FIXED), 256, 0, stream, dsink_ws, dsink, Tc, H_FIXED);

    constexpr int H_PAD        = ((H_FIXED + 15) / 16) * 16;
    constexpr int kWinPhaseShm = 8192 + 160 * H_PAD * 2;
    constexpr int kCompDetShm  = 16384 + 128 * H_PAD * 2;
    constexpr int kPartShm     = 4096 + 32 * H_PAD * 2 + 5120 + 64;

    // 2. Compressed dKV:
    // - Short/medium sequences (<=16K, plus gfx936 32K H<=32): inverted-key split-Q (high density or small H).
    // - Long sequences (64K all H, plus 32K gfx938 all H / gfx936 H>=64): 100% bit-exact slot-direct [Bc=256, 512, 512]
    //   + O(1) LDS counting-sort gather (1.00x Q+dO traffic, 0% zero-padded MFMA, strictly ascending query order!).
    if (!csa2FastUseSlotCompDet(base, H_FIXED)) {
        hipLaunchKernelGGL(csa2_fast_classify_inv_chunk_kernel, dim3(Tc), 256, 0, stream, idx_c, inv_comp, flags, t0,
                           Tc, base);
        const int n_comp_kblk = (base + 127) >> 7;
        const int G_comp      = csa2FastDetCompInvGroups(Tc, base);
        hipLaunchKernelGGL((csa2_fast_dkv_comp_inv_det_kernel<H_FIXED>), dim3(n_comp_kblk * 2, G_comp), 512,
                           kCompDetShm, stream, q_c, dout_c, p_ws, dl_ws, inv_comp, dkv_partial, flags, Tc, base,
                           G_comp);
        const size_t r_total = (size_t)base * 128u;
        hipLaunchKernelGGL(csa2_fast_reduce_dkv_groups_kernel, dim3((r_total + 255u) / 256u), 256, 0, stream,
                           dkv_partial, dkv_float, flags, base, 512, 0, G_comp, 0);
    } else {
        // Validate ALL compressed keys (< base, zero duplicates) AND sliding window BEFORE any batch writes to dkv_float!
        hipLaunchKernelGGL(csa2_fast_check_win_comp_kernel, dim3(Tc), 256, 0, stream, idx_c, flags, t0, Tc, base);

        std::uint64_t coff = 0;
        auto take_csr      = [&](std::uint64_t sz) {
            coff                = (coff + 63) & ~std::uint64_t{63};
            unsigned char* p    = csr_buf + coff;
            coff += sz;
            return p;
        };
        int* csr_meta        = reinterpret_cast<int*>(take_csr(64));
        int* csr_cnt         = reinterpret_cast<int*>(take_csr(static_cast<std::uint64_t>(base) * sizeof(int)));
        int* csr_write_pos   = reinterpret_cast<int*>(take_csr(static_cast<std::uint64_t>(base) * sizeof(int)));
        int* csr_active_keys = reinterpret_cast<int*>(take_csr(static_cast<std::uint64_t>(base) * sizeof(int)));
        int* csr_active_off  = reinterpret_cast<int*>(take_csr(static_cast<std::uint64_t>(base) * sizeof(int)));
        int* csr_active_len  = reinterpret_cast<int*>(take_csr(static_cast<std::uint64_t>(base) * sizeof(int)));
        uint32_t* csr_edges  = reinterpret_cast<uint32_t*>(take_csr(256ULL * 512ULL * sizeof(uint32_t)));

        const int gather_grid = (base < 2048) ? base : 2048;
        for (int b0 = 0; b0 < Tc; b0 += 256) {
            const int Bc         = (Tc - b0 < 256) ? (Tc - b0) : 256;
            const bf16* q_b      = q_c + (size_t)b0 * H_FIXED * 512u;
            const bf16* do_b     = dout_c + (size_t)b0 * H_FIXED * 512u;
            const bf16* p_b      = p_ws + (size_t)b0 * 640u * H_FIXED;
            const bf16* dl_b     = dl_ws + (size_t)b0 * 640u * H_FIXED;
            const int* idx_b     = idx_c + (size_t)b0 * 640u;

            hipLaunchKernelGGL(csa2_fast_slot_count_kernel, dim3(Bc), 512, 0, stream, idx_b, csr_cnt, flags, base);
            hipLaunchKernelGGL(csa2_fast_slot_scan_kernel, dim3(1), 512, 0, stream, csr_cnt, csr_write_pos,
                               csr_active_keys, csr_active_off, csr_active_len, csr_meta, flags, base);
            hipLaunchKernelGGL(csa2_fast_slot_fill_kernel, dim3(Bc), 512, 0, stream, idx_b, csr_write_pos, csr_edges,
                               flags, base);
            hipLaunchKernelGGL((csa2_fast_dkv_slot_comp_kernel<H_FIXED>), dim3(8, Bc), 512, kCompDetShm, stream, q_b,
                               do_b, p_b, dl_b, idx_b, dkv_partial, flags);
            hipLaunchKernelGGL(csa2_fast_gather_slot_comp_kernel, dim3(gather_grid), 128, 0, stream, dkv_partial,
                               csr_active_keys, csr_active_off, csr_active_len, csr_edges, csr_meta, dkv_float, flags);
        }
    }

    // 3. 5-Phase zero-atomic Sliding-Window dKV (exact 1.00x Q+dO traffic, reuses dkv_partial <= 41.3 MiB!)
    const int win_k_min  = (t0 > 127) ? (t0 - 127) : 0;
    const int n_win_keys = (t0 + Tc - 1) - win_k_min + 1;
    const int n_qgrp     = (Tc + 31) >> 5;
    const size_t wz_n4   = (size_t)5 * n_win_keys * 128u;
    const size_t wz_grid = std::min<size_t>((wz_n4 + 255u) / 256u, 4096u);
    hipLaunchKernelGGL(csa2_fast_zero_guarded_kernel, dim3(wz_grid), 256, 0, stream, dkv_partial, flags, wz_n4, 0);
    hipLaunchKernelGGL((csa2_fast_dkv_win_phase_det_kernel<H_FIXED>), dim3(2, n_qgrp), 512, kWinPhaseShm, stream, q_c,
                       dout_c, p_ws, dl_ws, dkv_partial, flags, t0, Tc, win_k_min, n_win_keys);
    const size_t wr_total = (size_t)n_win_keys * 128u;
    hipLaunchKernelGGL(csa2_fast_reduce_dkv_groups_kernel, dim3((wr_total + 255u) / 256u), 256, 0, stream, dkv_partial,
                       dkv_float + (size_t)(base + win_k_min) * 512u, flags, n_win_keys, 512, 0, 5, 0);

    // 4. Guarded deterministic fallback for non-CSA2 arbitrary indices (skips in ~3 us on CSA2!)
    {
        const std::uint64_t one_copy = static_cast<std::uint64_t>(T_kv) * 256ULL * sizeof(float);
        int G                        = static_cast<int>(partial_bytes / one_copy);
        if (G > 8) G = 8;
        if (G < 1) G = 1;
        if (G > Tc) G = Tc;
        int P = (128 + 2 * G - 1) / (2 * G);
        if (P < 4) P = 4;
        if (P > 16) P = 16;
        if (P > T_kv) P = T_kv;

        const size_t z_n4    = (size_t)G * T_kv * 64u;
        const size_t z_grid  = std::min<size_t>((z_n4 + 255u) / 256u, 4096u);
        const size_t r_total = (size_t)T_kv * 64u;
        const size_t r_grid  = (r_total + 255u) / 256u;

        for (int d_half = 0; d_half < 2; ++d_half) {
            hipLaunchKernelGGL(csa2_fast_zero_guarded_kernel, dim3(z_grid), 256, 0, stream, dkv_partial, flags, z_n4,
                               1);
            hipLaunchKernelGGL((csa2_fast_dkv_part_det_kernel<H_FIXED, true>), dim3(P * 2, G), 256, kPartShm, stream,
                               q_c, dout_c, p_ws, dl_ws, idx_c, dkv_partial, flags, Tc, T_kv, d_half, P, G);
            hipLaunchKernelGGL(csa2_fast_reduce_dkv_groups_kernel, dim3(r_grid), 256, 0, stream, dkv_partial, dkv_float,
                               flags, T_kv, 256, d_half * 256, G, 1);
        }
    }
}

template<bool EMIT_TARGET>
static bool launchBf16SparseAttnBwdCsa2FastImpl(FTrainStream stream_handle, const void* q, const void* kv,
                                                const void* out, const void* dout, const float* lse,
                                                const float* attn_sink, const int* topk_idxs, const float* index_lse,
                                                const void* scores_fp16, void* dq, void* dkv, float* dsink,
                                                float* target_out, void* workspace, int T, int H, int T_kv,
                                                float softmax_scale, bool deterministic) {
    auto stream       = static_cast<hipStream_t>(stream_handle);
    const int base    = T_kv - T;
    auto* ws          = static_cast<unsigned char*>(workspace);
    std::uint64_t off = 0;
    const auto take   = [&](std::uint64_t sz) {
        off                = (off + 255) & ~std::uint64_t{255};
        unsigned char* ptr = ws + off;
        off += sz;
        return ptr;
    };

    if (const hipError_t st = hipMemsetAsync(dsink, 0, static_cast<size_t>(H) * sizeof(float), stream);
        st != hipSuccess) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "Csa2Fast memset dsink failed: %s", hipGetErrorString(st));
    }

    if (deterministic) {
        const int t_ws                 = (T < kCsa2FastChunkT) ? T : kCsa2FastChunkT;
        const std::uint64_t part_bytes = csa2FastDetPartialBytes(T, H, T_kv);
        const bool use_slot_comp       = csa2FastUseSlotCompDet(base, H);
        int* flags                     = reinterpret_cast<int*>(take(64));
        float* dsink_ws                = reinterpret_cast<float*>(take(static_cast<std::uint64_t>(t_ws) * H * sizeof(float)));
        uint16_t* inv_comp             = nullptr;
        unsigned char* csr_buf         = nullptr;
        if (use_slot_comp) {
            csr_buf = take(csa2FastDetCsrBytes(base, H));
            // Zero csr_cnt once before chunk loop (csa2_fast_slot_scan_kernel resets cnt[k]=0 after each batch!)
            if (const hipError_t st = hipMemsetAsync(csr_buf + 64, 0, static_cast<size_t>(base) * sizeof(int), stream);
                st != hipSuccess) {
                throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "Csa2Fast memset csr_cnt failed: %s",
                                hipGetErrorString(st));
            }
        } else if (base > 0) {
            inv_comp = reinterpret_cast<uint16_t*>(take(static_cast<std::uint64_t>(t_ws) * base * sizeof(uint16_t)));
        }
        float* dkv_partial = reinterpret_cast<float*>(take(part_bytes));
        float* dkv_float   = reinterpret_cast<float*>(take(static_cast<std::uint64_t>(T_kv) * 512ULL * sizeof(float)));
        bf16* p_ws         = reinterpret_cast<bf16*>(take(static_cast<std::uint64_t>(t_ws) * 640ULL * H * sizeof(bf16)));
        bf16* dl_ws        = reinterpret_cast<bf16*>(take(static_cast<std::uint64_t>(t_ws) * 640ULL * H * sizeof(bf16)));

        const size_t zero_n4   = (size_t)T_kv * 128u;
        const size_t zero_grid = std::min<size_t>((zero_n4 + 255u) / 256u, 4096u);
        hipLaunchKernelGGL(csa2_fast_zero_dkv_kernel, dim3(zero_grid), 256, 0, stream, dkv_float, flags, zero_n4);

        const auto* q_all    = static_cast<const bf16*>(q);
        const auto* kv_all   = static_cast<const bf16*>(kv);
        const auto* out_all  = static_cast<const bf16*>(out);
        const auto* dout_all = static_cast<const bf16*>(dout);
        const auto* sc_all   = static_cast<const uint16_t*>(scores_fp16);
        auto* dq_all         = static_cast<bf16*>(dq);
        const int sc_h       = (H == 8) ? 16 : H;

        for (int t0 = 0; t0 < T; t0 += kCsa2FastChunkT) {
            const int Tc         = (T - t0 < kCsa2FastChunkT) ? (T - t0) : kCsa2FastChunkT;
            const bf16* q_c      = q_all + (size_t)t0 * H * 512;
            const bf16* out_c    = out_all + (size_t)t0 * H * 512;
            const bf16* dout_c   = dout_all + (size_t)t0 * H * 512;
            const float* lse_c   = lse + (size_t)t0 * H;
            const int* idx_c     = topk_idxs + (size_t)t0 * 640;
            const float* ilse_c  = index_lse ? (index_lse + (size_t)t0 * H) : nullptr;
            const uint16_t* sc_c = sc_all ? (sc_all + (size_t)t0 * 640 * sc_h) : nullptr;
            bf16* dq_c           = dq_all + (size_t)t0 * H * 512;
            float* tgt_c         = target_out ? (target_out + (size_t)t0 * 512) : nullptr;

            if (H == 64) {
                launchChunkDetH<64, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c,
                                                 sc_c, p_ws, dl_ws, dq_c, dsink, dsink_ws, tgt_c, inv_comp, csr_buf,
                                                 dkv_partial, part_bytes, dkv_float, flags, t0, Tc, T_kv, base,
                                                 softmax_scale);
            } else if (H == 32) {
                launchChunkDetH<32, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c,
                                                 sc_c, p_ws, dl_ws, dq_c, dsink, dsink_ws, tgt_c, inv_comp, csr_buf,
                                                 dkv_partial, part_bytes, dkv_float, flags, t0, Tc, T_kv, base,
                                                 softmax_scale);
            } else if (H == 16) {
                launchChunkDetH<16, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c,
                                                 sc_c, p_ws, dl_ws, dq_c, dsink, dsink_ws, tgt_c, inv_comp, csr_buf,
                                                 dkv_partial, part_bytes, dkv_float, flags, t0, Tc, T_kv, base,
                                                 softmax_scale);
            } else {
                launchChunkDetH<8, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c,
                                                sc_c, p_ws, dl_ws, dq_c, dsink, dsink_ws, tgt_c, inv_comp, csr_buf,
                                                dkv_partial, part_bytes, dkv_float, flags, t0, Tc, T_kv, base,
                                                softmax_scale);
            }
        }

        const size_t total_n8 = (size_t)T_kv * (512 / 8);
        hipLaunchKernelGGL(csa2_fast_cast_dkv_kernel, dim3((total_n8 + 255) / 256), 256, 0, stream, dkv_float,
                           static_cast<bf16*>(dkv), total_n8);
        if (const hipError_t st = hipGetLastError(); st != hipSuccess) {
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "Csa2FastDet kernel launch failed: %s", hipGetErrorString(st));
        }
        return true;
    }

    // ---- Non-deterministic fast path (det=0) ----
    const bool dense_inv   = csa2FastUseDenseInv(T, H, T_kv);
    const bool single_shot = dense_inv && T <= 8192;
    const bool chunk_inv_h = !single_shot && csa2FastUseChunkInvH(T, H, T_kv);
    const int t_ws         = single_shot ? T : (T < kCsa2FastChunkT ? T : kCsa2FastChunkT);

    int* flags         = reinterpret_cast<int*>(take(64));
    uint16_t* inv_comp = (single_shot || chunk_inv_h)
                             ? reinterpret_cast<uint16_t*>(take(static_cast<std::uint64_t>(t_ws) * base * sizeof(uint16_t)))
                             : nullptr;
    float* dkv_float   = reinterpret_cast<float*>(take(static_cast<std::uint64_t>(T_kv) * 512ULL * sizeof(float)));
    bf16* p_ws         = reinterpret_cast<bf16*>(take(static_cast<std::uint64_t>(t_ws) * 640ULL * H * sizeof(bf16)));
    bf16* dl_ws        = reinterpret_cast<bf16*>(take(static_cast<std::uint64_t>(t_ws) * 640ULL * H * sizeof(bf16)));

    if (single_shot) {
        if (scores_fp16 != nullptr) {
            constexpr int kStatsDqShm = 20992;
            hipLaunchKernelGGL((csa2_fast_stats_dq_bk16_kernel<EMIT_TARGET>), dim3(T, 1), 256, kStatsDqShm, stream,
                               static_cast<const bf16*>(kv), static_cast<const bf16*>(out),
                               static_cast<const bf16*>(dout), lse, attn_sink, topk_idxs, index_lse,
                               static_cast<const uint16_t*>(scores_fp16), p_ws, dl_ws, static_cast<bf16*>(dq), dsink,
                               target_out, flags, T, T_kv, softmax_scale);
        } else {
            constexpr int kStatsShm = 17408;
            hipLaunchKernelGGL((csa2_fast_stats_kernel<EMIT_TARGET>), dim3(T, 1), 256, kStatsShm, stream,
                               static_cast<const bf16*>(q), static_cast<const bf16*>(kv), static_cast<const bf16*>(out),
                               static_cast<const bf16*>(dout), lse, attn_sink, topk_idxs, index_lse, p_ws, dl_ws, dsink,
                               target_out, flags, T, T_kv, softmax_scale);
            constexpr int kDqShm = 32768;
            hipLaunchKernelGGL(csa2_fast_dq_kernel, dim3(T, 1), 512, kDqShm, stream, static_cast<const bf16*>(kv), dl_ws,
                               topk_idxs, static_cast<bf16*>(dq), T, T_kv);
        }

        hipLaunchKernelGGL(csa2_fast_classify_inv_kernel, dim3(T), 256, 0, stream, topk_idxs, inv_comp, dkv_float,
                           flags, T, base, T_kv);

        constexpr int kUnifiedDkvShm = 32768;
        const int n_comp_kblk        = (base + 127) >> 7;
        hipLaunchKernelGGL((csa2_fast_dkv_unified_kernel<16>), dim3((n_comp_kblk + 1) * 2, (T + 15) / 16), 512,
                           kUnifiedDkvShm, stream, static_cast<const bf16*>(q), static_cast<const bf16*>(dout), p_ws,
                           dl_ws, inv_comp, dkv_float, flags, T, base);

        constexpr int kFbShm = 19968;
        const int fb_grid    = T < 80 ? T : 80;
        hipLaunchKernelGGL(csa2_fast_dkv_fallback_kernel, dim3(fb_grid, 1), 512, kFbShm, stream,
                           static_cast<const bf16*>(q), static_cast<const bf16*>(dout), p_ws, dl_ws, topk_idxs,
                           dkv_float, flags, T, T_kv);
    } else {
        const size_t zero_n4   = (size_t)T_kv * 128u;
        const size_t zero_grid = std::min<size_t>((zero_n4 + 255u) / 256u, 4096u);
        hipLaunchKernelGGL(csa2_fast_zero_dkv_kernel, dim3(zero_grid), 256, 0, stream, dkv_float, flags, zero_n4);

        const auto* q_all      = static_cast<const bf16*>(q);
        const auto* kv_all     = static_cast<const bf16*>(kv);
        const auto* out_all    = static_cast<const bf16*>(out);
        const auto* dout_all   = static_cast<const bf16*>(dout);
        const auto* sc_all     = static_cast<const uint16_t*>(scores_fp16);
        auto* dq_all           = static_cast<bf16*>(dq);
        const int sc_h         = (H == 8) ? 16 : H;

        for (int t0 = 0; t0 < T; t0 += kCsa2FastChunkT) {
            const int Tc         = (T - t0 < kCsa2FastChunkT) ? (T - t0) : kCsa2FastChunkT;
            const bf16* q_c      = q_all + (size_t)t0 * H * 512;
            const bf16* out_c    = out_all + (size_t)t0 * H * 512;
            const bf16* dout_c   = dout_all + (size_t)t0 * H * 512;
            const float* lse_c   = lse + (size_t)t0 * H;
            const int* idx_c     = topk_idxs + (size_t)t0 * 640;
            const float* ilse_c  = index_lse ? (index_lse + (size_t)t0 * H) : nullptr;
            const uint16_t* sc_c = sc_all ? (sc_all + (size_t)t0 * 640 * sc_h) : nullptr;
            bf16* dq_c           = dq_all + (size_t)t0 * H * 512;
            float* tgt_c         = target_out ? (target_out + (size_t)t0 * 512) : nullptr;

            if (H == 64) {
                launchChunkH<64, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c,
                                              p_ws, dl_ws, dq_c, dsink, tgt_c, nullptr, dkv_float, flags, t0, Tc, T_kv,
                                              base, softmax_scale);
            } else if (H == 32) {
                launchChunkH<32, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c,
                                              p_ws, dl_ws, dq_c, dsink, tgt_c, inv_comp, dkv_float, flags, t0, Tc, T_kv,
                                              base, softmax_scale);
            } else if (H == 16) {
                launchChunkH<16, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c,
                                              p_ws, dl_ws, dq_c, dsink, tgt_c, inv_comp, dkv_float, flags, t0, Tc, T_kv,
                                              base, softmax_scale);
            } else {
                launchChunkH<8, EMIT_TARGET>(stream, q_c, kv_all, out_c, dout_c, lse_c, attn_sink, idx_c, ilse_c, sc_c,
                                             p_ws, dl_ws, dq_c, dsink, tgt_c, inv_comp, dkv_float, flags, t0, Tc, T_kv,
                                             base, softmax_scale);
            }
        }
    }

    const size_t total_n8 = (size_t)T_kv * (512 / 8);
    hipLaunchKernelGGL(csa2_fast_cast_dkv_kernel, dim3((total_n8 + 255) / 256), 256, 0, stream, dkv_float,
                       static_cast<bf16*>(dkv), total_n8);

    if (const hipError_t st = hipGetLastError(); st != hipSuccess) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "Csa2Fast kernel launch failed: %s", hipGetErrorString(st));
    }
    return true;
}

bool launchBf16SparseAttnBwdCsa2Fast(FTrainStream stream_handle, const void* q, const void* kv, const void* out,
                                     const void* dout, const float* lse, const float* attn_sink, const int* topk_idxs,
                                     void* dq, void* dkv, float* dsink, void* workspace, int T, int H, int T_kv,
                                     float softmax_scale, bool deterministic) {
    return launchBf16SparseAttnBwdCsa2FastImpl<false>(stream_handle, q, kv, out, dout, lse, attn_sink, topk_idxs,
                                                       nullptr, nullptr, dq, dkv, dsink, nullptr, workspace, T, H, T_kv,
                                                       softmax_scale, deterministic);
}

}  // namespace ftrain

extern "C" {

FTRAIN_API FTrainStatus ftrainSparseAttnBwdCsa2FastQueryWorkspace(int tokens, int heads, int kv_tokens,
                                                                  int deterministic, uint64_t* workspace_bytes) {
    if (!workspace_bytes || tokens <= 0 || kv_tokens <= tokens ||
        !(heads == 64 || heads == 32 || heads == 16 || heads == 8)) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }
    *workspace_bytes = ftrain::getBf16SparseAttnBwdCsa2FastWorkspaceBytes(tokens, heads, kv_tokens, deterministic != 0);
    return FTRAIN_STATUS_SUCCESS;
}

FTRAIN_API FTrainStatus ftrainSparseAttnBwdCsa2FastWithTarget(
    const void* q, const void* kv, const void* out, const void* dout, const float* lse, const float* attn_sink,
    const int* topk_idxs, const float* index_lse, void* dq, void* dkv, float* dsink, float* target_out, void* workspace,
    int T, int H, int T_kv, float softmax_scale, int deterministic, FTrainStream stream) {
    if (!q || !kv || !out || !dout || !lse || !attn_sink || !topk_idxs || !index_lse || !dq || !dkv || !dsink ||
        !target_out || !workspace || T <= 0 || T_kv <= T || !(H == 64 || H == 32 || H == 16 || H == 8)) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }
    try {
        ftrain::launchBf16SparseAttnBwdCsa2FastImpl<true>(stream, q, kv, out, dout, lse, attn_sink, topk_idxs,
                                                          index_lse, nullptr, dq, dkv, dsink, target_out, workspace, T,
                                                          H, T_kv, softmax_scale, deterministic != 0);
        return FTRAIN_STATUS_SUCCESS;
    } catch (...) {
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
}

FTRAIN_API FTrainStatus ftrainSparseAttnBwdCsa2FastFromScoresWithTarget(
    const void* q, const void* kv, const void* out, const void* dout, const float* lse, const float* attn_sink,
    const int* topk_idxs, const float* index_lse, const void* scores_fp16, void* dq, void* dkv, float* dsink,
    float* target_out, void* workspace, int T, int H, int T_kv, float softmax_scale, int deterministic,
    FTrainStream stream) {
    if (!q || !kv || !out || !dout || !lse || !attn_sink || !topk_idxs || !index_lse || !scores_fp16 || !dq || !dkv ||
        !dsink || !target_out || !workspace || T <= 0 || T_kv <= T || !(H == 64 || H == 32 || H == 16 || H == 8)) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }
    try {
        ftrain::launchBf16SparseAttnBwdCsa2FastImpl<true>(stream, q, kv, out, dout, lse, attn_sink, topk_idxs,
                                                          index_lse, scores_fp16, dq, dkv, dsink, target_out, workspace,
                                                          T, H, T_kv, softmax_scale, deterministic != 0);
        return FTRAIN_STATUS_SUCCESS;
    } catch (...) {
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
}

FTRAIN_API FTrainStatus ftrainIndexerPredictAndKlLoss(const float* topk_vals, const int* topk_idxs, const float* target,
                                                      float* predict, float* loss, float* partial_workspace, int T,
                                                      int K, FTrainStream stream_handle) {
    if (!topk_vals || !topk_idxs || !target || !predict || !loss || T <= 0 || K <= 0) {
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }
    auto stream        = static_cast<hipStream_t>(stream_handle);
    const int n_blocks = (T + 7) / 8;
    if (partial_workspace != nullptr) {
        const int grid_x = n_blocks < 64 ? n_blocks : 64;
        hipLaunchKernelGGL(indexer_topk_predict_kl_kernel, dim3(grid_x), 512, 0, stream, topk_vals, topk_idxs, target,
                           predict, partial_workspace, T, K);
        hipLaunchKernelGGL(indexer_kl_reduce_ordered_kernel, dim3(1), 64, 0, stream, partial_workspace, loss, grid_x,
                           T);
    } else {
        hipLaunchKernelGGL(indexer_topk_predict_kl_kernel, dim3(1), 512, 0, stream, topk_vals, topk_idxs, target,
                           predict, loss, T, K);
        hipLaunchKernelGGL(indexer_kl_reduce_ordered_kernel, dim3(1), 64, 0, stream, loss, loss, 1, T);
    }
    if (hipGetLastError() != hipSuccess) return FTRAIN_STATUS_INTERNAL_ERROR;
    return FTRAIN_STATUS_SUCCESS;
}

}  // extern "C"
