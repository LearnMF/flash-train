// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Vendored from the hip_kda G2 kernels (csrc/g2); kept byte-aligned with upstream.
// clang-format off
// G2 common device helpers -- extracted verbatim from the verified prototypes.
//   g2_engine.hip sha256(ca9f6fa3...)  : bf16/v4bh/f4/mmac/bf_rne/lds_barrier/ld8
//   p3_wy.hip     sha256(260f2315...)  : ld16f/bfr/bf2f/pi16/xsum16/msum
// The two prototypes name the same helpers differently (bf_rne vs bfr); both spellings
// are kept so the extracted kernel bodies stay byte-identical to their sources.
#ifndef G2_COMMON_H
#define G2_COMMON_H

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "flash_train/env.h"

namespace g2 {

typedef short v4bh __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __hip_bfloat16 bf16;

__device__ __forceinline__ int c_row(int l) { return l & 15; }
// C-fragment column mapping of the 16x16x16 MMAC on gfx936 (validated at runtime by
// the prototype selftest): element e of lane l sits at column (l >> 4) + 4 * e.
__device__ __forceinline__ int c_col(int l, int e) { return (l >> 4) + 4 * e; }

#if defined(__gfx938__) || (defined(__gfx946__) && !defined(G2_946_CONSERVATIVE))
#define G2_ARCH_938P 1
#else
#define G2_ARCH_938P 0
#endif

#if defined(__gfx946__) && !defined(G2_946_CONSERVATIVE)
#define G2_ARCH_946 1
#else
#define G2_ARCH_946 0
#endif

__device__ __forceinline__ f4 mmac(v4bh a, v4bh b, f4 c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#elif (defined(__gfx938__) || defined(__gfx946__)) && __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts)
    // gfx938/gfx946 native MMAC builtin with lit = lts = false: the same operation as gfx936's
    // v_mmac (bit-identical); the generic amdgcn builtin lowers with lit / lts set on gfx938.
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#else
    __builtin_trap();  // gfx936-only matrix instruction: the KDA Primitives reject other archs
    return c;
#endif
}
__device__ __forceinline__ short bfbits(float x) {
    return (short)__bfloat16_as_ushort(__float2bfloat16(x));
}
// CTA barrier that orders LDS only.  HIP's __syncthreads() also drains vmcnt, which
// would force every in-flight next-chunk prefetch to land before the barrier.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ v4bh ld8(const bf16* p) {  // 4 consecutive bf16 (8-byte aligned)
    return *reinterpret_cast<const v4bh*>(p);
}
__device__ __forceinline__ f4 ld16f(const float* p) { return *reinterpret_cast<const f4*>(p); }

#if G2_ARCH_938P
#define G2_SIGFAST 1
// kra P-938sg: the sigmoid's expf and divide without their range handling, valid where proven exhaustively on gfx938
// (rcp_exh.hip / exp_exh.hip): expf_core == expf for every fp32 |x| <= 87 and every NaN (the ocml sequence of the
// prep_a ISA minus the overflow / underflow selects); rcp1 == 1.f / d for every fp32 d in [1, 2^126) (the divide
// sequence with numerator 1, no scale / fixup; NaN payloads differ, so NaN takes the reference path).
__device__ __forceinline__ float expf_core(float x) {
    #pragma clang fp contract(off)
    const float ph = x * __uint_as_float(0x3fb8aa3bu);
    float pl = __builtin_fmaf(x, __uint_as_float(0x3fb8aa3bu), -ph);
    const float e = __builtin_rintf(ph);
    pl = __builtin_fmaf(x, __uint_as_float(0x32a5705fu), pl);
    const float t = (ph - e) + pl;
    return __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(t), (int)e);
}
__device__ __forceinline__ float rcp1(float d) {
    #pragma clang fp contract(off)
    const float r0 = __builtin_amdgcn_rcpf(d);
    const float r1 = __builtin_fmaf(__builtin_fmaf(-d, r0, 1.f), r0, r0);
    const float q1 = __builtin_fmaf(__builtin_fmaf(-d, r1, 1.f), r1, r1);
    return __builtin_fmaf(__builtin_fmaf(-d, q1, 1.f), r1, q1);
}
// wave-uniform selector: every argument |x| <= 87 and none NaN (a NaN anywhere makes the running sum NaN)
__device__ __forceinline__ void g2_sig_acc(float x, float& mx, float& sx) { mx = fmaxf(mx, fabsf(x)); sx += x; }
__device__ __forceinline__ bool g2_sig_fast(float mx, float sx) { return __all(mx <= 87.f && sx == sx); }
// kra P-938b1 (B class, numerics change -- gated against the FP64 oracle): the safe-gate sigmoid as bare v_exp_f32 +
// v_rcp_f32 (~1e-6 relative), applied consistently in prep_a, the backward gate kernel and bwd_tail
#ifndef KDA_B1_SIG
#define KDA_B1_SIG 1
#endif
// kra P-938t2 (B class, numerics change -- gated against the FP64 oracle): bwd_tail's per-CTA dA_log partial (512
// fp32 terms) as 64 lane runs of 8 + a fixed shfl-xor tree on wave 0, instead of one lane's 512-add chain
#ifndef KDA_B2_TREE
#define KDA_B2_TREE 1
#endif
__device__ __forceinline__ float g2_sig_b1(float x) {
    return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
}
#endif

// kra P-938t: gfx938/gfx946 MLS as a tile copier: one wave instruction moves 32 rows x 64 B (row stride stride_b16
// 2-byte elements) from memory into 2 KB of LDS, no VGPRs, 0.29x the TA work per byte of per-lane loads.
// On gfx946 (Shaobo), MLS writes LDS with 64-bank hardware swizzle (g2_mls_off_f) and supports bps=1 Bypass L1
// tracked by independent s_waitcnt_vbcnt 0.
#if G2_ARCH_938P && !defined(G2_946_NO_MLS) && __has_builtin(__builtin_hcu_matrix_load_32x32_b16)
#define G2_MLS938 1
#if G2_ARCH_946
#define G2_MLS946_SWIZZLE 1
#else
#define G2_MLS946_SWIZZLE 0
#endif
__device__ __forceinline__ void g2_mls_tile(const void* g, int stride_b16, void* lds) {
    typedef int v4i_t __attribute__((ext_vector_type(4)));
    const uint64_t a = reinterpret_cast<uint64_t>(g) & 0xffffffffffffull;
    v4i_t r;
    r[0] = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
    r[1] = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
    r[2] = __builtin_amdgcn_readfirstlane(stride_b16);
    r[3] = 0;
    const int so = __builtin_amdgcn_readfirstlane((int)(size_t)lds);
#if G2_ARCH_946 && !defined(G2_946_NO_BPS)
    // Emit bps=1 MLS via inline asm so dcc SIInsertWaitcnts keeps fine-grained vmcnt tracking decoupled from vbcnt.
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("matrix_load_32x32_b16 %0 %1 bps lds" :: "s"(r), "s"(so) : "memory");
    __builtin_amdgcn_sched_barrier(0);
#elif defined(G2_MLS_HAS_BPS) || G2_ARCH_946
    __builtin_hcu_matrix_load_32x32_b16(r, (__attribute__((address_space(3))) short*)(so), 0, 0, 0, 0, 0, false);
#else
    __builtin_hcu_matrix_load_32x32_b16(r, (__attribute__((address_space(3))) short*)(so), 0, 0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void g2_mls_wait() {
#if G2_ARCH_946 && !defined(G2_946_NO_BPS)
    asm volatile("s_waitcnt_vbcnt 0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}
// gfx946 64-bank Swizzle inverse for a 32-row x 64-byte (512-float) MLS tile at any 2 KB-aligned LDS offset:
// Hardware-verified on gfx946 (0/512 mismatches for both bps=0 and bps=1):
//   odd2k = (lds_byte_offset >> 11) & 1
//   sr = r ^ (odd2k << 1) ^ (r >> 4),  sc4 = (c >> 2) ^ ((r >> 2) & 3)
#if G2_ARCH_946 && __has_builtin(__builtin_hcu_matrix_store_32x32_b16_lds)
__device__ __forceinline__ void g2_mstore_tile_lds(void* dst, int stride_b16, const void* lds_tile) {
    typedef int v4i_t __attribute__((ext_vector_type(4)));
    const uint64_t a = reinterpret_cast<uint64_t>(dst) & 0xffffffffffffull;
    v4i_t r;
    r[0] = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
    r[1] = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
    r[2] = __builtin_amdgcn_readfirstlane(stride_b16);
    r[3] = 0;
    const int so = __builtin_amdgcn_readfirstlane((int)(size_t)lds_tile);
    __builtin_hcu_matrix_store_32x32_b16_lds(r, (__attribute__((address_space(3))) short*)(so), 0, false, false, true, true);
}
#endif
__device__ __forceinline__ int g2_mls_off_f(int r, int c, int odd2k = 0) {
#if G2_MLS946_SWIZZLE
    const int sr  = r ^ (odd2k << 1) ^ (r >> 4);
    const int sc4 = (c >> 2) ^ ((r >> 2) & 3);
    return (sr << 4) + (sc4 << 2) + (c & 3);
#else
    return (r << 4) + c;
#endif
}
#else
#define G2_MLS938 0
#define G2_MLS946_SWIZZLE 0
#endif
// kra L16 paired native layout (Wn Wb Un Kn KgA Qn QgA AqkA): inside every 512-element group
// the two 256-element sub-blocks are interleaved per lane (o = 256s + 4l + e -> 8l + 4s + e),
// so a lane's fragments of sub-blocks 2j and 2j+1 are ONE aligned 16 B load (a dwordx2 costs
// ~16 issue cycles per CU, a dwordx4 ~18-23: measured, kra vmem_issue).  Bijective per 1 KB
// group; commutes with any 512-aligned base.  Values unchanged -> bit-identical.
__device__ __forceinline__ size_t nat16(size_t o) {
    return (o & ~(size_t)511) | (((o >> 2) & 63) << 3) | (((o >> 8) & 1) << 2) | (o & 3);
}
typedef short v8bh_l16 __attribute__((ext_vector_type(8)));
// store both halves of a pair at once (p = base(512-aligned) + 512*j + 8*lane)
__device__ __forceinline__ void st16x2(void* p, v4bh a, v4bh b) {
    *reinterpret_cast<v8bh_l16*>(p) = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}
#if G2_ARCH_938P
__device__ __forceinline__ void st16x2_nt(void* p, v4bh a, v4bh b) {
    __builtin_nontemporal_store(__builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7),
                                reinterpret_cast<v8bh_l16*>(p));
}
__device__ __forceinline__ void st8_nt(void* p, v4bh a) {
    __builtin_nontemporal_store(a, reinterpret_cast<v4bh*>(p));
}
#endif

// fragments of sub-blocks 2j, 2j+1: p = base(512-aligned) + 512*j + 8*lane
__device__ __forceinline__ void ld16x2(const bf16* p, v4bh& a, v4bh& b) {
    const v8bh_l16 x = *reinterpret_cast<const v8bh_l16*>(p);
    a = __builtin_shufflevector(x, x, 0, 1, 2, 3);
    b = __builtin_shufflevector(x, x, 4, 5, 6, 7);
}
// RNE bf16 conversion for finite inputs, identical to __float2bfloat16.
__device__ __forceinline__ short bf_rne(float x) {
#if G2_ARCH_938P && __has_builtin(__builtin_hcu_cvt_pk_bf16_f32)
    // gfx938's v_cvt_pk_bf16_f32 rounds to nearest even and equals the integer sequence below for
    // every non-NaN fp32 input (all 2^32 inputs checked on BW1102; NaNs come out quieted): one VALU
    // instead of three.
    return (short)(uint32_t)__builtin_hcu_cvt_pk_bf16_f32(0, x, 0, x, false);
#else
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short)(u >> 16);
#endif
}
// The integer RNE sequence on every arch.  Kept where gfx938's v_cvt_pk_bf16_f32 does not pay: the
// recurrence kernels (fwd_h / dhu: latency-chain bound, their schedule moved +-25% with it) and the
// l2norm backward in bwd_tail (the compiler contracts the surrounding fp differently).
__device__ __forceinline__ short bf_rne_int(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short)(u >> 16);
}
__device__ __forceinline__ v4bh g2_pack4_bf(float a, float b, float c, float d) {
#if G2_ARCH_946 && __has_builtin(__builtin_hcu_cvt_pk_bf16_f32)
    const uint32_t p0 = (uint32_t)__builtin_hcu_cvt_pk_bf16_f32(0, a, 0, b, false);
    const uint32_t p1 = (uint32_t)__builtin_hcu_cvt_pk_bf16_f32(0, c, 0, d, false);
    union { uint32_t u[2]; v4bh v; } x;
    x.u[0] = p0; x.u[1] = p1;
    return x.v;
#else
    return v4bh{bf_rne(a), bf_rne(b), bf_rne(c), bf_rne(d)};
#endif
}
__device__ __forceinline__ short bfr(float x) { return bf_rne(x); }
__device__ __forceinline__ float bf2f(short s) { return __uint_as_float(((uint32_t)(unsigned short)s) << 16); }
// P3's output-column permutation: lane index n reads source column 4*(n&3) + (n>>2).
__device__ __forceinline__ int pi16(int n) { return 4 * (n & 3) + (n >> 2); }
#if G2_ARCH_946
// gfx946 hardware LIT=1 output layouts (verified 256/256 bit-exact on live silicon, 0 cycle penalty):
//   mmac_row4 (LIT=1, LTS=0): lane (q4, m) holds row m, contiguous cols {4*q4 .. 4*q4+3}
//   mmac_col4 (LIT=1, LTS=1): lane (q4, m) holds col m, contiguous rows {4*q4 .. 4*q4+3}
__device__ __forceinline__ f4 mmac_row4(v4bh a, v4bh b, f4 c) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, false);
}
__device__ __forceinline__ f4 mmac_col4(v4bh a, v4bh b, f4 c) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, true);
}
// Transpose a 16x16 bf16 MMAC C-fragment (lane (q4,m) holds row m, cols {q4, q4+4, q4+8, q4+12})
// into contiguous row-major quads: lane (q4,m) holds row m, cols {4*g_col .. 4*g_col+3}
// where g_col = ((q4 & 1) << 1) | (q4 >> 1) (q4=0->0, 1->2, 2->1, 3->3).
__device__ __forceinline__ v4bh g2_cfrag_to_row4_946(v4bh x) {
    typedef uint32_t v2u_946 __attribute__((ext_vector_type(2)));
    union { v4bh v; uint32_t u[2]; } in_, out_;
    in_.v = x;
    const v2u_946 s = __builtin_hcu_permlane16_swap_b32(in_.u[0], in_.u[1], true, true);
    const uint32_t lo = __builtin_amdgcn_perm(s[1], s[0], 0x05040100u);
    const uint32_t hi = __builtin_amdgcn_perm(s[1], s[0], 0x07060302u);
    const v2u_946 t = __builtin_hcu_permlane32_swap_b32(lo, hi, true, true);
    out_.u[0] = t[0];
    out_.u[1] = t[1];
    return out_.v;
}
__device__ __forceinline__ int g2_cfrag_gcol_946(int q4) {
    return ((q4 & 1) << 1) | (q4 >> 1);
}
// Exact 4-inst inverse of g2_cfrag_to_row4_946: lane (q4, m) holding row m cols {4*gcol..4*gcol+3}
// -> C-fragment layout holding row m cols {q4, q4+4, q4+8, q4+12}.
__device__ __forceinline__ v4bh g2_row4_to_cfrag_946(v4bh x) {
    typedef uint32_t v2u_946 __attribute__((ext_vector_type(2)));
    union { v4bh v; uint32_t u[2]; } in_, out_;
    in_.v = x;
    const v2u_946 s = __builtin_hcu_permlane32_swap_b32(in_.u[0], in_.u[1], true, true);
    const uint32_t lo = __builtin_amdgcn_perm(s[1], s[0], 0x05040100u);
    const uint32_t hi = __builtin_amdgcn_perm(s[1], s[0], 0x07060302u);
    const v2u_946 t = __builtin_hcu_permlane16_swap_b32(lo, hi, true, true);
    out_.u[0] = t[0];
    out_.u[1] = t[1];
    return out_.v;
}
// Source row index for __builtin_hcu_ds_read_m32x16_bf16 (tile pair jp = 0 -> rows 0..31, jp = 1 -> rows 32..63).
__device__ __forceinline__ int g2_mls_row946(int l, int jp) {
    const int o = l & 14, g = l >> 4;
    const int ie = (o & 2) ? 4 + (o >> 2) : (o >> 2);
    return 16 * (2 * jp + (ie >> 2)) + 4 * g + (ie & 3);
}
// 64-bank conflict-free 16B-granule XOR swizzle for [BV][128] bf16 (hB / dhB):
// 0.00% conflict on GEMM1 ds_read_b64 AND on bN_emit ds_read_m32x16_bf16.
__device__ __forceinline__ int g2_hb_idx946(int r, int c) {
    const int rot = ((r & 7) << 1) | ((r >> 3) & 1);
    return (r << 7) | ((((c >> 3) ^ rot) & 15) << 3) | (c & 7);
}
// 64-bank conflict-free row-major [64][BV] bf16 (vB) layouts for ds_write_b64 + ds_read_m32x16_bf16:
__device__ __forceinline__ int g2_vb16_idx946(int t, int v) {
    return (t << 4) | v;
}
__device__ __forceinline__ int g2_vb32_idx946(int t, int v) {
    const int x = ((((t >> 1) ^ (t >> 2)) & 1) << 1) | ((t >> 3) & 1);
    return (t << 5) | ((((v >> 3) ^ x) & 3) << 3) | (v & 7);
}
__device__ __forceinline__ int g2_vb64_idx946(int t, int v) {
    const int x = (((t >> 1) & 3) << 1) | ((t >> 3) & 1);
    return (t << 6) | ((((v >> 3) ^ x) & 7) << 3) | (v & 7);
}
template <int BV>
__device__ __forceinline__ int g2_vb_idx946(int t, int v) {
    if constexpr (BV == 16) return g2_vb16_idx946(t, v);
    else if constexpr (BV == 32) return g2_vb32_idx946(t, v);
    else return g2_vb64_idx946(t, v);
}
#endif
// kra P-52: opaque register copy (ends the source's live range at this point; value unchanged)
__device__ __forceinline__ float g2_vcopy(float x) {
    float y;
    asm volatile("v_mov_b32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}
__device__ __forceinline__ float xsum16(float x) {     // sum over the 4 lanes sharing (l&15)
#if G2_ARCH_946
    #pragma clang fp contract(off)
    x += __uint_as_float((uint32_t)__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    {
        typedef uint32_t v2u_946 __attribute__((ext_vector_type(2)));
        const uint32_t u = __float_as_uint(x);
        const v2u_946 t = __builtin_hcu_permlane32_swap_b32(u, u, false, false);
        return __uint_as_float(t[0]) + __uint_as_float(t[1]);
    }
#else
    x += __shfl_xor(x, 16, 64); x += __shfl_xor(x, 32, 64); return x;
#endif
}
#if G2_ARCH_946
template <int C>
__device__ __forceinline__ float g2_dpp_f32(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), C, 0xf, 0xf, true));
}
#endif
__device__ __forceinline__ float msum(float x) {        // sum over the 16 lanes sharing (l>>4)
#if G2_ARCH_946
    #pragma clang fp contract(off)
    x += g2_dpp_f32<0xB1>(x);   // quad_perm:[1,0,3,2] == xor 1
    x += g2_dpp_f32<0x4E>(x);   // quad_perm:[2,3,0,1] == xor 2
    x += g2_dpp_f32<0x141>(x);  // row_half_mirror     == xor 4
    x += g2_dpp_f32<0x140>(x);  // row_mirror          == xor 8
    return x;
#else
    x += __shfl_xor(x, 1, 64); x += __shfl_xor(x, 2, 64); x += __shfl_xor(x, 4, 64); x += __shfl_xor(x, 8, 64);
    return x;
#endif
}

// ---------------------------------------------------------------------------
// The ONE native-layout addressing authority (REVIEW_S3-12 §1).  Three rounds
// produced the same bug class -- chunk base double-added (wu, dAv) and the
// row stride missing its H factor (layout2) -- all invisible at single-chunk,
// H=1 debug shapes.  Every new kernel addresses global memory through these;
// hand-written base arithmetic is banned in review.
//   rm_tok:   [B,T,H,D] element offset for token `tok` (global, NOT chunk-local)
//   nat_blk:  native-tensor block base; p3=false -> (hh*NT + i), p3=true ->
//             (i*H + hh); nslot = elements per (chunk, head) block.
__device__ __forceinline__ size_t g2_rm_tok(long tok, int hh, int H, int D) {
    return ((size_t)tok * H + hh) * D;
}
// kra P-24: L2-aware concurrency cap.  Returns the dynamic-LDS bytes that lift a kernel's static
// LDS to `target_total` per CTA (so that floor(64 KB / target_total) CTAs fit per CU); 0 if the
// kernel is already larger.  The static size comes from the code object (cached per kernel).
template <typename K>
inline size_t g2_lds_topup(K kernel, size_t target_total) {
    hipFuncAttributes a{};
    if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel)) != hipSuccess) return 0;
    return a.sharedSizeBytes < target_total ? target_total - a.sharedSizeBytes : 0;
}
// flash-train: the G2 tuning knobs (KDA_G2_*, G2_*_STOP) are hip_kda research switches; they are
// read only under FTRAIN_KDA_DEV (flash_train/env.h), otherwise every knob takes its default, so a
// training environment set up for hip_kda cannot steer flash-train's kernels.
inline bool g2_dev() {
    static const bool on = [] {
        const char* e = getenv(FTRAIN_KDA_DEV);
        return e != nullptr && *e != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}
inline const char* g2_getenv(const char* name) { return g2_dev() ? getenv(name) : nullptr; }
inline long g2_env_long(const char* name, long dflt) {
    const char* e = g2_getenv(name);
    return e ? atol(e) : dflt;
}
// kra P-938z: is the current device a gfx938 (BW1102)?  Cached per device (host side, launch decisions only).
inline bool g2_cur_gfx938() {
    static int known[64] = {};   // 0 unknown, 1 gfx938 (or gfx946 unless conservative), 2 other
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return false;
    if (known[d] == 0) {
        hipDeviceProp_t prop;
        bool is938p = false;
        if (hipGetDeviceProperties(&prop, d) == hipSuccess) {
            is938p = strncmp(prop.gcnArchName, "gfx938", 6) == 0;
#if !defined(G2_946_CONSERVATIVE)
            is938p = is938p || strncmp(prop.gcnArchName, "gfx946", 6) == 0;
#endif
        }
        known[d] = is938p ? 1 : 2;
    }
    return known[d] == 1;
}
inline bool g2_cur_gfx946() {
    static int known[64] = {};   // 0 unknown, 1 gfx946 (unless conservative), 2 other
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return false;
    if (known[d] == 0) {
        hipDeviceProp_t prop;
        bool is946 = false;
#if !defined(G2_946_CONSERVATIVE)
        if (hipGetDeviceProperties(&prop, d) == hipSuccess)
            is946 = strncmp(prop.gcnArchName, "gfx946", 6) == 0;
#endif
        known[d] = is946 ? 1 : 2;
    }
    return known[d] == 1;
}
inline long g2_narrow_max_h() {
    return g2_env_long("KDA_G2_NARROW_MAX_H", g2_cur_gfx946() ? 12 : 8);
}
// kra P-61e / P-938z: the lane-permuted Kn / natural-k Gn layout (kp) for H <= 20; on gfx938 not at H <= 8,
// and on 96-CU gfx946 not at H <= 12, where the 16-column fwd_h slabs (8 CTAs per head) need the plain layout.
inline bool g2_kp_layout(long H) {
    if (const char* e = g2_getenv("KDA_G2_KPERM_MAX_H")) return H <= atol(e);
    if (H <= g2_narrow_max_h() && g2_cur_gfx938()) return false;
    return H <= (g2_cur_gfx946() ? 24 : 20);
}


// kra P-35: stamp a pointer global (generic -> addrspace(1) -> generic); InferAddressSpaces then
// emits global_* for every access through it, even after the value went through memory (lambdas).
template <typename T>
__device__ __forceinline__ T* g2_glb(T* x) {
    return (T*)(__attribute__((address_space(1))) T*)x;
}

// kra P-938o2: CTA visiting order on a (NT, H) grid (wu's P-95 orders, shared).  Bitwise-neutral: every CTA is
// independent.  0 = chunk-fastest (blockIdx.x = chunk); 1 = head-fastest; 2 = diagonal (i = (L/H + hh) % NT);
// 3 = M adjacent heads per chunk (M | H).
// gfx946 (2 XCDs, 48 CUs/XCD): hardware SPI maps workgroup (bx, by) to XCD = (bx ^ by) & 1.
// For kernels whose gridDim.x is even (2, 4, 8 V-slabs sharing per-head K-side operands),
// remap adjacent row pairs (2p, 2p+1) so ALL V-slabs of row 2p land on XCD 0 and ALL V-slabs
// of row 2p+1 land on XCD 1, dispatched consecutively in lockstep on the same XCD L2.
__device__ __forceinline__ void g2_xcd_coloc(int& bx, int& by) {
#if G2_ARCH_946
    const int nh = (int)gridDim.y;
    if (((int)gridDim.x & 1) == 0 && by < (nh & ~1)) {
        const int xcd = (bx ^ by) & 1;
        const int new_by = (by & ~1) | xcd;
        const int new_bx = (bx & ~1) | (by & 1);
        bx = new_bx;
        by = new_by;
    }
#endif
}

__device__ __forceinline__ void g2_cta_order(int order, int m, int H, int NT, int& i, int& hh) {
    const int L = blockIdx.y * gridDim.x + blockIdx.x;
    if (order == 0) { i = blockIdx.x; hh = blockIdx.y; }
#if G2_ARCH_946
    else if (order == 3) {
        const int r = (m == 4) ? (L >> 2) : (L / m);
        const int lm = (m == 4) ? (L & 3) : (L % m);
        if ((NT & (NT - 1)) == 0) {
            const int sh = __ffs(NT) - 1;
            hh = (r >> sh) * m + lm;
            i = r & (NT - 1);
        } else {
            const int q = r / NT;
            hh = q * m + lm;
            i = r - q * NT;
        }
    } else {
        int q;
        if ((H & (H - 1)) == 0) {
            const int sh = __ffs(H) - 1;
            hh = L & (H - 1);
            q = L >> sh;
        } else {
            q = L / H;
            hh = L - q * H;
        }
        if (order == 1) { i = q; }
        else if ((NT & (NT - 1)) == 0) { i = (q + hh) & (NT - 1); }
        else { i = (q + hh) % NT; }
    }
#else
    else if (order == 3) { const int r = L / m; hh = (r / NT) * m + L % m; i = r % NT; }
    else { hh = L % H; i = order == 1 ? L / H : (L / H + hh) % NT; }
#endif
}

__device__ __forceinline__ size_t g2_nat_blk(int i, int hh, int H, int NT,
                                             bool p3, int nslot) {
    return (size_t)(p3 ? (size_t)i * H + hh : (size_t)hh * NT + i) * nslot;
}

// Varlen phase 2 (DESIGN_VARLEN_PHASE2.md): row-major [T,H,D] tensors are PACKED (real
// tokens only); native tensors stay chunk-padded (NT chunks, every sequence starts on a
// chunk).  Chunk i covers tokens ctok[i] .. ctok[i] + clen[i] - 1 (1 <= clen <= 64).
// Kernels are templated on VL (0 = dense: identity map, the original code; 1 = varlen) and
// a VL kernel branches ONCE per CTA (uniform) into a body of mode M:
//   M = 0  dense                 (VL = 0)
//   M = 1  mapped, FULL chunk     base = ctok[i], no masks -> the dense instruction stream
//   M = 2  mapped, PARTIAL chunk  rows r >= clen read as 0 (as the zero padding would) and
//          are never written; g rows are CLAMPED to row clen-1 (the padding decays by 0:
//          the chunk-local cumsum is flat there, the safe-gate references stay in range
//          and the chunk-end decay is the true last token's).
// Bodies are generic lambdas over g2_mode<M> so __shared__ storage is declared once.
template <int M> using g2_mode = std::integral_constant<int, M>;
template <int VL>
__device__ __forceinline__ long g2_row_tok(const int* ctok, int i) {
    return VL ? (long)__builtin_amdgcn_readfirstlane(ctok[i]) : (long)i * 64;
}
template <int VL>
__device__ __forceinline__ int g2_row_len(const int* clen, int i) {
    return VL ? __builtin_amdgcn_readfirstlane(clen[i]) : 64;
}
template <int M>
__device__ __forceinline__ bool g2_row_ok(int r, int len) {
    return M != 2 || r < len;
}
template <int M>
__device__ __forceinline__ int g2_row_g(int r, int len) {      // clamped row for g loads
    return (M != 2 || r < len) ? r : len - 1;
}
// Run body(g2_mode<M>{}) with M = 0 (dense), else 1 / 2 by the chunk's fill (CTA-uniform).
template <int VL, typename F>
__device__ __forceinline__ void g2_vl_dispatch(int len, F&& body) {
    if constexpr (VL == 0) {
        body(g2_mode<0>{});
    } else {
        if (len == 64) body(g2_mode<1>{});
        else body(g2_mode<2>{});
    }
}

// Wave-level LDS ordering (REVIEW_S3-15 rule 2).  Plain __syncwarp() carries NO
// LDS ordering -- the compiler hoisted LDS reads across it and the S3-14 merge
// raced.  LDS ops of one wave execute in order, so wave scope only needs the
// compiler fence + lgkmcnt drain.  NO s_barrier here (S3-16 fix): s_barrier is a
// CTA-wide rendezvous and deadlocks/mismatches when called from wave-divergent
// code.  Use lds_barrier() for CTA scope.
__device__ __forceinline__ void wave_lds_sync() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

constexpr int kK = 128, kV = 128, kBT = 64, kBV = 32, kPadK = kK + 4, kPadT = kBT + 4;
// P3 spells the same two axes differently (kD/kPT) in its source; both spellings are kept
// so the extracted kernel bodies stay byte-identical to p3_wy.hip.
constexpr int kD = 128, kPT = kBT + 4;

}  // namespace g2

#endif  // G2_COMMON_H
