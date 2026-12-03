// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Three-kernel chunked forward for GDN-2 (per-channel decay).  chunk = 64.
// Status codes follow FlashTrainGDN2Status: 0 ok, 1 null pointer, 2 unsupported
// shape, 4 insufficient workspace, 5 HIP error.  See flash_train_gdn2_chunk.hip.

typedef struct FlashTrainGDN2IntraArgs {
    const uint16_t* q;  // [B,S,H,K]  bf16
    const uint16_t* k;  // [B,S,H,K]  bf16
    const uint16_t* v;  // [B,S,HV,V] bf16
    const float* g;     // [B,S,HV,K] fp32, natural-log decay
    const float* b;     // [B,S,HV,K] fp32, erase gate
    const float* wg;    // [B,S,HV,V] fp32, write gate
    uint16_t* w;        // [B,S,HV,K] bf16  A_inv (k*b*2^gc)
    uint16_t* u;        // [B,S,HV,V] bf16  A_inv (v*wg)
    uint16_t* kg;       // [B,S,HV,K] bf16  k * 2^(gc_last-gc)
    uint16_t* qg;       // [B,S,HV,K] bf16  q * 2^gc
    uint16_t* aqk;      // [B,S,HV,64] bf16 scale * tril(Aqk), j<=i
    float* gclast;      // [B,S/64,HV,K] fp32  chunk-end gc (log2 units)
    float* gc;          // [B,S,HV,K] fp32  optional debug export of gc, may be null
    int B, S, H, HV, K, V;
    float scale;
    // Optional (null = not written, forward unchanged).  Appended at the END of the struct: ctypes callers
    // built against the older layout must add this field.
    uint16_t* akk_inv;  // [B,S,HV,64] bf16  (I+M)^-1 as FLA's Akk: row t, col s<=t, upper triangle 0
    int gbw_bf16;       // 0: g,b,wg are fp32 (legacy); 1: g,b,wg are bf16 (native, avoids cast + halves traffic)
    const float* q_rstd;  // optional [B,S,H] fp32 rsqrt(||q||^2 + 1e-6) when use_qk_l2norm_in_kernel=true
    const float* k_rstd;  // optional [B,S,H] fp32 rsqrt(||k||^2 + 1e-6)
} FlashTrainGDN2IntraArgs;

typedef struct FlashTrainGDN2StateHArgs {
    const uint16_t* kg;   // [B,S,HV,K] bf16
    const uint16_t* w;    // [B,S,HV,K] bf16
    const uint16_t* u;    // [B,S,HV,V] bf16
    const float* gclast;  // [B,S/64,HV,K] fp32
    uint16_t* h;          // [B,S/64,HV,V,K] bf16  state at chunk start (V-first)
    uint16_t* v_new;      // [B,S,HV,V] bf16
    int B, S, H, HV, K, V;
} FlashTrainGDN2StateHArgs;

typedef struct FlashTrainGDN2ChunkOArgs {
    const uint16_t* qg;     // [B,S,HV,K] bf16
    const uint16_t* aqk;    // [B,S,HV,64] bf16 (scale already applied)
    const uint16_t* v_new;  // [B,S,HV,V] bf16
    const uint16_t* h;      // [B,S/64,HV,V,K] bf16
    uint16_t* o;            // [B,S,HV,V] bf16
    int B, S, H, HV, K, V;
    float scale;
} FlashTrainGDN2ChunkOArgs;

int flash_train_gdn2_intra_bf16(const FlashTrainGDN2IntraArgs* args, void* stream);
int flash_train_gdn2_state_h_bf16(const FlashTrainGDN2StateHArgs* args, void* stream);
int flash_train_gdn2_chunk_o_bf16(const FlashTrainGDN2ChunkOArgs* args, void* stream);

// Shape gate of the route: S >= min_s, S % 64 == 0, K,V in {64,128}.
int flash_train_gdn2_chunk_shape_supported(int S, int H, int HV, int K, int V);
// Bytes of workspace the full route needs (0 if the shape is unsupported).
size_t flash_train_gdn2_chunk_workspace_bytes(int B, int S, int HV, int K, int V);

// Whole route.  q,k,v bf16; g,b,wg fp32.
int flash_train_gdn2_chunk_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* g,
                                        const float* b, const float* wg, uint16_t* out, int B, int S, int H, int HV,
                                        int K, int V, float scale, void* workspace, size_t workspace_bytes,
                                        void* stream);

// Forward route with optional caller-owned saved tensors for backward (null = temporary workspace).
// Typical FLA-equivalent memory budget: provide h_out, aqk_out, akk_inv_out (201 MB @ 8k/TP1).
// Full no-recompute mode: additionally provide vn_out, w_out, kg_out, qg_out, gclast_out.
size_t flash_train_gdn2_chunk_forward_save_workspace_bytes(int B, int S, int H, int HV, int K, int V, int save_h,
                                                           int save_aqk, int save_full, int alloc_rstd);
int flash_train_gdn2_chunk_forward_save_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const void* g,
                                             const void* b, const void* wg, uint16_t* out, uint16_t* h_out,
                                             uint16_t* aqk_out, uint16_t* akk_inv_out, uint16_t* vn_out,
                                             uint16_t* w_out, uint16_t* kg_out, uint16_t* qg_out, float* gclast_out,
                                             float* q_rstd_out, float* k_rstd_out, int B, int S, int H, int HV, int K,
                                             int V, float scale, int gbw_bf16, int l2norm_qk, void* workspace,
                                             size_t workspace_bytes, void* stream);

#ifdef __cplusplus
}
#endif
