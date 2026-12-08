// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Chunk-parallel stages of the large-shape forward route (chunk = 64, layouts as
// FLA).  See flash_train_gdn_chunk_parallel.hip.  Return: 0 ok, 1 null pointer,
// 2 unsupported shape, 5 HIP error.

typedef struct FlashTrainGDNIntraArgs {
    const uint16_t* k;  // [B,S,H,K]  bf16
    const uint16_t* v;  // [B,S,HV,V] bf16
    const float* g;     // [B,S,HV]   fp32, raw log gate (natural log)
    const float* beta;  // [B,S,HV]   fp32
    uint16_t* w;        // [B,S,HV,K] bf16
    uint16_t* u;        // [B,S,HV,V] bf16
    float* gc;          // [B,S,HV]   fp32, chunk-local cumsum in log2 units
    int B, S, H, HV, K, V;
    uint16_t* A;  // optional: [B,S,HV,64] bf16, FLA layout, full (I+M)^-1 lower triangle
                  // incl. diagonal, zeros above; written only when non-null (backward
                  // recompute).  Appended last so zero-initialised callers get nullptr.
    const uint16_t* beta_bf16;  // optional: [B,S,HV] bf16 beta (overrides fp32 beta when non-null)
    const float* k_rstd;        // optional: [B,S,H] fp32 1/sqrt(||k||^2 + 1e-6) (precomputed input)
    float* k_rstd_out;          // optional: [B,S,H] fp32 output; when non-null, computed from M=kk^T diagonal!
} FlashTrainGDNIntraArgs;

typedef struct FlashTrainGDNChunkOArgs {
    const uint16_t* q;      // [B,S,H,K]  bf16
    const uint16_t* k;      // [B,S,H,K]  bf16
    const uint16_t* v_new;  // [B,S,HV,V] bf16
    const uint16_t* h;      // [B,S/64,HV,V,K] bf16 (V-first, state_h h_vk=1)
    const float* gc;        // [B,S,HV]   fp32, log2 units
    uint16_t* o;            // [B,S,HV,V] bf16
    int B, S, H, HV, K, V;
    float scale;
    const float* q_rstd;    // optional: [B,S,H] fp32 (precomputed input)
    const float* k_rstd;    // optional: [B,S,H] fp32
    float* q_rstd_out;      // optional: [B,S,H] fp32 output (written when compute_q_rstd != 0)
    int compute_q_rstd;     // when != 0, compute q_rstd in registers from loaded q (fuses qk_l2norm!)
} FlashTrainGDNChunkOArgs;

int flash_train_gdn_qk_l2norm_rstd_bf16(const uint16_t* q, const uint16_t* k, float* q_rstd, float* k_rstd,
                                        int B, int S, int H, int K, void* stream);
int flash_train_gdn_intra_bf16(const FlashTrainGDNIntraArgs* args, void* stream);
int flash_train_gdn_chunk_o_bf16(const FlashTrainGDNChunkOArgs* args, void* stream);

#ifdef __cplusplus
}
#endif
