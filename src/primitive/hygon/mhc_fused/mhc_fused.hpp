// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "flash_train/common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Query eligibility & temporary workspace bytes for zero-sync fused mHC
// pre-sublayer forward (proj_rms_compute_h + sinkhorn + h_aggregate).
// mode: 0 = auto (fused fast path), 1 = force staged fallback.
FTRAIN_API int ftrainMhcPreFwdEligible(int64_t M, int64_t n, int64_t C, int num_iterations,
                                       const void* x, const void* agg, int mode);

FTRAIN_API uint64_t ftrainMhcPreFwdWorkspaceBytes(int64_t M, int64_t n, int64_t C, int mode);

// Zero-sync fused mHC pre-sublayer forward (BF16 X, FP32 W -> BF16 agg + FP32 states).
FTRAIN_API FTrainStatus ftrainMhcPreFwd(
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
    FTrainStream stream);

// Query eligibility & workspace bytes for zero-sync Split-Packed fused mHC
// pre-sublayer backward + optional in-place dx accumulation
// (h_aggregate_bwd + sinkhorn_bwd + proj_rms_compute_h_bwd + dx_accum).
// mode: 0 = auto (fused fast path), 1 = force staged fallback.
FTRAIN_API int ftrainMhcPreBwdEligible(int64_t M, int64_t n, int64_t C, int num_iterations,
                                       const void* x, const void* grad_agg, const void* dx_out,
                                       int mode);

FTRAIN_API uint64_t ftrainMhcPreBwdWorkspaceBytes(int64_t M, int64_t n, int64_t C, int mode);

FTRAIN_API FTrainStatus ftrainMhcPreBwdAccum(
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
    const void* dx_accum_in,  // optional; may alias dx_out for in-place accumulation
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
    FTrainStream stream);

#ifdef __cplusplus
}
#endif
