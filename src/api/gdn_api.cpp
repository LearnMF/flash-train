// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>

#include "flash_train/flash_train.h"

#include "flash_train/operation/gdn.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/api.hpp"
#include "flash_train/constraints.hpp"
#ifdef FTRAIN_HAS_GFX936
#include "../primitive/hygon/gdn2/gfx936/common/flash_train_gdn2_bwd.h"
#include "../primitive/hygon/gdn2/gfx936/common/flash_train_gdn2_chunk.h"
#endif

namespace ftrain {
namespace {

template<OperationKind Kind>
struct GdnEntry {
    static constexpr std::size_t kPorts = Kind == OperationKind::kGdnForward ? 8
                                          : Kind == OperationKind::kGdnBackward ? 14
                                          : Kind == OperationKind::kGdn2Forward ? 7 : 13;
    FTrainOps ops{nullptr};
    std::array<FTrainTensorId, kPorts> ports{};
    typename OperationTraits<Kind>::Id op{};
    FTrainStatus status{FTRAIN_STATUS_SUCCESS};
};

template<OperationKind Kind>
const GdnEntry<Kind>& entry() {
    static const GdnEntry<Kind> value = [] {
        GdnEntry<Kind> result;
        FTrainPattern pattern = nullptr;
        FTrainStatus status = ftrainPatternCreate(&pattern);
        for (auto& port : result.ports) {
            if (status == FTRAIN_STATUS_SUCCESS) status = ftrainPatternAddTensor(pattern, &port);
        }
        if (status == FTRAIN_STATUS_SUCCESS) {
            const auto& p = result.ports;
            if constexpr (Kind == OperationKind::kGdnForward) {
                status = ftrainPatternAddGdnForward(pattern, &result.op, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                                                   p[7]);
            } else if constexpr (Kind == OperationKind::kGdnBackward) {
                status = ftrainPatternAddGdnBackward(pattern, &result.op, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                                                    p[7], p[8], p[9], p[10], p[11], p[12], p[13]);
            } else if constexpr (Kind == OperationKind::kGdn2Forward) {
                status = ftrainPatternAddGdn2Forward(pattern, &result.op, p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
            } else {
                status = ftrainPatternAddGdn2Backward(pattern, &result.op, p[0], p[1], p[2], p[3], p[4], p[5],
                                                     p[6], p[7], p[8], p[9], p[10], p[11], p[12]);
            }
        }
        if (status == FTRAIN_STATUS_SUCCESS) status = ftrainOpsCreate(&result.ops, pattern);
        if (pattern != nullptr) ftrainPatternDestroy(pattern);
        result.status = status;
        return result;
    }();
    return value;
}

template<OperationKind Kind>
FTrainStatus run(const std::array<FTrainStorageView, GdnEntry<Kind>::kPorts>& views, float scale,
                 void* workspace, std::uint64_t workspace_bytes, FTrainStream stream) {
    const auto& role = entry<Kind>();
    if (role.status != FTRAIN_STATUS_SUCCESS) return role.status;

    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    FTrainStatus status = ftrainArgsCreate(&args, role.ops);
    for (std::size_t i = 0; i < role.kPorts && status == FTRAIN_STATUS_SUCCESS; ++i) {
        status = ftrainArgsSetTensor(args, role.ports[i], views[i]);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        if constexpr (Kind == OperationKind::kGdnForward) status = ftrainArgsSetGdnForward(args, role.op, scale);
        else if constexpr (Kind == OperationKind::kGdnBackward) status = ftrainArgsSetGdnBackward(args, role.op, scale);
        else if constexpr (Kind == OperationKind::kGdn2Forward) status = ftrainArgsSetGdn2Forward(args, role.op, scale);
        else status = ftrainArgsSetGdn2Backward(args, role.op, scale);
    }
    if (status == FTRAIN_STATUS_SUCCESS) status = ftrainPlanCreate(&plan, args);
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainPlanExecutePrimitive(plan, 0, workspace, workspace_bytes, stream);
    }

    const Result failure = status != FTRAIN_STATUS_SUCCESS ? getLastResult() : Result{};
    if (plan != nullptr) ftrainPlanDestroy(plan);
    if (args != nullptr) ftrainArgsDestroy(args);
    if (status != FTRAIN_STATUS_SUCCESS) setLastResult(failure.getStatus(), failure.getMessage());
    return status;
}

}  // namespace
}  // namespace ftrain

extern "C" FTrainStatus ftrainGdnForward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                        FTrainStorageView g, FTrainStorageView beta, FTrainStorageView h0,
                                        FTrainStorageView out, FTrainStorageView ht, float scale, void* workspace,
                                        uint64_t workspace_bytes, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainGdnForward"};
    return ftrain::run<ftrain::OperationKind::kGdnForward>({q, k, v, g, beta, h0, out, ht}, scale, workspace,
                                                          workspace_bytes, stream);
}

extern "C" FTrainStatus ftrainGdnBackward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                         FTrainStorageView g, FTrainStorageView beta, FTrainStorageView do_,
                                         FTrainStorageView h0, FTrainStorageView dht, FTrainStorageView dq,
                                         FTrainStorageView dk, FTrainStorageView dv, FTrainStorageView dg,
                                         FTrainStorageView dbeta, FTrainStorageView dh0, float scale, void* workspace,
                                         uint64_t workspace_bytes, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainGdnBackward"};
    return ftrain::run<ftrain::OperationKind::kGdnBackward>(
        {q, k, v, g, beta, do_, h0, dht, dq, dk, dv, dg, dbeta, dh0}, scale, workspace, workspace_bytes, stream);
}

extern "C" FTrainStatus ftrainGdn2Forward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                         FTrainStorageView g, FTrainStorageView b, FTrainStorageView w,
                                         FTrainStorageView out, float scale, void* workspace,
                                         uint64_t workspace_bytes, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainGdn2Forward"};
    return ftrain::run<ftrain::OperationKind::kGdn2Forward>({q, k, v, g, b, w, out}, scale, workspace,
                                                           workspace_bytes, stream);
}

extern "C" FTrainStatus ftrainGdn2Backward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                          FTrainStorageView g, FTrainStorageView b, FTrainStorageView w,
                                          FTrainStorageView do_, FTrainStorageView dq, FTrainStorageView dk,
                                          FTrainStorageView dv, FTrainStorageView dg, FTrainStorageView db,
                                          FTrainStorageView dw, float scale, void* workspace,
                                          uint64_t workspace_bytes, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainGdn2Backward"};
    return ftrain::run<ftrain::OperationKind::kGdn2Backward>(
        {q, k, v, g, b, w, do_, dq, dk, dv, dg, db, dw}, scale, workspace, workspace_bytes, stream);
}

#ifdef FTRAIN_HAS_GFX936
namespace {
FTrainStatus mapGdn2Rc(int rc, const char* what) {
    if (rc == 0) return FTRAIN_STATUS_SUCCESS;
    if (rc == 1 || rc == 4) {
        ftrain::setLastResult(FTRAIN_STATUS_INVALID_ARGUMENT, what);
        return FTRAIN_STATUS_INVALID_ARGUMENT;
    }
    if (rc == 2) {
        ftrain::setLastResult(FTRAIN_STATUS_UNSUPPORTED, what);
        return FTRAIN_STATUS_UNSUPPORTED;
    }
    ftrain::setLastResult(FTRAIN_STATUS_INTERNAL_ERROR, what);
    return FTRAIN_STATUS_INTERNAL_ERROR;
}
}  // namespace
#endif

extern "C" FTrainStatus ftrainGdn2ForwardSavedWorkspaceBytes(const FTrainGdn2SavedForwardArgs* args,
                                                             uint64_t* workspace_bytes) {
    if (!args || !workspace_bytes) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const int save_full  = (args->vn_out && args->w_out && args->kg_out && args->qg_out && args->gclast_out) ? 1 : 0;
    const int alloc_rstd = (args->l2norm_qk && !(args->q_rstd_out && args->k_rstd_out)) ? 1 : 0;
    const size_t bytes   = flash_train_gdn2_chunk_forward_save_workspace_bytes(
        args->B, args->S, args->H, args->HV, args->K, args->V, args->h_out != nullptr ? 1 : 0,
        args->aqk_out != nullptr ? 1 : 0, save_full, alloc_rstd);
    if (bytes == 0) return mapGdn2Rc(2, "GDN2 forward saved shape unsupported");
    *workspace_bytes = static_cast<uint64_t>(bytes);
    return FTRAIN_STATUS_SUCCESS;
#else
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdn2ForwardSaved(const FTrainGdn2SavedForwardArgs* args, void* workspace,
                                               uint64_t workspace_bytes, FTrainStream stream) {
    if (!args) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const int rc = flash_train_gdn2_chunk_forward_save_bf16(
        static_cast<const uint16_t*>(args->q), static_cast<const uint16_t*>(args->k),
        static_cast<const uint16_t*>(args->v), args->g, args->b, args->wg, static_cast<uint16_t*>(args->out),
        static_cast<uint16_t*>(args->h_out), static_cast<uint16_t*>(args->aqk_out),
        static_cast<uint16_t*>(args->akk_inv_out), static_cast<uint16_t*>(args->vn_out),
        static_cast<uint16_t*>(args->w_out), static_cast<uint16_t*>(args->kg_out),
        static_cast<uint16_t*>(args->qg_out), static_cast<float*>(args->gclast_out),
        static_cast<float*>(args->q_rstd_out), static_cast<float*>(args->k_rstd_out), args->B, args->S, args->H,
        args->HV, args->K, args->V, args->scale, args->gbw_bf16, args->l2norm_qk, workspace,
        static_cast<size_t>(workspace_bytes), stream);
    return mapGdn2Rc(rc, "GDN2 forward saved failed");
#else
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdn2BackwardSavedWorkspaceBytes(const FTrainGdn2SavedBackwardArgs* args,
                                                              uint64_t* workspace_bytes) {
    if (!args || !workspace_bytes) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const int full_saved = (args->vn_in && args->w_in && args->kg_in && args->qg_in && args->gl_in) ? 1 : 0;
    const size_t bytes   = flash_train_gdn2_chunk_backward_saved_workspace_bytes(
        args->B, args->S, args->H, args->HV, args->K, args->V, full_saved, args->gbw_bf16, args->dg_bf16);
    if (bytes == 0) return mapGdn2Rc(2, "GDN2 backward saved shape unsupported");
    *workspace_bytes = static_cast<uint64_t>(bytes);
    return FTRAIN_STATUS_SUCCESS;
#else
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdn2BackwardSaved(const FTrainGdn2SavedBackwardArgs* args, void* workspace,
                                                uint64_t workspace_bytes, FTrainStream stream) {
    if (!args) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const int rc = flash_train_gdn2_chunk_backward_saved_bf16(
        static_cast<const uint16_t*>(args->q), static_cast<const uint16_t*>(args->k),
        static_cast<const uint16_t*>(args->v), args->g, args->b, args->wg, static_cast<const uint16_t*>(args->do_),
        static_cast<const float*>(args->dht), static_cast<const uint16_t*>(args->h_in),
        static_cast<const uint16_t*>(args->aqk_in), static_cast<const uint16_t*>(args->akk_inv_in),
        static_cast<const uint16_t*>(args->vn_in), static_cast<const uint16_t*>(args->w_in),
        static_cast<const uint16_t*>(args->kg_in), static_cast<const uint16_t*>(args->qg_in),
        static_cast<const float*>(args->gl_in), static_cast<const float*>(args->q_rstd_in),
        static_cast<const float*>(args->k_rstd_in), static_cast<uint16_t*>(args->dq), static_cast<uint16_t*>(args->dk),
        static_cast<uint16_t*>(args->dv), args->dg, static_cast<uint16_t*>(args->db),
        static_cast<uint16_t*>(args->dw), static_cast<float*>(args->dh0), args->B, args->S, args->H, args->HV, args->K,
        args->V, args->scale, args->gbw_bf16, args->dg_bf16, workspace, static_cast<size_t>(workspace_bytes), stream);
    return mapGdn2Rc(rc, "GDN2 backward saved failed");
#else
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}
