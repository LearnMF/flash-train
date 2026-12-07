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
#include "../primitive/hygon/gdn/gfx936/common/flash_train_gdn_bwd_entry.h"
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
FTrainStatus mapGdnSavedRc(int rc, const char* what) {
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

FlashTrainGDNSavedForwardArgs toGdnSavedFwd(const FTrainGdnSavedForwardArgs& a) {
    return FlashTrainGDNSavedForwardArgs{
        static_cast<const uint16_t*>(a.q),    static_cast<const uint16_t*>(a.k),
        static_cast<const uint16_t*>(a.v),    static_cast<const float*>(a.g),
        a.beta,                               static_cast<const float*>(a.h0),
        static_cast<uint16_t*>(a.out),        static_cast<float*>(a.ht),
        static_cast<uint16_t*>(a.h_out),      static_cast<uint16_t*>(a.w_out),
        static_cast<uint16_t*>(a.vn_out),     static_cast<uint16_t*>(a.A_out),
        static_cast<float*>(a.gc_out),        static_cast<float*>(a.q_rstd_out),
        static_cast<float*>(a.k_rstd_out),    a.B, a.S, a.H, a.HV, a.K, a.V,
        a.scale,                              a.beta_bf16, a.l2norm_qk};
}

FlashTrainGDNSavedBackwardArgs toGdnSavedBwd(const FTrainGdnSavedBackwardArgs& a) {
    return FlashTrainGDNSavedBackwardArgs{
        static_cast<const uint16_t*>(a.q),    static_cast<const uint16_t*>(a.k),
        static_cast<const uint16_t*>(a.v),    static_cast<const float*>(a.g),
        a.beta,                               static_cast<const uint16_t*>(a.do_),
        static_cast<const float*>(a.dht),     static_cast<const uint16_t*>(a.h_in),
        static_cast<const uint16_t*>(a.w_in), static_cast<const uint16_t*>(a.vn_in),
        static_cast<const uint16_t*>(a.A_in), static_cast<const float*>(a.gc_in),
        static_cast<const float*>(a.q_rstd_in), static_cast<const float*>(a.k_rstd_in),
        static_cast<uint16_t*>(a.dq),         static_cast<uint16_t*>(a.dk),
        static_cast<uint16_t*>(a.dv),         static_cast<float*>(a.dg),
        a.dbeta,                              static_cast<float*>(a.dh0),
        a.B, a.S, a.H, a.HV, a.K, a.V,        a.scale, a.beta_bf16};
}
}  // namespace
#endif

extern "C" FTrainStatus ftrainGdnForwardSavedWorkspaceBytes(const FTrainGdnSavedForwardArgs* args,
                                                            uint64_t* workspace_bytes) {
    if (!args || !workspace_bytes) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    if (ftrain::Constraints{ftrain::getCurrentDeviceId()}.getArch() != "gfx936") {
        return mapGdnSavedRc(2, "GDN saved forward requires gfx936");
    }
    const auto fa = toGdnSavedFwd(*args);
    const size_t bytes = flash_train_gdn_saved_forward_workspace_bytes(&fa);
    if (bytes == 0) return mapGdnSavedRc(2, "GDN forward saved shape unsupported");
    *workspace_bytes = static_cast<uint64_t>(bytes);
    return FTRAIN_STATUS_SUCCESS;
#else
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdnForwardSaved(const FTrainGdnSavedForwardArgs* args, void* workspace,
                                              uint64_t workspace_bytes, FTrainStream stream) {
    if (!args) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const auto fa = toGdnSavedFwd(*args);
    const int rc  = flash_train_gdn_saved_forward_bf16(&fa, workspace, static_cast<size_t>(workspace_bytes), stream);
    return mapGdnSavedRc(rc, "GDN forward saved failed");
#else
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdnBackwardSavedWorkspaceBytes(const FTrainGdnSavedBackwardArgs* args,
                                                             uint64_t* workspace_bytes) {
    if (!args || !workspace_bytes) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    if (ftrain::Constraints{ftrain::getCurrentDeviceId()}.getArch() != "gfx936") {
        return mapGdnSavedRc(2, "GDN saved backward requires gfx936");
    }
    const auto ba = toGdnSavedBwd(*args);
    const size_t bytes = flash_train_gdn_saved_backward_workspace_bytes(&ba);
    if (bytes == 0) return mapGdnSavedRc(2, "GDN backward saved shape unsupported");
    *workspace_bytes = static_cast<uint64_t>(bytes);
    return FTRAIN_STATUS_SUCCESS;
#else
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}

extern "C" FTrainStatus ftrainGdnBackwardSaved(const FTrainGdnSavedBackwardArgs* args, void* workspace,
                                               uint64_t workspace_bytes, FTrainStream stream) {
    if (!args) return FTRAIN_STATUS_INVALID_ARGUMENT;
#ifdef FTRAIN_HAS_GFX936
    const auto ba = toGdnSavedBwd(*args);
    const int rc  = flash_train_gdn_saved_backward_bf16(&ba, workspace, static_cast<size_t>(workspace_bytes), stream);
    return mapGdnSavedRc(rc, "GDN backward saved failed");
#else
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return FTRAIN_STATUS_UNSUPPORTED;
#endif
}
