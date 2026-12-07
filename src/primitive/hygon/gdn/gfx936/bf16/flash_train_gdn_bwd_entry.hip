// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// GDN backward entry: orchestrates the stage kernels (see flash_train_gdn_bwd.h and
// docs/GDN_backward_design_20261027.md).  Lives in gdn_bwd, which links gdn_chunk, so the forward
// library does not depend on any backward code and the applicability guard is the forward
// route query itself.
#include <hip/hip_runtime.h>

#include "../common/flash_train_gdn_bwd.h"
#include "../common/flash_train_gdn_bwd_entry.h"
#include "../common/flash_train_gdn_chunk_parallel.h"
#include "../common/flash_train_gdn_state_h.h"

namespace ftrain {
int transposeGdnState(const float* source, float* target, int b, int hv, int k, int v,
                      bool to_v_first, hipStream_t stream);
}  // namespace ftrain

namespace {

constexpr size_t al(size_t x) { return (x + 255) & ~size_t(255); }

struct Layout {
    size_t gc, w, u, vn, A, h, dh, dv2, pl, dqhv, dkhv, total;
};

Layout layout(const FlashTrainGDNChunkShape& s) {
    const size_t tok    = static_cast<size_t>(s.B) * s.S * s.HV;
    const size_t nt     = static_cast<size_t>(s.B) * (s.S / 64) * s.HV;
    const size_t planes = flash_train_gdn_bwd_dqkwg_dg_planes(s.K);
    const bool gqa      = s.HV != s.H;
    Layout l{};
    size_t off = 0;
    auto put   = [&](size_t& dst, size_t bytes) {
        dst  = off;
        off += al(bytes);
    };
    put(l.gc, tok * 4);
    put(l.w, tok * s.K * 2);  // later reused as dw
    put(l.u, tok * s.V * 2);  // later reused as dv_local
    put(l.vn, tok * s.V * 2);
    put(l.A, tok * 64 * 2);
    put(l.h, nt * s.K * s.V * 2);
    put(l.dh, nt * s.K * s.V * 2);
    put(l.dv2, tok * s.V * 2);
    put(l.pl, planes * tok * 4);
    put(l.dqhv, gqa ? tok * s.K * 2 : 0);
    put(l.dkhv, gqa ? tok * s.K * 2 : 0);
    l.total = off;
    return l;
}

bool backward_ok(const FlashTrainGDNChunkShape& s) {
    return s.B > 0 && s.H > 0 && s.HV > 0 && s.HV % s.H == 0 && s.S >= 512 && s.S % 64 == 0 &&
           (s.K == 64 || s.K == 128) && (s.V == 64 || s.V == 128) && (s.chunk_size == 0 || s.chunk_size == 32);
}

}  // namespace

extern "C" int flash_train_gdn_chunk_backward_supported(FlashTrainGDNChunkShape s) { return backward_ok(s) ? 1 : 0; }

extern "C" size_t flash_train_gdn_chunk_backward_workspace_bytes(FlashTrainGDNChunkShape s) {
    return backward_ok(s) ? layout(s).total : 0;
}

extern "C" int flash_train_gdn_chunk_bf16_backward_launch(const FlashTrainGDNChunkBackwardArgs* a, void* stream) {
    if (a == nullptr || a->q == nullptr || a->k == nullptr || a->v == nullptr || a->g == nullptr ||
        a->beta == nullptr || a->do_ == nullptr || a->dq == nullptr || a->dk == nullptr || a->dv == nullptr ||
        a->dg == nullptr || a->dbeta == nullptr) {
        return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    }
    const FlashTrainGDNChunkShape s = a->shape;
    if (!backward_ok(s)) return FLASH_TRAIN_GDN_CHUNK_UNSUPPORTED_CONTRACT;
    const Layout l = layout(s);
    if (a->workspace == nullptr) return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    if (a->workspace_bytes < l.total) return FLASH_TRAIN_GDN_CHUNK_INSUFFICIENT_WORKSPACE;
    char* p         = static_cast<char*>(a->workspace);
    float* gc       = reinterpret_cast<float*>(p + l.gc);
    uint16_t* w     = reinterpret_cast<uint16_t*>(p + l.w);
    uint16_t* u     = reinterpret_cast<uint16_t*>(p + l.u);
    uint16_t* vn    = reinterpret_cast<uint16_t*>(p + l.vn);
    uint16_t* A     = reinterpret_cast<uint16_t*>(p + l.A);
    uint16_t* h     = reinterpret_cast<uint16_t*>(p + l.h);
    uint16_t* dh    = reinterpret_cast<uint16_t*>(p + l.dh);
    uint16_t* dv2   = reinterpret_cast<uint16_t*>(p + l.dv2);
    float* pl       = reinterpret_cast<float*>(p + l.pl);
    const bool gqa  = s.HV != s.H;
    uint16_t* dq_hv = gqa ? reinterpret_cast<uint16_t*>(p + l.dqhv) : a->dq;
    uint16_t* dk_hv = gqa ? reinterpret_cast<uint16_t*>(p + l.dkhv) : a->dk;
    uint16_t* dw    = w;  // w is dead once B2 has run
    uint16_t* dvl   = u;  // u is dead once R2 has run
    void* st        = stream;
    int rc;

    FlashTrainGDNIntraArgs ia{a->k, a->v, a->g, a->beta, w, u, gc, s.B, s.S, s.H, s.HV, s.K, s.V, A};
    if ((rc = flash_train_gdn_intra_bf16(&ia, st)) != 0) return rc == 1 ? 1 : FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    FlashTrainGDNStateHArgs ha{a->k, w, u, gc, a->h0, h, vn, nullptr, s.B, s.S, s.H, s.HV, s.K, s.V, 0, 1};
    if (flash_train_gdn_state_h_bf16(&ha, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    FlashTrainGDNBwdDvLocalArgs va{a->q, a->k, a->do_, gc, dvl, s.B, s.S, s.H, s.HV, s.K, s.V, a->scale};
    if (flash_train_gdn_bwd_dv_local_bf16(&va, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    FlashTrainGDNBwdDhuArgs da{a->q,   a->k, w,   a->do_, dvl,  gc,  a->dht, dh,       dv2,
                               a->dh0, s.B,  s.S, s.H,    s.HV, s.K, s.V,    a->scale, 1};
    if (flash_train_gdn_bwd_dhu_bf16(&da, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    FlashTrainGDNBwdDqkwgArgs qa{a->q, a->k, vn,  a->do_, dv2, h,    dh,  gc,  dq_hv,   dk_hv,
                                 dw,   pl,   s.B, s.S,    s.H, s.HV, s.K, s.V, a->scale};
    if (flash_train_gdn_bwd_dqkwg_bf16(&qa, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    FlashTrainGDNBwdWyArgs wa{a->k,  a->v,  A,        dw,  dv2, dk_hv, a->beta, gc,  pl, dk_hv,
                              a->dv, a->dg, a->dbeta, s.B, s.S, s.H,   s.HV,    s.K, s.V};
    if (flash_train_gdn_bwd_wy_bf16(&wa, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    if (gqa) {
        FlashTrainGDNBwdGroupSumArgs ga{dq_hv, dk_hv, a->dq, a->dk, s.B, s.S, s.H, s.HV, s.K};
        if (flash_train_gdn_bwd_groupsum_bf16(&ga, st) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }
    return FLASH_TRAIN_GDN_CHUNK_SUCCESS;
}

namespace {

bool saved_shape_ok(int B, int S, int H, int HV, int K, int V) {
    return B > 0 && H > 0 && HV > 0 && HV % H == 0 && S >= 512 && S % 64 == 0 &&
           (K == 64 || K == 128) && (V == 64 || V == 128);
}

struct SavedFwdLayout {
    size_t gc, w, u, vn, h, qr, kr, total;
};

SavedFwdLayout saved_fwd_layout(const FlashTrainGDNSavedForwardArgs& a) {
    const size_t tok   = static_cast<size_t>(a.B) * a.S * a.HV;
    const size_t tok_h = static_cast<size_t>(a.B) * a.S * a.H;
    const size_t nt    = static_cast<size_t>(a.B) * (a.S / 64) * a.HV;
    SavedFwdLayout l{};
    size_t off = 0;
    auto put   = [&](size_t& dst, size_t bytes) {
        dst = off;
        if (bytes) off += al(bytes);
    };
    put(l.gc, a.gc_out ? 0 : tok * 4);
    put(l.w, a.w_out ? 0 : tok * a.K * 2);
    put(l.u, tok * a.V * 2);
    put(l.vn, a.vn_out ? 0 : tok * a.V * 2);
    put(l.h, a.h_out ? 0 : nt * a.K * a.V * 2);
    put(l.qr, (a.l2norm_qk && !a.q_rstd_out) ? tok_h * 4 : 0);
    put(l.kr, (a.l2norm_qk && !a.k_rstd_out) ? tok_h * 4 : 0);
    l.total = off;
    return l;
}

struct SavedBwdLayout {
    size_t dh, dv2, dvl_dw, pl, dqhv, dkhv, dht_v, dh0_v, total;
};

SavedBwdLayout saved_bwd_layout(const FlashTrainGDNSavedBackwardArgs& a) {
    const size_t tok    = static_cast<size_t>(a.B) * a.S * a.HV;
    const size_t nt     = static_cast<size_t>(a.B) * (a.S / 64) * a.HV;
    const size_t planes = flash_train_gdn_bwd_dqkwg_dg_planes(a.K);
    const size_t kv_max = static_cast<size_t>(a.K > a.V ? a.K : a.V);
    const size_t st_b   = static_cast<size_t>(a.B) * a.HV * a.K * a.V * 4;
    const bool gqa      = a.HV != a.H;
    SavedBwdLayout l{};
    size_t off = 0;
    auto put   = [&](size_t& dst, size_t bytes) {
        dst = off;
        if (bytes) off += al(bytes);
    };
    put(l.dh, nt * a.K * a.V * 2);
    put(l.dv2, tok * a.V * 2);
    put(l.dvl_dw, tok * kv_max * 2);  // dvl (B1->B2) aliased with dw (B3->B4)
    put(l.pl, planes * tok * 4);
    put(l.dqhv, gqa ? tok * a.K * 2 : 0);
    put(l.dkhv, gqa ? tok * a.K * 2 : 0);
    put(l.dht_v, a.dht ? st_b : 0);
    put(l.dh0_v, a.dh0 ? st_b : 0);
    l.total = off;
    return l;
}

}  // namespace

extern "C" size_t flash_train_gdn_saved_forward_workspace_bytes(const FlashTrainGDNSavedForwardArgs* a) {
    if (!a || !saved_shape_ok(a->B, a->S, a->H, a->HV, a->K, a->V)) return 0;
    return saved_fwd_layout(*a).total;
}

extern "C" int flash_train_gdn_saved_forward_bf16(const FlashTrainGDNSavedForwardArgs* a, void* workspace,
                                                  size_t workspace_bytes, void* stream) {
    if (!a || !a->q || !a->k || !a->v || !a->g || !a->beta || !a->out) return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    if (!saved_shape_ok(a->B, a->S, a->H, a->HV, a->K, a->V)) return FLASH_TRAIN_GDN_CHUNK_UNSUPPORTED_CONTRACT;
    const SavedFwdLayout l = saved_fwd_layout(*a);
    if (l.total > 0 && !workspace) return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    if (workspace_bytes < l.total) return FLASH_TRAIN_GDN_CHUNK_INSUFFICIENT_WORKSPACE;
    char* p      = static_cast<char*>(workspace);
    float* gc    = a->gc_out ? a->gc_out : reinterpret_cast<float*>(p + l.gc);
    uint16_t* w  = a->w_out ? a->w_out : reinterpret_cast<uint16_t*>(p + l.w);
    uint16_t* u  = reinterpret_cast<uint16_t*>(p + l.u);
    uint16_t* vn = a->vn_out ? a->vn_out : reinterpret_cast<uint16_t*>(p + l.vn);
    uint16_t* h  = a->h_out ? a->h_out : reinterpret_cast<uint16_t*>(p + l.h);
    float* qr    = a->l2norm_qk ? (a->q_rstd_out ? a->q_rstd_out : reinterpret_cast<float*>(p + l.qr)) : nullptr;
    float* kr    = a->l2norm_qk ? (a->k_rstd_out ? a->k_rstd_out : reinterpret_cast<float*>(p + l.kr)) : nullptr;
    const float* beta_f      = a->beta_bf16 ? nullptr : static_cast<const float*>(a->beta);
    const uint16_t* beta_b16 = a->beta_bf16 ? static_cast<const uint16_t*>(a->beta) : nullptr;

    if (a->l2norm_qk) {
        if (flash_train_gdn_qk_l2norm_rstd_bf16(a->q, a->k, qr, kr, a->B, a->S, a->H, a->K, stream) != 0)
            return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }

    FlashTrainGDNIntraArgs ia{a->k, a->v, a->g, beta_f, w, u, gc, a->B, a->S, a->H, a->HV, a->K, a->V, a->A_out,
                              beta_b16, kr};
    int rc = flash_train_gdn_intra_bf16(&ia, stream);
    if (rc != 0) return rc == 1 ? FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER : FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    FlashTrainGDNStateHArgs ha{a->k, w, u, gc, a->h0, h, vn, a->ht, a->B, a->S, a->H, a->HV, a->K, a->V, 0, 1, kr};
    if (flash_train_gdn_state_h_bf16(&ha, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    FlashTrainGDNChunkOArgs oa{a->q, a->k, vn, h, gc, a->out, a->B, a->S, a->H, a->HV, a->K, a->V, a->scale, qr, kr};
    if (flash_train_gdn_chunk_o_bf16(&oa, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    return FLASH_TRAIN_GDN_CHUNK_SUCCESS;
}

extern "C" size_t flash_train_gdn_saved_backward_workspace_bytes(const FlashTrainGDNSavedBackwardArgs* a) {
    if (!a || !saved_shape_ok(a->B, a->S, a->H, a->HV, a->K, a->V)) return 0;
    return saved_bwd_layout(*a).total;
}

extern "C" int flash_train_gdn_saved_backward_bf16(const FlashTrainGDNSavedBackwardArgs* a, void* workspace,
                                                   size_t workspace_bytes, void* stream) {
    if (!a || !a->q || !a->k || !a->v || !a->g || !a->beta || !a->do_ || !a->h_in || !a->w_in || !a->vn_in ||
        !a->A_in || !a->gc_in || !a->dq || !a->dk || !a->dv || !a->dg || !a->dbeta) {
        return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    }
    if (!saved_shape_ok(a->B, a->S, a->H, a->HV, a->K, a->V)) return FLASH_TRAIN_GDN_CHUNK_UNSUPPORTED_CONTRACT;
    const SavedBwdLayout l = saved_bwd_layout(*a);
    if (l.total > 0 && !workspace) return FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER;
    if (workspace_bytes < l.total) return FLASH_TRAIN_GDN_CHUNK_INSUFFICIENT_WORKSPACE;
    char* p          = static_cast<char*>(workspace);
    uint16_t* dh     = reinterpret_cast<uint16_t*>(p + l.dh);
    uint16_t* dv2    = reinterpret_cast<uint16_t*>(p + l.dv2);
    uint16_t* dvl    = reinterpret_cast<uint16_t*>(p + l.dvl_dw);
    uint16_t* dw     = dvl;  // dvl is dead after B2 dhu; dw is produced in B3 dqkwg
    float* pl        = reinterpret_cast<float*>(p + l.pl);
    const bool gqa   = a->HV != a->H;
    uint16_t* dq_hv  = gqa ? reinterpret_cast<uint16_t*>(p + l.dqhv) : a->dq;
    uint16_t* dk_hv  = gqa ? reinterpret_cast<uint16_t*>(p + l.dkhv) : a->dk;
    float* dht_v     = a->dht ? reinterpret_cast<float*>(p + l.dht_v) : nullptr;
    float* dh0_v     = a->dh0 ? reinterpret_cast<float*>(p + l.dh0_v) : nullptr;
    hipStream_t hst  = static_cast<hipStream_t>(stream);
    const float* beta_f      = a->beta_bf16 ? nullptr : static_cast<const float*>(a->beta);
    const uint16_t* beta_b16 = a->beta_bf16 ? static_cast<const uint16_t*>(a->beta) : nullptr;
    float* dbeta_f           = a->beta_bf16 ? nullptr : static_cast<float*>(a->dbeta);
    uint16_t* dbeta_b16      = a->beta_bf16 ? static_cast<uint16_t*>(a->dbeta) : nullptr;
    const bool has_l2        = (a->q_rstd_in != nullptr && a->k_rstd_in != nullptr);

    if (a->dht && ftrain::transposeGdnState(a->dht, dht_v, a->B, a->HV, a->K, a->V, true, hst) != 0) {
        return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }

    FlashTrainGDNBwdDvLocalArgs va{a->q, a->k, a->do_, a->gc_in, dvl, a->B, a->S, a->H, a->HV, a->K, a->V, a->scale,
                                   a->q_rstd_in, a->k_rstd_in};
    if (flash_train_gdn_bwd_dv_local_bf16(&va, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    FlashTrainGDNBwdDhuArgs da{a->q, a->k, a->w_in, a->do_, dvl, a->gc_in, dht_v, dh, dv2, dh0_v,
                               a->B, a->S, a->H, a->HV, a->K, a->V, a->scale, 1, a->q_rstd_in, a->k_rstd_in};
    if (flash_train_gdn_bwd_dhu_bf16(&da, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    FlashTrainGDNBwdDqkwgArgs qa{a->q, a->k, a->vn_in, a->do_, dv2, a->h_in, dh, a->gc_in, dq_hv, dk_hv, dw, pl,
                                 a->B, a->S, a->H, a->HV, a->K, a->V, a->scale, a->q_rstd_in, a->k_rstd_in};
    if (flash_train_gdn_bwd_dqkwg_bf16(&qa, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    if (has_l2 && !gqa) {
        if (flash_train_gdn_bwd_l2norm_inplace_bf16(a->q, a->q_rstd_in, a->dq, a->B, a->S, a->H, a->K, stream) != 0)
            return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }

    FlashTrainGDNBwdWyArgs wa{a->k, a->v, a->A_in, dw, dv2, dk_hv, beta_f, a->gc_in, pl, dk_hv, a->dv, a->dg, dbeta_f,
                              a->B, a->S, a->H, a->HV, a->K, a->V, beta_b16, dbeta_b16, a->k_rstd_in,
                              (has_l2 && !gqa) ? 1 : 0};
    if (flash_train_gdn_bwd_wy_bf16(&wa, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;

    if (gqa) {
        FlashTrainGDNBwdGroupSumArgs ga{dq_hv, dk_hv, a->dq, a->dk, a->B, a->S, a->H, a->HV, a->K,
                                        has_l2 ? a->q : nullptr, has_l2 ? a->k : nullptr,
                                        has_l2 ? a->q_rstd_in : nullptr, has_l2 ? a->k_rstd_in : nullptr};
        if (flash_train_gdn_bwd_groupsum_bf16(&ga, stream) != 0) return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }

    if (a->dh0 && ftrain::transposeGdnState(dh0_v, a->dh0, a->B, a->HV, a->K, a->V, false, hst) != 0) {
        return FLASH_TRAIN_GDN_CHUNK_HIP_ERROR;
    }
    return FLASH_TRAIN_GDN_CHUNK_SUCCESS;
}
