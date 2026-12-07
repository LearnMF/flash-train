// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_GDN_SAVED_BRIDGE_H_
#define FLASH_TRAIN_TORCH_GDN_SAVED_BRIDGE_H_

#include <cstdint>

namespace flash_train_torch {

struct GdnSavedFwdBridgeArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const void* h0;
    void* out;
    void* ht;
    void* h_out;
    void* w_out;
    void* vn_out;
    void* A_out;
    void* gc_out;
    void* q_rstd_out;
    void* k_rstd_out;
    int B, S, H, HV, K, V;
    float scale;
    int beta_bf16;
    int l2norm_qk;
};

struct GdnSavedBwdBridgeArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const void* do_;
    const void* dht;
    const void* h_in;
    const void* w_in;
    const void* vn_in;
    const void* A_in;
    const void* gc_in;
    const void* q_rstd_in;
    const void* k_rstd_in;
    void* dq;
    void* dk;
    void* dv;
    void* dg;
    void* dbeta;
    void* dh0;
    int B, S, H, HV, K, V;
    float scale;
    int beta_bf16;
};

unsigned char queryGdnSavedForwardWorkspace(const GdnSavedFwdBridgeArgs* args, std::uint64_t* bytes);
unsigned char runGdnSavedForward(const GdnSavedFwdBridgeArgs* args, void* workspace, std::uint64_t bytes,
                                 void* stream);
unsigned char queryGdnSavedBackwardWorkspace(const GdnSavedBwdBridgeArgs* args, std::uint64_t* bytes);
unsigned char runGdnSavedBackward(const GdnSavedBwdBridgeArgs* args, void* workspace, std::uint64_t bytes,
                                  void* stream);

}  // namespace flash_train_torch

#endif
