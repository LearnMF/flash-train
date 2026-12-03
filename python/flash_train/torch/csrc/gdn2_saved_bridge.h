// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_GDN2_SAVED_BRIDGE_H_
#define FLASH_TRAIN_TORCH_GDN2_SAVED_BRIDGE_H_

#include <cstdint>

namespace flash_train_torch {

struct Gdn2SavedFwdBridgeArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* b;
    const void* wg;
    void* out;
    void* h_out;
    void* aqk_out;
    void* akk_inv_out;
    void* vn_out;
    void* w_out;
    void* kg_out;
    void* qg_out;
    void* gclast_out;
    void* q_rstd_out;
    void* k_rstd_out;
    int B, S, H, HV, K, V;
    float scale;
    int gbw_bf16;
    int l2norm_qk;
};

struct Gdn2SavedBwdBridgeArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* b;
    const void* wg;
    const void* do_;
    const void* dht;
    const void* h_in;
    const void* aqk_in;
    const void* akk_inv_in;
    const void* vn_in;
    const void* w_in;
    const void* kg_in;
    const void* qg_in;
    const void* gl_in;
    const void* q_rstd_in;
    const void* k_rstd_in;
    void* dq;
    void* dk;
    void* dv;
    void* dg;
    void* db;
    void* dw;
    void* dh0;
    int B, S, H, HV, K, V;
    float scale;
    int gbw_bf16;
    int dg_bf16;
};

unsigned char queryGdn2SavedForwardWorkspace(const Gdn2SavedFwdBridgeArgs* args, std::uint64_t* bytes);
unsigned char runGdn2SavedForward(const Gdn2SavedFwdBridgeArgs* args, void* workspace, std::uint64_t bytes,
                                  void* stream);
unsigned char queryGdn2SavedBackwardWorkspace(const Gdn2SavedBwdBridgeArgs* args, std::uint64_t* bytes);
unsigned char runGdn2SavedBackward(const Gdn2SavedBwdBridgeArgs* args, void* workspace, std::uint64_t bytes,
                                   void* stream);

}  // namespace flash_train_torch

#endif
