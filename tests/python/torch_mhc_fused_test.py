# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from flash_train.torch import fused_mhc_post, fused_mhc_pre

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no visible HCU device"
)


def _fp32_reference_step(
    x,
    w,
    alpha_pre,
    alpha_post,
    alpha_res,
    bias,
    output_bias,
    sublayer,
    num_iterations=20,
    eps=1e-6,
    compute_h_eps=1e-6,
    sinkhorn_eps=1e-6,
):
    S, B, N, C = x.shape
    xf = x.float()
    K = N * C
    x2 = xf.reshape(S * B, K)
    proj = x2 @ w.float().t()
    r = torch.sqrt((x2 * x2).mean(dim=-1, keepdim=True))
    inv_r = 1.0 / (r + eps)
    alpha = torch.cat(
        [
            alpha_pre.float().expand(N),
            alpha_post.float().expand(N),
            alpha_res.float().expand(N * N),
        ]
    )
    h = proj * alpha * inv_r + bias.float()
    h_pre = torch.sigmoid(h[:, :N]) + compute_h_eps
    h_post = 2.0 * torch.sigmoid(h[:, N : 2 * N])
    logits = h[:, 2 * N :].reshape(S * B, N, N)
    v = torch.softmax(logits, dim=-1) + sinkhorn_eps
    if num_iterations > 0:
        v = v / (v.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    for _ in range(1, num_iterations):
        v = v / (v.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        v = v / (v.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    h_res = v.reshape(S, B, N, N)
    agg = (xf * h_pre.reshape(S, B, N, 1)).sum(dim=-2)
    upd = sublayer(agg)
    if output_bias is not None:
        upd = upd + output_bias.float()
    out = torch.einsum("sbij,sbic->sbjc", h_res, xf) + h_post.reshape(
        S, B, N, 1
    ) * upd.unsqueeze(-2)
    return out


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float()
    e = expected.detach().float()
    return float((a - e).norm() / (e.norm() + 1e-12))


def _make_inputs(S, B, N, C, with_bias=True, seed=42):
    torch.manual_seed(seed)
    out_n = N * N + 2 * N
    x = torch.randn(S, B, N, C, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(out_n, N * C, device="cuda", dtype=torch.float32) * 0.02
    ap = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    ao = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    ar = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    b = torch.randn(out_n, device="cuda", dtype=torch.float32) * 0.1
    ob = (
        torch.randn(C, device="cuda", dtype=torch.float32) * 0.1
        if with_bias
        else None
    )
    dy = torch.randn(S, B, N, C, device="cuda", dtype=torch.bfloat16) * 0.5
    return x, w, ap, ao, ar, b, ob, dy


@pytest.mark.parametrize(
    "S,B,N,C,with_bias",
    [
        (16, 1, 4, 128, True),   # C % 512 != 0 packed fallback
        (48, 1, 4, 128, False),  # RowPanels=3 packed fallback, no output_bias
        (16, 1, 4, 512, True),   # C % 512 == 0 row-stream exact tile
        (127, 1, 4, 512, True),  # C % 512 == 0 row-stream padded M tail
        (256, 2, 4, 512, False), # B > 1, no output_bias
        (64, 1, 2, 256, True),   # N != 4 universal staged fallback
        (4096, 1, 4, 4096, True),
        (512, 1, 4, 5120, True),
        (512, 1, 4, 7168, True),
    ],
)
def test_fused_mhc_pre_post_matches_fp32_reference(S, B, N, C, with_bias):
    x0, w0, ap0, ao0, ar0, b0, ob0, dy = _make_inputs(S, B, N, C, with_bias)

    def run_ref():
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = None if ob0 is None else ob0.clone().requires_grad_(True)
        out = _fp32_reference_step(x, w, ap, ao, ar, b, ob, F.silu)
        out.backward(dy.float())
        return out, [x.grad, w.grad, ap.grad, ao.grad, ar.grad, b.grad, None if ob is None else ob.grad]

    def run_fused(mode=0):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = None if ob0 is None else ob0.clone().requires_grad_(True)
        agg, state = fused_mhc_pre(x, w, ap, ao, ar, b, mode=mode)
        out = fused_mhc_post(F.silu(agg), state, output_bias=ob)
        out.backward(dy)
        return out, [x.grad, w.grad, ap.grad, ao.grad, ar.grad, b.grad, None if ob is None else ob.grad]

    ref_out, ref_grads = run_ref()
    act_out, act_grads = run_fused(mode=0)
    stg_out, stg_grads = run_fused(mode=1)

    # 1) End-to-end fidelity against pure FP32 math (output and tensor grads).
    assert _rel_l2(act_out, ref_out) < 5e-3
    for idx, tol in [(0, 6e-3), (1, 6e-3), (4, 1e-3), (5, 1e-2), (6, 6e-3)]:
        if ref_grads[idx] is None:
            assert act_grads[idx] is None
        else:
            assert _rel_l2(act_grads[idx], ref_grads[idx]) < tol, (
                f"vs FP32 ref grad[{idx}] rel_l2={_rel_l2(act_grads[idx], ref_grads[idx]):.3e} >= {tol}"
            )

    # 2) Tight parity against upstream staged BF16-boundary ops across ALL 7 grads
    #    (including cancellation-prone scalar alpha gradients).
    assert _rel_l2(act_out, stg_out) < 1e-3
    stg_tol = [5e-3, 1e-3, 2e-3, 2e-3, 1e-4, 1e-3, 1e-3]
    for idx, (a, s, t) in enumerate(zip(act_grads, stg_grads, stg_tol)):
        if s is None:
            assert a is None
        else:
            assert _rel_l2(a, s) < t, f"vs staged grad[{idx}] rel_l2={_rel_l2(a, s):.3e} >= {t}"


def test_fused_mhc_preserves_arbitrary_megatron_sublayer():
    S, B, N, C = 128, 1, 4, 512
    x0, w0, ap0, ao0, ar0, b0, ob0, dy = _make_inputs(S, B, N, C, with_bias=True, seed=7)
    torch.manual_seed(123)
    proj_w0 = torch.randn(C, C, device="cuda", dtype=torch.bfloat16) * (C ** -0.5)

    def run_ref():
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = ob0.clone().requires_grad_(True)
        pw = proj_w0.float().clone().requires_grad_(True)
        sublayer = lambda t: F.gelu(F.layer_norm(t, (C,))) @ pw
        out = _fp32_reference_step(x, w, ap, ao, ar, b, ob, sublayer)
        out.backward(dy.float())
        return out, x.grad, w.grad, pw.grad

    def run_fused():
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = ob0.clone().requires_grad_(True)
        pw = proj_w0.clone().requires_grad_(True)
        agg, state = fused_mhc_pre(x, w, ap, ao, ar, b)
        upd = F.gelu(F.layer_norm(agg, (C,))) @ pw
        out = fused_mhc_post(upd, state, output_bias=ob)
        out.backward(dy)
        return out, x.grad, w.grad, pw.grad

    ro, rdx, rdw, rpw = run_ref()
    fo, fdx, fdw, fpw = run_fused()
    assert _rel_l2(fo, ro) < 1e-2
    assert _rel_l2(fdx, rdx) < 1e-2
    assert _rel_l2(fdw, rdw) < 1e-2
    assert _rel_l2(fpw, rpw) < 1e-2


def test_fused_mhc_standalone_pre_and_no_grad():
    S, B, N, C = 64, 1, 4, 512
    x0, w0, ap0, ao0, ar0, b0, _, _ = _make_inputs(S, B, N, C, with_bias=False, seed=11)

    with torch.no_grad():
        agg_ng, state_ng = fused_mhc_pre(x0, w0, ap0, ao0, ar0, b0)
        out_ng = fused_mhc_post(F.silu(agg_ng), state_ng)
        assert out_ng.shape == x0.shape

    # Backward through fused_mhc_pre without calling fused_mhc_post (dx_accum=None path).
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    ap = ap0.clone().requires_grad_(True)
    ao = ao0.clone().requires_grad_(True)
    ar = ar0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    agg, _ = fused_mhc_pre(x, w, ap, ao, ar, b)
    g_agg = torch.randn_like(agg)
    agg.backward(g_agg)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert ap.grad is not None and torch.isfinite(ap.grad).all()
    assert torch.all(ao.grad == 0)
    assert torch.all(ar.grad == 0)


def test_fused_mhc_mode0_matches_mode1_staged_fallback():
    S, B, N, C = 128, 1, 4, 512
    x0, w0, ap0, ao0, ar0, b0, ob0, dy = _make_inputs(S, B, N, C, with_bias=True, seed=19)

    def run(mode):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = ob0.clone().requires_grad_(True)
        agg, state = fused_mhc_pre(x, w, ap, ao, ar, b, mode=mode)
        out = fused_mhc_post(F.silu(agg), state, output_bias=ob)
        out.backward(dy)
        return out, [x.grad, w.grad, ap.grad, ao.grad, ar.grad, b.grad, ob.grad]

    o0, g0 = run(0)
    o1, g1 = run(1)
    assert _rel_l2(o0, o1) < 1e-3
    for a, b in zip(g0, g1):
        assert _rel_l2(a, b) < 5e-3


def test_fused_mhc_deterministic_bit_exact():
    S, B, N, C = 512, 1, 4, 4096
    x0, w0, ap0, ao0, ar0, b0, ob0, dy = _make_inputs(S, B, N, C, with_bias=True, seed=23)

    def run():
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        ao = ao0.clone().requires_grad_(True)
        ar = ar0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        ob = ob0.clone().requires_grad_(True)
        agg, state = fused_mhc_pre(x, w, ap, ao, ar, b)
        out = fused_mhc_post(F.silu(agg), state, output_bias=ob)
        out.backward(dy)
        return out, [x.grad, w.grad, ap.grad, ao.grad, ar.grad, b.grad, ob.grad]

    o1, g1 = run()
    o2, g2 = run()
    assert torch.equal(o1, o2)
    for a, b in zip(g1, g2):
        assert torch.equal(a, b)
