# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The torch operators of ERNIE 5.5 against independent references (CPU)."""

import math

import pytest
import torch

from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.models.deepseek_v4.pascal import ops as dsv4
from vllm.models.ernie5_5 import ops


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_mhc_matches_core_reference_where_the_formulas_agree():
    # ERNIE scales by 1 / (sqrt(m) + eps), core by rsqrt(m + eps): equal at eps=0.
    g = _gen(0)
    residual = torch.randn(5, 4, 32, generator=g, dtype=torch.bfloat16)
    fn = torch.randn(24, 128, generator=g) * 0.1
    scale = torch.randn(3, generator=g)
    base = torch.randn(24, generator=g)
    post, comb, layer_input = mhc_pre_torch(
        residual, fn, scale, base, 0.0, 0.0, 0.0, 2.0, 20
    )
    got_input, got_post, got_comb = ops.mhc_pre(residual, fn, scale, base, 0.0, 20)
    torch.testing.assert_close(got_post, post.squeeze(-1))
    torch.testing.assert_close(got_comb, comb)
    assert got_input.dtype == layer_input.dtype == torch.bfloat16
    torch.testing.assert_close(got_input.float(), layer_input.float())
    x = torch.randn(5, 32, generator=g, dtype=torch.bfloat16)
    want = mhc_post_torch(x, residual, post, comb)
    torch.testing.assert_close(ops.mhc_post(x, residual, got_post, got_comb), want)


def test_mhc_uses_the_ernie_rms_factor():
    residual = torch.full((1, 4, 8), 1e-3)
    fn = torch.zeros(24, 32)
    fn[0] = 1.0  # pre logit of stream 0 = sum(x) * factor
    one, zero = torch.ones(3), torch.zeros(24)
    eps = 1e-3
    x, _, _ = ops.mhc_pre(residual, fn, one, zero, eps, 1)
    factor = 1.0 / (1e-3 + eps)
    gates = [torch.sigmoid(torch.tensor(32 * 1e-3 * factor)).item(), 0.5, 0.5, 0.5]
    want = 1e-3 * sum(g + eps for g in gates)
    torch.testing.assert_close(x, torch.full((1, 8), want))


def test_tail_rope_matches_core_and_inverts():
    g = _gen(1)
    x = torch.randn(6, 3, 24, generator=g)
    angles = torch.rand(50, 4, generator=g) * 2 * math.pi
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)  # rope_dim 8
    positions = torch.tensor([0, 1, 7, 7, 20, 49])
    got = dsv4.apply_tail_rope(x, positions, cache)
    cos, sin = cache[positions].chunk(2, dim=-1)
    want = ApplyRotaryEmb.forward_static(x[..., -8:], cos, sin, is_neox_style=False)
    torch.testing.assert_close(got[..., :-8], x[..., :-8])
    torch.testing.assert_close(got[..., -8:], want)
    back = dsv4.apply_tail_rope(got, positions, cache, inverse=True)
    torch.testing.assert_close(back, x)


def test_attend_with_sink_and_mask():
    g = _gen(2)
    q, keys = torch.randn(2, 3, 4, generator=g), torch.randn(2, 5, 4, generator=g)
    values = torch.randn(2, 5, 2, generator=g)
    valid = torch.tensor([[1, 1, 0, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    sink = torch.tensor([0.3, -float("inf"), 2.0])
    got = dsv4.attend(q, keys, values, valid, sink, 0.5)
    for t in range(2):
        for h in range(3):
            rows = [m for m in range(5) if valid[t, m]]
            weights = [math.exp(0.5 * float(q[t, h] @ keys[t, m])) for m in rows]
            total = sum(weights) + math.exp(float(sink[h]))
            want = sum(
                (w / total * values[t, m] for w, m in zip(weights, rows)),
                torch.zeros(2),
            )
            if total:
                torch.testing.assert_close(got[t, h], want)
    # No row and a sink: nothing; the head without a sink has no row either.
    assert (got[1, 0] == 0).all() and (got[1, 2] == 0).all()


def test_compress_groups_is_a_per_feature_softmax():
    g = _gen(3)
    values = torch.randn(2, 8, 6, generator=g)
    scores = torch.randn(2, 8, 6, generator=g)
    weight = torch.randn(6, generator=g)
    got = dsv4.compress_groups(values, scores, weight, 1e-6)
    for i in range(2):
        pooled = torch.stack(
            [torch.softmax(scores[i, :, d], 0) @ values[i, :, d] for d in range(6)]
        )
        want = pooled / torch.sqrt(pooled.square().mean() + 1e-6) * weight
        torch.testing.assert_close(got[i], want)


@pytest.mark.parametrize("top_k", [3, 100])
def test_dsa_selection_is_window_plus_best_older(top_k):
    scores = torch.rand(5, 40, generator=_gen(4))
    positions = torch.tensor([0, 3, 4, 17, 39])
    window = 4
    index, valid = ops.dsa_selection(scores, positions, window, top_k)
    for t, p in enumerate(positions.tolist()):
        older = list(range(max(0, p - window + 1)))
        best = sorted(older, key=lambda j: -scores[t, j].item())[:top_k]
        want = sorted(best + list(range(max(0, p - window + 1), p + 1)))
        got = sorted(index[t][valid[t]].tolist())
        assert got == want, (p, got, want)


def test_group_proj_matches_per_group_matmul():
    g = _gen(5)
    o = torch.randn(3, 4, 5, generator=g)  # 4 heads of 5, 2 groups
    weight = torch.randn(2 * 3, 10, generator=g)  # rank 3 per group
    got = dsv4.group_proj(o, weight, 2)
    for t in range(3):
        want = torch.cat(
            [
                weight[3 * i : 3 * i + 3] @ o[t, 2 * i : 2 * i + 2].flatten()
                for i in (0, 1)
            ]
        )
        torch.testing.assert_close(got[t], want)
