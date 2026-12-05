# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 routing and MultiMax kernels against their torch expressions.

GPU tests: set ``PASCAL_GGUF_GPU_TESTS=1``.
"""

import os

import pytest
import torch

from vllm.models.ernie5_5 import moe
from vllm.models.ernie5_5.model import Ernie5_5ParallelLMHead

pytestmark = pytest.mark.skipif(
    os.environ.get("PASCAL_GGUF_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU test; set PASCAL_GGUF_GPU_TESTS=1",
)


def _by_id(weights: torch.Tensor, ids: torch.Tensor):
    ids, order = ids.sort(dim=-1)
    return weights.gather(1, order), ids


@pytest.mark.parametrize("num_tokens", [1, 7, 513])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("padded", [False, True])
def test_routing_matches_torch(monkeypatch, num_tokens, renormalize, padded):
    gen = torch.Generator("cuda").manual_seed(num_tokens)
    experts, topk = 512, 10

    def rand(*shape):
        return torch.rand(shape, generator=gen, device="cuda", dtype=torch.float32)

    logits = rand(num_tokens, 2 * experts) * 16 - 8
    scores = moe.split_sigmoid_sum(logits, experts)
    torch.testing.assert_close(
        scores,
        logits[:, :experts].sigmoid() + logits[:, experts:].sigmoid(),
        rtol=3e-7,
        atol=3e-7,
    )
    bias = rand(experts) * 0.2 - 0.1
    scale = rand(experts) + 0.5
    mask = None
    if padded:
        mask = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
        mask[num_tokens // 2 :] = True
    monkeypatch.setattr(moe, "_padding_mask", lambda n: mask)

    got_w, got_i = moe.ernie5_5_routing(
        None, scores, topk, renormalize, bias=bias, scale=scale
    )
    want_w, want_i = moe._ernie5_5_routing_torch(
        scores, topk, renormalize, bias, scale, mask
    )
    got_w, got_i = _by_id(got_w, got_i)
    want_w, want_i = _by_id(want_w, want_i)
    assert torch.equal(got_i, want_i)
    # Renormalization sums the same ten values in another slot order.
    torch.testing.assert_close(got_w, want_w, rtol=1e-6, atol=1e-7)
    if padded:
        assert (got_i[mask] == -1).all() and (got_w[mask] == 0).all()


def test_routing_selects_on_bias_but_weights_without_it(monkeypatch):
    monkeypatch.setattr(moe, "_padding_mask", lambda n: None)
    scores = torch.full((1, 16), 0.5, device="cuda")
    scores[0, :3] = torch.tensor([0.9, 0.8, 0.7], device="cuda")
    bias = torch.zeros(16, device="cuda")
    bias[11] = 10.0
    scale = torch.arange(1, 17, dtype=torch.float32, device="cuda")
    weights, ids = _by_id(
        *moe.ernie5_5_routing(None, scores, 3, False, bias=bias, scale=scale)
    )
    assert ids.tolist() == [[0, 1, 11]]
    torch.testing.assert_close(
        weights, torch.tensor([[0.9, 0.8 * 2, 0.5 * 12]], device="cuda")
    )


@pytest.mark.parametrize("shape", [(1, 201216), (5, 4099)])
def test_multimax_matches_torch(shape):
    head = Ernie5_5ParallelLMHead.__new__(Ernie5_5ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.register_buffer("multimax_ranges", torch.tensor([-1.0, 2.0, -3.0, 4.0]).cuda())
    head.register_buffer("multimax_ts", torch.tensor([0.1, 0.2, 0.03, 0.04]).cuda())
    gen = torch.Generator("cuda").manual_seed(0)
    logits = torch.randn(shape, generator=gen, device="cuda") * 5
    # The torch expression runs on CPU, so it cannot share the kernel's code path.
    r, t = head.multimax_ranges.cpu(), head.multimax_ts.cpu()
    x = logits.cpu()
    want = (
        x
        + t[0] * (r[0] - x).relu()
        + t[1] * (x - r[1]).relu()
        + t[2] * (r[2] - x).relu().square()
        + t[3] * (x - r[3]).relu().square()
    )
    got = head.multimax(logits)
    assert got is logits
    torch.testing.assert_close(got.cpu(), want, rtol=3e-7, atol=3e-7)
