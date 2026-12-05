# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 hyper-connection kernels against the torch operators.

GPU tests: set ``PASCAL_GGUF_GPU_TESTS=1``.
"""

import os

import pytest
import torch

from vllm.models.ernie5_5 import kernels, ops

pytestmark = pytest.mark.skipif(
    os.environ.get("PASCAL_GGUF_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU test; set PASCAL_GGUF_GPU_TESTS=1",
)

STREAMS, HIDDEN, EPS, ITERS = 4, 4096, 1e-6, 20


def _inputs(num_tokens: int, seed: int, dtype: torch.dtype):
    gen = torch.Generator("cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen, device="cuda", dtype=dtype)

    # Streams of different magnitude, as deep layers have.
    residual = randn(num_tokens, STREAMS, HIDDEN) * torch.tensor(
        [0.02, 1.0, 7.0, 30.0], device="cuda"
    ).view(1, STREAMS, 1)
    fn = randn(24, STREAMS * HIDDEN) * 0.02
    return (
        residual.to(dtype),
        fn,
        randn(3) + 1.0,
        randn(24),
        randn(num_tokens, HIDDEN).to(dtype),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 3, 16, 17, 600])
def test_kernels_match_torch(num_tokens, dtype):
    residual, fn, scale, base, x = _inputs(num_tokens, num_tokens, dtype)
    got_input, got_post, got_comb = kernels.mhc_pre(
        residual, fn, scale, base, EPS, ITERS
    )
    want_input, want_post, want_comb = ops.mhc_pre(
        residual, fn, scale, base, EPS, ITERS
    )
    torch.testing.assert_close(got_post, want_post, rtol=0, atol=2e-5)
    torch.testing.assert_close(got_comb, want_comb, rtol=0, atol=2e-5)
    # The collapsed input is rounded to ``dtype``; compare before that rounding
    # can differ by more than one step of it.
    step = torch.finfo(dtype).eps
    torch.testing.assert_close(
        got_input.float(), want_input.float(), rtol=2 * step, atol=1e-4
    )
    got = kernels.mhc_post(x, residual, got_post, got_comb)
    want = ops.mhc_post(x, residual, got_post, got_comb)
    assert got.dtype == dtype and got.shape == residual.shape
    torch.testing.assert_close(got.float(), want.float(), rtol=2 * step, atol=1e-4)


def test_tolerances_can_tell_the_rms_formulas_apart():
    """Positive control: with a large eps, ``rsqrt(m + eps)`` must not pass."""
    residual, fn, scale, base, _ = _inputs(8, 0, torch.float16)
    residual = residual * 0.01
    _, got_post, _ = kernels.mhc_pre(residual, fn, scale, base, 1e-2, ITERS)
    flat = residual.flatten(1).float()
    other = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-2)
    logits = (flat @ fn.T * other)[:, STREAMS : 2 * STREAMS]
    wrong = 2 * torch.sigmoid(logits * scale[1] + base[STREAMS : 2 * STREAMS])
    assert (got_post - wrong).abs().max() > 1e-3


@pytest.mark.parametrize("position", [0, 5, 16, 599])
def test_a_token_does_not_depend_on_its_batch(position):
    residual, fn, scale, base, x = _inputs(600, 7, torch.float16)
    together = kernels.mhc_pre(residual, fn, scale, base, EPS, ITERS)
    one = residual[position : position + 1].clone()
    alone = kernels.mhc_pre(one, fn, scale, base, EPS, ITERS)
    for a, b in zip(alone, together):
        assert torch.equal(a, b[position : position + 1])
    got = kernels.mhc_post(x[position : position + 1], one, alone[1], alone[2])
    whole = kernels.mhc_post(x, residual, together[1], together[2])
    assert torch.equal(got, whole[position : position + 1])


def test_empty_batch():
    residual, fn, scale, base, x = _inputs(0, 0, torch.float16)
    layer_input, post, comb = kernels.mhc_pre(residual, fn, scale, base, EPS, ITERS)
    assert layer_input.shape == (0, HIDDEN) and comb.shape == (0, STREAMS, STREAMS)
    assert kernels.mhc_post(x, residual, post, comb).shape == residual.shape
