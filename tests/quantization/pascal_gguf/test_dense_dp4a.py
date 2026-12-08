# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PASCAL_GGUF_DENSE_DP4A: int8-activation GEMM of the quantized dense layers."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import dense_quant as dq

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (6, 1)),
    reason="needs an sm_61 CUDA device",
)


def _weights(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g)
    scales = (torch.rand(n, k // 32, generator=g) * 2e-4 + 5e-5).half()
    return codes.cuda(), scales.cuda()


def _acts(m, k, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, k, generator=g).half().cuda()


def _round_q8(x):
    """The kernel's per-32 int8 rounding, with IEEE fp32 divisions via float64.

    torch's tensor / scalar multiplies by a reciprocal, which rounds exact .5
    ties the other way.
    """
    g = x.double().reshape(x.shape[0], -1, 32)
    amax = g.abs().amax(-1, keepdim=True)
    c127 = torch.full_like(amax, 127.0)
    s = (amax / c127).float().double()
    inv = torch.where(amax > 0, (c127 / amax).float(), 0.0)
    return (torch.round((g.float() * inv).double()) * s).reshape(x.shape)


def _reference(codes, scales, xd):
    n, k = codes.shape
    w = codes.double().reshape(n, k // 32, 32) * scales.double()[..., None]
    return xd @ w.reshape(n, k).T


def _within_fp16(y, ref):
    """Whether y is ref up to the final fp16 rounding and fp32 accumulation."""
    bound = ref.abs() * 2.0**-11 + 2e-6 * ref.abs().max()
    return bool(((y.double() - ref).abs() <= bound).all())


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 256, 64),
        (64, 200, 96),  # N not a multiple of the tile, odd number of groups
        (97, 1024, 2048),
        (512, 2048, 512),
        (130, 384, 4096),
    ],
)
def test_matches_reference_on_rounded_activations(m, n, k):
    codes, scales = _weights(n, k)
    x = _acts(m, k)
    if m > 1:
        x[m // 2] = 0  # all-zero token
    x[0, 32:64] = 0  # all-zero group
    y = dq.dq_dp4a(codes, scales, x)
    assert torch.isfinite(y).all()
    if m > 1:
        assert (y[m // 2] == 0).all()
    assert _within_fp16(y, _reference(codes, scales, _round_q8(x)))
    # the bound is tight enough to see the activation rounding itself
    assert not _within_fp16(y, _reference(codes, scales, x.double()))


def test_token_result_does_not_depend_on_the_batch():
    codes, scales = _weights(384, 256)
    x = _acts(200, 256)
    full = dq.dq_dp4a(codes, scales, x)
    assert torch.equal(dq.dq_dp4a(codes, scales, x[37:110]), full[37:110])


def test_non_finite_activations_stay_non_finite():
    codes, scales = _weights(128, 128)
    x = _acts(64, 128)
    x[3, 5], x[7, 70] = float("inf"), float("nan")
    y = dq.dq_dp4a(codes, scales, x)
    assert not torch.isfinite(y[[3, 7]]).any()
    assert torch.isfinite(y[8:]).all()


def _apply(codes, scales, x, bias=None):
    layer = SimpleNamespace(weight=codes, dq_scales=scales)
    return dq.PascalGgufDenseLinearMethod("Q8_0", []).apply(layer, x, bias)


def _exact(codes, scales, x, bias=None):
    n, k = codes.shape
    ws = torch.empty(n * k, dtype=torch.float16, device=codes.device)
    return torch.nn.functional.linear(x, dq.dequant_rows(codes, scales, 0, n, ws), bias)


def test_apply_is_opt_in_and_bounded_by_min_m(monkeypatch):
    monkeypatch.delenv("PASCAL_GGUF_DENSE_SMALL_M", raising=False)
    codes, scales = _weights(512, 256)
    bias = _acts(1, 512, seed=5)[0]
    big = _acts(dq.DP4A_MIN_M, 256).reshape(2, -1, 256)  # leading dims are kept
    below = _acts(dq.DP4A_MIN_M - 1, 256)

    monkeypatch.delenv("PASCAL_GGUF_DENSE_DP4A", raising=False)
    assert torch.equal(
        _apply(codes, scales, big, bias), _exact(codes, scales, big, bias)
    )

    monkeypatch.setenv("PASCAL_GGUF_DENSE_DP4A", "1")
    expected = dq.dq_dp4a(codes, scales, big.reshape(-1, 256)) + bias
    got = _apply(codes, scales, big, bias)
    assert got.shape == (2, dq.DP4A_MIN_M // 2, 512)
    assert torch.equal(got.reshape(-1, 512), expected)
    assert not torch.equal(got, _exact(codes, scales, big, bias))
    assert torch.equal(_apply(codes, scales, below), _exact(codes, scales, below))


def test_never_used_while_capturing_a_cuda_graph(monkeypatch):
    monkeypatch.setenv("PASCAL_GGUF_DENSE_DP4A", "1")
    x = _acts(dq.DP4A_MIN_M, 64)
    assert dq.dp4a_wanted(32, x, x.shape[0])
    assert not dq.dp4a_wanted(16, x, x.shape[0])  # Q6_K groups: not supported
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wanted = dq.dp4a_wanted(32, x, x.shape[0])
        x.add_(0)
    assert not wanted
