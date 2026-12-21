# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PASCAL_GGUF_EXPERT_DP4A: the int8-activation expert GEMM for the K-quants (sm_61 only)."""

import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import mmvq_cuda, quants

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (6, 1)),
    reason="needs an sm_61 CUDA device",
)

BLOCK_BYTES = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
QTYPE = {"Q4_K": 9, "Q5_K": 10, "Q6_K": 11}
EXPERTS = 5


def _blocks(qtype, n, seed):
    """Random K-quant blocks: any bytes are valid codes and scales; d / dmin are set."""
    g = torch.Generator().manual_seed(seed)
    size = BLOCK_BYTES[qtype]
    raw = torch.randint(0, 256, (n, size), dtype=torch.uint8, generator=g)
    d = (torch.rand(n, 1, generator=g) * 2e-3 + 5e-4).half()
    if qtype == "Q6_K":
        raw[:, 208:] = d.view(torch.uint8)
    else:
        dmin = (torch.rand(n, 1, generator=g) * 2e-2).half()
        raw[:, 0:2], raw[:, 2:4] = d.view(torch.uint8), dmin.view(torch.uint8)
    return raw


def _experts(qtype, nrows, k, fused, seed=0):
    parts = 2 if fused else 1
    blocks = nrows * (k // 256)
    raw = _blocks(qtype, EXPERTS * parts * blocks, seed)
    weights = quants.dequantize(qtype, raw).reshape(EXPERTS, parts, nrows, k)
    stride = parts * blocks * BLOCK_BYTES[qtype]
    return raw.reshape(-1).cuda(), stride, stride // parts, weights.cuda().double()


def _rounded(x):
    """Round x to int8 per 32 values, as the kernel does."""
    v = x.reshape(x.shape[0], -1, 32)
    amax = v.abs().amax(-1, keepdim=True)
    q = (v * torch.where(amax > 0, torch.full_like(amax, 127.0) / amax, 0.0)).round()
    return (q.double() * (amax / 127.0).double()).reshape(x.shape)


def _dispatch(counts, tokens):
    g = torch.Generator().manual_seed(7)
    picks = [torch.randperm(tokens, generator=g)[:c].sort().values for c in counts]
    start = torch.tensor([0, *counts]).cumsum(0)
    return torch.cat(picks).int().cuda(), start.int().cuda()


def _reference(src, weights, idx, start, order, fused):
    out = []
    for e in range(EXPERTS):
        rows = src[idx[start[e] : start[e + 1]].long()]
        w = weights[order[e]]
        a = rows @ w[0].T
        out.append(a * torch.sigmoid(a) * (rows @ w[1].T) if fused else a)
    return torch.cat(out)


def _run(qtype, raw, stride, off_b, x, nrows, idx, start, fused, slots):
    ext = mmvq_cuda.load()
    y = torch.full((idx.numel(), nrows), float("nan"), device="cuda")
    ext.mmvq_f32_tiled(
        raw, QTYPE[qtype], stride, 0, off_b if fused else 0, fused, x, nrows,
        idx, start, y, mmvq_cuda._grid(x.device), slots, 0, 0.0, 0.0,
    )  # fmt: skip
    return y.double()


def _error(got, want):
    return ((got - want).abs().max() / want.abs().max()).item()


@pytest.mark.parametrize("qtype", ["Q4_K", "Q5_K", "Q6_K"])
@pytest.mark.parametrize("nrows,k,fused", [(64, 512, True), (96, 256, False)])
def test_matches_reference_on_rounded_activations(monkeypatch, qtype, nrows, k, fused):
    raw, stride, off_b, weights = _experts(qtype, nrows, k, fused)
    tokens = 300  # above every format's minimum call size
    torch.manual_seed(1)
    # group magnitudes spread over two decades: a shared scale would fail
    x = torch.randn(tokens, k) * torch.logspace(-1, 1, k // 32).repeat_interleave(32)
    x = x.cuda()
    x[3] = 0.0  # an all-zero token
    idx, start = _dispatch([0, 1, 33, 70, 12], tokens)
    slots = torch.tensor([4, 2, 0, 3, 1], dtype=torch.int32, device="cuda")
    order = slots.tolist()
    want = _reference(_rounded(x), weights, idx, start, order, fused)
    exact = _reference(x.double(), weights, idx, start, order, fused)

    monkeypatch.setenv("PASCAL_GGUF_EXPERT_DP4A", "1")
    got = _run(qtype, raw, stride, off_b, x, nrows, idx, start, fused, slots)
    assert torch.isfinite(got).all()
    assert _error(got, want) < 2e-6
    # it really is the int8-activation path, and its error is the rounding's
    assert 1e-4 < _error(got, exact) < 5e-2

    monkeypatch.delenv("PASCAL_GGUF_EXPERT_DP4A")
    off = _run(qtype, raw, stride, off_b, x, nrows, idx, start, fused, slots)
    assert _error(off, exact) < 2e-6


def test_small_calls_stay_fp32(monkeypatch):
    nrows, k, tokens = 64, 512, 32
    raw, stride, off_b, weights = _experts("Q4_K", nrows, k, False)
    x = torch.randn(tokens, k, device="cuda")
    idx, start = _dispatch([tokens] * EXPERTS, tokens)
    order = list(range(EXPERTS))
    exact = _reference(x.double(), weights, idx, start, order, False)
    monkeypatch.setenv("PASCAL_GGUF_EXPERT_DP4A", "1")
    got = _run("Q4_K", raw, stride, off_b, x, nrows, idx, start, False, None)
    assert _error(got, exact) < 2e-6


@pytest.mark.parametrize("qtype", sorted(mmvq_cuda.QTYPE_IDS))
@pytest.mark.parametrize("m", [1, 31, 32, 65])
def test_dense_compact_matches_rounded_reference(qtype, m):
    import numpy as np

    from .gguf_synth import random_blocks

    fmt = quants.FORMATS[qtype]
    n, k = 37, 3 * fmt.block_size
    raw = torch.from_numpy(random_blocks(np.random.default_rng(29), qtype, n * 3))
    weight = quants.dequantize(qtype, raw).reshape(n, k).double().cuda()
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(7)).half().cuda()
    x[-1, :32] = 0
    expected = _rounded(x.float()) @ weight.T
    result = mmvq_cuda.dense_dp4a(raw.view(n, -1).cuda(), qtype, x)
    torch.testing.assert_close(result.double(), expected, atol=1e-3, rtol=1e-4)


def test_dense_compact_rejects_wrong_row_length():
    raw = torch.zeros((7, 144), device="cuda", dtype=torch.uint8)
    x = torch.zeros((3, 256), device="cuda")
    with pytest.raises(RuntimeError, match="row length"):
        mmvq_cuda.dense_dp4a(raw, "Q5_K", x)
