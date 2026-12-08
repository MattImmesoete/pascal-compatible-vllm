# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PASCAL_GGUF_DECODE_DP4A: graph-safe int8-activation kernel for decode batches."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import dense_quant as dq

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (6, 1)),
    reason="needs an sm_61 CUDA device",
)

QTYPE = {32: "Q8_0", 16: "Q6_K"}
FLAGS = (
    "PASCAL_GGUF_DECODE_DP4A",
    "PASCAL_GGUF_DECODE_DP4A_FORCE",
    "PASCAL_GGUF_DENSE_DP4A",
    "PASCAL_GGUF_DENSE_SMALL_M",
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dq, "_SCRATCH", {})


def _weights(n, k, g=32, seed=0):
    r = torch.Generator().manual_seed(seed)
    hi = 128 if g == 32 else 32
    codes = torch.randint(-hi + 1, hi, (n, k), dtype=torch.int8, generator=r)
    scales = torch.rand(n, k // g, generator=r) * 2e-4 + 5e-5
    return codes.cuda(), (scales.half() if g == 32 else scales).cuda()


def _acts(m, k, seed=1):
    r = torch.Generator().manual_seed(seed)
    return torch.randn(m, k, generator=r).half().cuda()


def _round_q8(x):
    """The kernel's per-32 int8 rounding, with IEEE fp32 divisions via float64."""
    g = x.double().reshape(x.shape[0], -1, 32)
    amax = g.abs().amax(-1, keepdim=True)
    c127 = torch.full_like(amax, 127.0)
    s = (amax / c127).float().double()
    inv = torch.where(amax > 0, (c127 / amax).float(), 0.0)
    return (torch.round((g.float() * inv).double()) * s).reshape(x.shape)


def _reference(codes, scales, xd):
    n, k = codes.shape
    g = k // scales.shape[1]
    out = []
    for a in range(0, n, 2048):
        c = codes[a : a + 2048]
        w = (
            c.double().reshape(c.shape[0], -1, g)
            * scales[a : a + 2048].double()[..., None]
        )
        out.append(xd @ w.reshape(c.shape[0], k).T)
    return torch.cat(out, 1)


def _within_fp16(y, ref):
    """Whether y is ref up to the final fp16 rounding and fp32 accumulation."""
    bound = ref.abs() * 2.0**-11 + 2e-6 * ref.abs().max()
    return bool(((y.double() - ref).abs() <= bound).all())


def _apply(codes, scales, x, bias=None, names=()):
    layer = SimpleNamespace(weight=codes, dq_scales=scales)
    g = codes.shape[1] // scales.shape[1]
    return dq.PascalGgufDenseLinearMethod(QTYPE[g], list(names)).apply(layer, x, bias)


def _exact_fp16(codes, scales, x, bias=None):
    n, k = codes.shape
    ws = torch.empty(n * k, dtype=torch.float16, device=codes.device)
    return torch.nn.functional.linear(x, dq.dequant_rows(codes, scales, 0, n, ws), bias)


def _exact_small(codes, scales, x):
    n, k = codes.shape
    y = torch.empty(x.shape[0], n, dtype=torch.float16, device=x.device)
    return dq.dq_small(codes, scales, x, y, *dq.kernel_config(n, k, x.shape[0]))


@pytest.mark.parametrize("g", [32, 16])
def test_flag_off_keeps_todays_paths(g):
    codes, scales = _weights(512, 256, g)
    for m in (1, 8, 24):
        x = _acts(m, 256)
        assert torch.equal(_apply(codes, scales, x), _exact_small(codes, scales, x))
    for m in (25, 64, 70):
        x = _acts(m, 256)
        assert torch.equal(_apply(codes, scales, x), _exact_fp16(codes, scales, x))
    assert not dq._SCRATCH


@pytest.mark.parametrize("g", [32, 16])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (8, 12288, 2048),  # many rows: no split
        (16, 2048, 4096),  # split K
        (17, 1000, 2048),  # N not a multiple of the tile
        (33, 40, 96 * 4),  # fewer rows than a tile
        (64, 2048, 512),
        (200, 512, 2048),  # more tokens than the scratch holds
    ],
)
def test_matches_reference_on_rounded_activations(g, m, n, k):
    codes, scales = _weights(n, k, g)
    x = _acts(m, k)
    x[m // 2] = 0  # all-zero token
    x[0, 32:64] = 0  # all-zero group
    y = dq.dq_decode(codes, scales, x)
    assert torch.isfinite(y).all()
    assert (y[m // 2] == 0).all()
    assert _within_fp16(y, _reference(codes, scales, _round_q8(x)))
    # the bound is tight enough to see the activation rounding itself
    assert not _within_fp16(y, _reference(codes, scales, x.double()))


def test_strided_input_and_non_finite_values():
    codes, scales = _weights(300, 256)
    wide = _acts(20, 512)
    x = wide[:, :256]  # row stride 512
    assert torch.equal(
        dq.dq_decode(codes, scales, x), dq.dq_decode(codes, scales, x.clone())
    )
    x = x.clone()
    x[3, 5], x[7, 70] = float("inf"), float("nan")
    y = dq.dq_decode(codes, scales, x)
    assert not torch.isfinite(y[[3, 7]]).any()
    assert torch.isfinite(y[8:]).all()


@pytest.mark.parametrize("g", [32, 16])
@pytest.mark.parametrize(
    "n,k", [(12288, 2048), (2048, 4096), (1024, 2048), (260, 8192), (2048, 512)]
)
def test_token_result_does_not_depend_on_the_batch(g, n, k):
    codes, scales = _weights(n, k, g)
    x = _acts(96, k)
    full = dq.dq_decode(codes, scales, x)
    for a, b in ((0, 1), (3, 11), (5, 22), (20, 53), (30, 94)):
        assert torch.equal(dq.dq_decode(codes, scales, x[a:b].clone()), full[a:b])


def test_split_depends_on_the_shape_only():
    for n, k in ((12288, 2048), (2048, 4096), (1024, 2048), (248320, 2048)):
        assert len({dq.decode_config(n, k, m)[1] for m in (1, 8, 17, 64, 512)}) == 1
    for n, k in ((64, 2048), (1024, 2048), (2048, 4096), (8192, 8192)):
        ks = dq.decode_config(n, k, 8)[1]
        assert ks == 1 or ks * n <= 8192  # what the partial-sum scratch holds


def test_which_calls_take_the_decode_kernel(monkeypatch):
    codes, scales = _weights(512, 256)
    bias = _acts(1, 512, seed=5)[0]
    monkeypatch.setenv("PASCAL_GGUF_DECODE_DP4A", "1")
    for m in (1, 7):
        x = _acts(m, 256)
        assert torch.equal(_apply(codes, scales, x), _exact_small(codes, scales, x))
    for m in (dq.DECODE_DP4A_MIN_M, 25, dq.DECODE_DP4A_MAX_M):
        x = _acts(m, 256)
        got = _apply(codes, scales, x, bias)
        assert torch.equal(got, dq.dq_decode(codes, scales, x) + bias)
        assert not torch.equal(got, _exact_fp16(codes, scales, x, bias))
    # an eager call above the bound is a prefill chunk: exact without the
    # prefill flag, the prefill GEMM with it (also at M = 64)
    big = _acts(dq.DECODE_DP4A_MAX_M + 1, 256)
    assert torch.equal(_apply(codes, scales, big), _exact_fp16(codes, scales, big))
    monkeypatch.setenv("PASCAL_GGUF_DENSE_DP4A", "1")
    for m in (dq.DP4A_MIN_M, 100):
        x = _acts(m, 256)
        assert not dq.decode_dp4a_wanted(32, x, m)
        assert torch.equal(_apply(codes, scales, x), dq.dq_dp4a(codes, scales, x))
    assert dq.decode_dp4a_wanted(32, _acts(63, 256), 63)
    assert dq.decode_dp4a_wanted(16, _acts(64, 256), 64)  # no prefill GEMM for Q6_K


def test_force_sends_every_call_to_the_decode_kernel(monkeypatch):
    codes, scales = _weights(512, 256)
    monkeypatch.setenv("PASCAL_GGUF_DECODE_DP4A_FORCE", "1")
    monkeypatch.setenv("PASCAL_GGUF_DENSE_DP4A", "1")
    for m in (1, 7, 600):
        x = _acts(m, 256).reshape(1, m, 256)  # leading dimensions are kept
        got = _apply(codes, scales, x)
        assert got.shape == (1, m, 512)
        assert torch.equal(got[0], dq.dq_decode(codes, scales, x[0]))


def test_scratch_is_prepared_while_loading_and_shared_experts_have_their_own(
    monkeypatch,
):
    monkeypatch.setenv("PASCAL_GGUF_DECODE_DP4A", "1")
    for names, pool in (
        (["blk.0.ssm_out.weight"], "main"),
        (["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"], "shexp"),
    ):
        method = dq.PascalGgufDenseLinearMethod("Q8_0", names)
        assert method.pool == pool
        codes, scales = _weights(64, 256)
        packed = dq.pack_rows(codes, scales)
        layer = torch.nn.Module()
        layer.register_parameter("weight", torch.nn.Parameter(packed, False))
        layer.dq_k = 256
        method.process_weights_after_loading(layer)
        assert (torch.cuda.current_device(), pool) in dq._SCRATCH
    a, b = dq._SCRATCH.values()
    assert a[0].data_ptr() != b[0].data_ptr()


@pytest.mark.parametrize("m", [8, 32, 96])
def test_capture_and_replay_equal_eager(monkeypatch, m):
    monkeypatch.setenv("PASCAL_GGUF_DECODE_DP4A", "1")
    monkeypatch.setenv("PASCAL_GGUF_DENSE_DP4A", "1")  # refuses graphs
    shapes = [(1024, 2048, 32), (2048, 512, 32), (4096, 2048, 16)]
    layers = [_weights(n, k, g) for n, k, g in shapes]
    xs = [_acts(m, k, seed=i) for i, (_, k, _) in enumerate(shapes)]
    for _, k, _ in shapes:
        dq.prepare_decode_scratch(xs[0].device, k, "main")
    for (c, s), x in zip(layers, xs):
        _apply(c, s, x)  # build and warm up
    held = [t.data_ptr() for t in dq._SCRATCH[xs[0].device.index, "main"]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = [_apply(c, s, x) for (c, s), x in zip(layers, xs)]
    assert held == [t.data_ptr() for t in dq._SCRATCH[xs[0].device.index, "main"]]
    for i, x in enumerate(xs):
        x.copy_(_acts(m, x.shape[1], seed=50 + i))
    graph.replay()
    torch.cuda.synchronize()
    for (c, s), x, y in zip(layers, xs, out):
        # every captured call is a decode step, whatever its size
        assert torch.equal(y, dq.dq_decode(c, s, x))


def test_no_scratch_is_allocated_inside_a_capture():
    graph = torch.cuda.CUDAGraph()
    x = _acts(1, 64)
    refused = pytest.raises(RuntimeError, match="before the CUDA graph capture")
    with refused, torch.cuda.graph(graph):
        x.add_(0)
        dq.prepare_decode_scratch(x.device, 64, "main")
