# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the affine W4 linear kernels (K-packed 4-bit, fractional zero point)."""

import pytest
import torch

from vllm.model_executor.kernels.linear.affine_w4 import (
    AffineW4LayerConfig,
    dequantize_affine_w4,
    unpack_codes,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="affine W4 kernels need a CUDA device"
)

DEVICE = "cuda"


def _capability() -> int:
    cap = current_platform.get_device_capability()
    return cap.to_int() if cap is not None else 0


needs_dp4a = pytest.mark.skipif(
    not 61 <= _capability() < 80,
    reason="the DP4A W4A8 kernel targets compute capability 6.1 up to 8.0",
)


def make_weights(n: int, k: int, group: int, seed: int = 0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=gen)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(DEVICE)
    ng = k // group
    scale = (torch.rand(n, ng, generator=gen) * 0.02 + 0.001).half().to(DEVICE)
    offset = (torch.randn(n, ng, generator=gen) * 4.0 - 8.0).half().to(DEVICE)
    return packed, scale, offset


def reference_quant_act(x: torch.Tensor):
    """Per-token symmetric int8: scale = fp16(max(amax / 127, 2^-24)), rtne."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1) / 127.0).clamp_min(2.0**-24).half().float()
    q = torch.round(xf / scale[:, None]).clamp(-127, 127)
    return q.to(torch.int32), scale


def reference_w4a8(x, packed, scale, offset, group):
    """Float64 evaluation of the W4A8 recipe the kernel implements."""
    q, sa = reference_quant_act(x)
    w = dequantize_affine_w4(packed, scale, offset, torch.float64)
    return (q.double() @ w.T) * sa.double()[:, None]


def test_unpack_roundtrip():
    packed, _, _ = make_weights(8, 128, 32)
    codes = unpack_codes(packed)
    assert codes.shape == (8, 128)
    assert torch.equal(codes[:, 0::2], packed & 0x0F)
    assert torch.equal(codes[:, 1::2], packed >> 4)


def test_dequantize_matches_checkpoint_formula():
    # (q + offset) * scale per group, evaluated in fp32.
    packed, scale, offset = make_weights(4, 512, 256)
    w = dequantize_affine_w4(packed, scale, offset)
    q = unpack_codes(packed).float().view(4, 2, 256)
    expected = ((q + offset.float()[..., None]) * scale.float()[..., None]).view(4, 512)
    assert torch.equal(w, expected)


@needs_dp4a
@pytest.mark.parametrize("m", [1, 4, 17, 130])
@pytest.mark.parametrize("k", [256, 1536])
@pytest.mark.parametrize("group", [32, 64, 256])
def test_quant_act_matches_reference(m, k, group):
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import _load_ext

    x = (torch.randn(m, k, device=DEVICE) * 3).half()
    x[0, 5] = 40.0  # an outlier
    q, scale, sums = _load_ext().quant_act(x, group)
    q_ref, scale_ref = reference_quant_act(x)
    assert torch.equal(scale, scale_ref)
    # The kernel permutes each block of 8 columns to [0 2 4 6 1 3 5 7].
    perm = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=DEVICE)
    q_perm = q_ref.view(m, k // 8, 8)[..., perm].reshape(m, k)
    assert torch.equal(q.int(), q_perm)
    assert torch.equal(sums, q_ref.view(m, k // group, group).sum(-1).int())


@needs_dp4a
@pytest.mark.parametrize("group", [32, 64, 128, 256])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 12, 16, 17, 32, 33, 100])
@pytest.mark.parametrize("n,k", [(96, 512), (200, 1024), (32, 256)])
def test_w4a8_gemm_matches_reference(m, n, k, group):
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import (
        _load_ext,
        pack_weights,
    )

    packed, scale, offset = make_weights(n, k, group, seed=m + n)
    x = (torch.randn(m, k, device=DEVICE) * 2).half()
    ext = _load_ext()
    q, sa, sums = ext.quant_act(x, group)
    wt, sot = pack_weights(packed, scale, offset)
    out = ext.w4a8_gemm(q, sa, sums, wt, sot, n, group)
    ref = reference_w4a8(x, packed, scale, offset, group)
    torch.testing.assert_close(
        out.double(), ref, rtol=2e-3, atol=2e-3 * ref.abs().max()
    )


@pytest.mark.parametrize("group", [64, 256])
@pytest.mark.parametrize("m", [1, 7, 40])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_w4a16_matches_dequantized_matmul(m, group, dtype):
    from vllm.model_executor.kernels.linear.affine_w4.triton_w4a16 import (
        _affine_w4a16_linear,
    )

    if dtype == torch.bfloat16 and _capability() < 80:
        pytest.skip("bfloat16 needs compute capability 8.0")
    n, k = 160, 1024
    packed, scale, offset = make_weights(n, k, group, seed=m)
    x = torch.randn(m, k, device=DEVICE).to(dtype)
    out = _affine_w4a16_linear(x, packed, scale, offset, group)
    ref = x.double() @ dequantize_affine_w4(packed, scale, offset, torch.float64).T
    torch.testing.assert_close(
        out.double(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max()
    )


def test_kernel_selection(monkeypatch):
    from vllm import envs
    from vllm.model_executor.kernels.linear.affine_w4 import choose_affine_w4_kernel
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import (
        PascalDP4AW4A8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.affine_w4.pascal_fma import (
        PascalFmaW4A16LinearKernel,
    )
    from vllm.model_executor.kernels.linear.affine_w4.triton_w4a16 import (
        TritonW4A16AffineLinearKernel,
    )

    weight_only = AffineW4LayerConfig(1024, 512, 256, torch.float16, False)
    int8 = AffineW4LayerConfig(1024, 512, 256, torch.float16, True)
    pascal = 61 <= _capability() < 70
    if pascal:
        assert choose_affine_w4_kernel(weight_only) is PascalFmaW4A16LinearKernel
        assert choose_affine_w4_kernel(int8) is PascalDP4AW4A8LinearKernel
    else:
        assert choose_affine_w4_kernel(weight_only) is TritonW4A16AffineLinearKernel

    # Disabling a kernel by name moves selection to the next candidate.
    monkeypatch.setattr(
        envs,
        "VLLM_DISABLED_KERNELS",
        ["PascalDP4AW4A8LinearKernel", "PascalFmaW4A16LinearKernel"],
    )
    assert choose_affine_w4_kernel(int8) is TritonW4A16AffineLinearKernel
    assert choose_affine_w4_kernel(weight_only) is TritonW4A16AffineLinearKernel


needs_fma = pytest.mark.skipif(
    not 61 <= _capability() < 70,
    reason="the fp32-FMA W4A16 kernel targets compute capability 6.1 up to 7.0",
)


@needs_fma
@pytest.mark.parametrize("group", [32, 64, 128, 256])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 9, 17, 32, 33, 70])
@pytest.mark.parametrize("n,k", [(96, 512), (200, 1024)])
def test_fma_w4a16_matches_dequantized_matmul(m, n, k, group):
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import pack_weights
    from vllm.model_executor.kernels.linear.affine_w4.pascal_fma import (
        _w4a16_fma_linear,
    )

    packed, scale, offset = make_weights(n, k, group, seed=m + n)
    wt, sot = pack_weights(packed, scale, offset)
    x = torch.randn(m, k, device=DEVICE).half()
    out = _w4a16_fma_linear(x, wt, sot, n, group)
    ref = x.double() @ dequantize_affine_w4(packed, scale, offset, torch.float64).T
    torch.testing.assert_close(
        out.double(), ref, rtol=2e-3, atol=2e-3 * ref.abs().max()
    )


@needs_dp4a
@pytest.mark.parametrize("n", [96, 200])
def test_dequantize_tiled_roundtrip(n):
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import pack_weights
    from vllm.model_executor.kernels.linear.affine_w4.pascal_fma import (
        dequantize_tiled,
    )

    packed, scale, offset = make_weights(n, 512, 128)
    wt, sot = pack_weights(packed, scale, offset)
    expected = dequantize_affine_w4(packed, scale, offset)
    assert torch.equal(dequantize_tiled(wt, sot, n, 0, n), expected)
    assert torch.equal(dequantize_tiled(wt, sot, n, 32, n), expected[32:])


@needs_dp4a
def test_w4a8_offset_scale_storage():
    """Vector loads must also work with a misaligned, contiguous view."""
    from vllm.model_executor.kernels.linear.affine_w4.pascal_dp4a import (
        _load_ext,
        pack_weights,
    )

    m, n, k, group = 65, 131, 768, 256
    ext = _load_ext()
    wt, sot = pack_weights(*make_weights(n, k, group, seed=3))
    shifted = sot.new_empty(sot.numel() + 1)[1:].view_as(sot)
    shifted.copy_(sot)
    x = torch.randn(m, k, device=DEVICE, dtype=torch.half)
    args = ext.quant_act(x, group)
    expected = ext.w4a8_gemm(*args, wt, sot, n, group)
    actual = ext.w4a8_gemm(*args, wt, shifted, n, group)
    assert torch.equal(expected, actual)
