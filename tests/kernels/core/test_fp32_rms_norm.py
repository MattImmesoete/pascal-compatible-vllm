# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused fp32 RMSNorm kernels against the torch-op recipe they replace."""

import pytest
import torch

from vllm.model_executor.layers.fp32_rms_norm import (
    fp32_add_rms_norm,
    fp32_add_rms_norm2,
    fp32_head_rms_norm_,
    fp32_rms_norm,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs a CUDA device"
)

DTYPES = [torch.float16]
if current_platform.is_cuda() and current_platform.has_device_capability(80):
    DTYPES.append(torch.bfloat16)


def ref_norm(x, weight, eps, offset):
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        out = out * (weight.float() + offset)
    return out.type_as(x)


def close(a, b):
    # Same recipe, different reduction order: at most one unit in the last place.
    torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)
    assert (a != b).float().mean() < 0.01


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [1, 3, 64])
@pytest.mark.parametrize("n", [128, 6656])
@pytest.mark.parametrize("weighted", [True, False])
def test_rms_norm(dtype, rows, n, weighted):
    torch.manual_seed(0)
    x = (torch.randn(rows, n, device="cuda") * 3).to(dtype)
    w = torch.randn(n, device="cuda").to(torch.float32) * 0.1 if weighted else None
    close(
        fp32_rms_norm(x, w, 1e-5, 1.0),
        ref_norm(x, w, 1e-5, 1.0),
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_norm_scale_is_applied_after_the_first_cast(dtype):
    x = torch.randn(5, 128, device="cuda").to(dtype)
    expected = ref_norm(x, None, 1e-5, 0.0) * 3.87
    close(fp32_rms_norm(x, None, 1e-5, 0.0, 3.87), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [1, 7])
@pytest.mark.parametrize("with_next", [True, False])
def test_add_rms_norm(dtype, rows, with_next):
    torch.manual_seed(1)
    n = 6656
    x = (torch.randn(rows, n, device="cuda") * 2).to(dtype)
    res = torch.randn(rows, n, device="cuda").to(dtype)
    w = torch.randn(n, device="cuda").float() * 0.1
    w2 = torch.randn(n, device="cuda").float() * 0.1
    h_ref = res + ref_norm(x, w, 1e-8, 1.0)
    if with_next:
        h, nxt = fp32_add_rms_norm2(x, w, res, 1e-8, 1.0, w2, 1e-5, 1.0)
        close(nxt, ref_norm(h, w2, 1e-5, 1.0))
    else:
        h = fp32_add_rms_norm(x, w, res, 1e-8, 1.0)
    close(h, h_ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens", [1, 5, 33])
def test_head_rms_norm_in_place(dtype, tokens):
    torch.manual_seed(2)
    nq, nk, hd = 32, 2, 128
    qkv = (torch.randn(tokens, (nq + 2 * nk) * hd, device="cuda") * 2).to(dtype)
    ref = qkv.clone()
    q = ref_norm(ref[:, : nq * hd].reshape(-1, hd), None, 1e-5, 0.0)
    q = (q * 3.87).reshape(tokens, nq * hd)
    k = ref_norm(ref[:, nq * hd : (nq + nk) * hd].reshape(-1, hd), None, 1e-5, 0.0)
    k = k.reshape(tokens, nk * hd)
    fp32_head_rms_norm_(qkv, nq, nk, hd, 1e-5, 3.87)
    close(qkv[:, : nq * hd], q)
    close(qkv[:, nq * hd : (nq + nk) * hd], k)
    assert torch.equal(qkv[:, (nq + nk) * hd :], ref[:, (nq + nk) * hd :])
