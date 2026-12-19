# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused RMSNorm kernels following the Hugging Face "fp32 norm, cast at the end" recipe.

Models such as Muse Glimmer (and Gemma) compute ``x * rsqrt(mean(x^2) + eps)`` in
fp32, multiply by ``weight + offset`` and cast to the activation dtype once.  Written
with torch ops that is five or six kernels per norm; these kernels do one row per
program, keep the same roundings (one cast after the norm, and for the residual
variants one cast after the add), and fuse the neighbours:

* :func:`fp32_rms_norm`: ``cast(norm(x) * (w + offset))``, optionally scaled by a
  constant after a first cast (the query pre-scale).
* :func:`fp32_add_rms_norm`: ``h = residual + cast(norm(x) * (w + offset))``;
  :func:`fp32_add_rms_norm2` also returns the next norm of ``h``, in one pass.
* :func:`fp32_head_rms_norm_`: a weightless norm over each head of the q and k parts
  of a packed ``[tokens, q | k | v]`` projection, in place.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _norm_row(x, n, eps, w_ptr, offset, cols, mask, HAS_WEIGHT: tl.constexpr):
    """``x`` is the fp32 row; returns the normalized fp32 row (not yet cast)."""
    mean = tl.sum(x * x, axis=0) / n
    y = x * (1.0 / tl.sqrt(mean + eps))
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * (w + offset)
    return y


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_o,
    n,
    eps,
    offset,
    scale,
    HAS_WEIGHT: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    y = _norm_row(x, n, eps, w_ptr, offset, cols, mask, HAS_WEIGHT)
    y = y.to(out_ptr.dtype.element_ty)
    if HAS_SCALE:
        y = (y.to(tl.float32) * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_o + cols, y, mask=mask)


@triton.jit
def _add_rms_norm_kernel(
    x_ptr,
    w_ptr,
    res_ptr,
    h_ptr,
    w2_ptr,
    out2_ptr,
    stride,
    n,
    eps,
    offset,
    eps2,
    offset2,
    HAS_NEXT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    y = _norm_row(x, n, eps, w_ptr, offset, cols, mask, True)
    y = y.to(h_ptr.dtype.element_ty)
    res = tl.load(res_ptr + row * stride + cols, mask=mask, other=0.0)
    h = (res.to(tl.float32) + y.to(tl.float32)).to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + row * stride + cols, h, mask=mask)
    if HAS_NEXT:
        z = _norm_row(h.to(tl.float32), n, eps2, w2_ptr, offset2, cols, mask, True)
        tl.store(
            out2_ptr + row * stride + cols, z.to(out2_ptr.dtype.element_ty), mask=mask
        )


@triton.jit
def _head_rms_norm_kernel(
    qkv_ptr,
    stride,
    head_dim,
    num_q_heads,
    num_heads,
    eps,
    q_scale,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, BLOCK_D)
    hmask = heads < num_heads
    mask = hmask[:, None] & (dims[None, :] < head_dim)
    # q heads come first and k heads follow immediately: one run of heads.
    ptrs = qkv_ptr + token * stride + heads[:, None] * head_dim + dims[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x * x, axis=1) / head_dim
    y = (x * (1.0 / tl.sqrt(mean + eps))[:, None]).to(qkv_ptr.dtype.element_ty)
    scaled = (y.to(tl.float32) * q_scale).to(qkv_ptr.dtype.element_ty)
    y = tl.where((heads < num_q_heads)[:, None], scaled, y)
    tl.store(ptrs, y, mask=mask)


def _block(n: int) -> int:
    return triton.next_power_of_2(n)


def _warps(block: int) -> int:
    return 4 if block <= 2048 else 8


def _fp32_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    scale: float | None,
) -> torch.Tensor:
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    out = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
    if x2.shape[0] > 0:
        block = _block(n)
        _rms_norm_kernel[(x2.shape[0],)](
            x2,
            weight if weight is not None else x2,
            out,
            x2.stride(0),
            out.stride(0),
            n,
            eps,
            weight_offset,
            scale if scale is not None else 1.0,
            HAS_WEIGHT=weight is not None,
            HAS_SCALE=scale is not None,
            BLOCK=block,
            num_warps=_warps(block),
        )
    return out.reshape(x.shape)


def _fp32_rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    scale: float | None,
) -> torch.Tensor:
    return torch.empty_like(x)


def _add_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
    nxt: torch.Tensor | None,
    next_eps: float,
    next_off: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.shape[-1]
    x2 = x.reshape(-1, n).contiguous()
    r2 = residual.reshape(-1, n).contiguous()
    h = torch.empty_like(x2)
    out2 = torch.empty_like(x2) if nxt is not None else h
    if x2.shape[0] > 0:
        block = _block(n)
        _add_rms_norm_kernel[(x2.shape[0],)](
            x2,
            weight,
            r2,
            h,
            nxt if nxt is not None else weight,
            out2,
            n,
            n,
            eps,
            weight_offset,
            next_eps,
            next_off,
            HAS_NEXT=nxt is not None,
            BLOCK=block,
            num_warps=_warps(block),
        )
    return h.reshape(x.shape), out2.reshape(x.shape)


def _fp32_add_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
) -> torch.Tensor:
    return _add_rms_norm(x, weight, residual, eps, weight_offset, None, 0.0, 0.0)[0]


def _fp32_add_rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
) -> torch.Tensor:
    return torch.empty_like(x)


def _fp32_add_rms_norm2(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
    next_weight: torch.Tensor,
    next_eps: float,
    next_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _add_rms_norm(
        x, weight, residual, eps, weight_offset, next_weight, next_eps, next_offset
    )


def _fp32_add_rms_norm2_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
    next_weight: torch.Tensor,
    next_eps: float,
    next_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


def _fp32_head_rms_norm_(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> None:
    assert qkv.stride(-1) == 1
    num_heads = num_q_heads + num_kv_heads
    if qkv.shape[0] > 0:
        _head_rms_norm_kernel[(qkv.shape[0],)](
            qkv,
            qkv.stride(0),
            head_dim,
            num_q_heads,
            num_heads,
            eps,
            q_scale,
            BLOCK_H=_block(num_heads),
            BLOCK_D=_block(head_dim),
            num_warps=4,
        )


def _fp32_head_rms_norm_fake(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> None:
    return None


direct_register_custom_op(
    op_name="fp32_rms_norm",
    op_func=_fp32_rms_norm,
    fake_impl=_fp32_rms_norm_fake,
)
direct_register_custom_op(
    op_name="fp32_add_rms_norm",
    op_func=_fp32_add_rms_norm,
    fake_impl=_fp32_add_rms_norm_fake,
)
direct_register_custom_op(
    op_name="fp32_add_rms_norm2",
    op_func=_fp32_add_rms_norm2,
    fake_impl=_fp32_add_rms_norm2_fake,
)
direct_register_custom_op(
    op_name="fp32_head_rms_norm_",
    op_func=_fp32_head_rms_norm_,
    mutates_args=["qkv"],
    fake_impl=_fp32_head_rms_norm_fake,
)


def fp32_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    weight_offset: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """``cast(x * rsqrt(mean(x^2) + eps) * (weight + offset))`` with fp32 math.

    ``weight=None`` is the weightless norm.  With ``scale`` the cast result is
    multiplied by it and cast again.
    """
    return torch.ops.vllm.fp32_rms_norm(x, weight, eps, weight_offset, scale)


def fp32_add_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    """``residual + norm(x) * (weight + offset)``, the norm cast before the add."""
    return torch.ops.vllm.fp32_add_rms_norm(x, weight, residual, eps, weight_offset)


def fp32_add_rms_norm2(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    weight_offset: float,
    next_weight: torch.Tensor,
    next_eps: float,
    next_weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h = residual + norm(x)`` and the next norm of ``h``: ``(h, norm(h))``."""
    return torch.ops.vllm.fp32_add_rms_norm2(
        x,
        weight,
        residual,
        eps,
        weight_offset,
        next_weight,
        next_eps,
        next_weight_offset,
    )


def fp32_head_rms_norm_(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> None:
    """Weightless norm of every q and k head of ``qkv [tokens, q | k | v]``, in place.

    The q heads are then scaled by ``q_scale`` (after the first cast).
    """
    torch.ops.vllm.fp32_head_rms_norm_(
        qkv, num_q_heads, num_kv_heads, head_dim, eps, q_scale
    )
