# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels of the ERNIE 5.5 hyper-connections.

Plain fp32 arithmetic and no instruction above compute capability 6.1, so one
source serves every NVIDIA generation. The results of one token never depend on
the other tokens of the call: the projection is split in fixed blocks of the
hidden dimension that are added in block order.

:mod:`.ops` holds the torch versions these are tested against.
"""

import torch

from vllm.model_executor.kernels.mhc.triton import _hc_head_reduce_store_kernel
from vllm.triton_utils import tl, tldevice, triton

# Hidden values (over all streams) and tokens one program projects. The two tiles
# fit the 48 KB of shared memory of compute capability 6.1.
PROJ_BLOCK_K = 256
PROJ_BLOCK_M = 8


@triton.jit
def _mhc_proj_kernel(
    x_ptr,
    fn_ptr,
    out_ptr,
    num_tokens,
    k,
    x_stride_t,
    M: tl.constexpr,  # mixes per token
    M_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``out[s, t, :M] = x[t, block s] . fn[:, block s]^T``, ``out[s, t, M]`` the
    block's sum of squares.
    """
    pid_m = tl.program_id(0)
    split = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = split * BLOCK_K + tl.arange(0, BLOCK_K)
    mixes = tl.arange(0, M_PAD)
    row_mask = rows < num_tokens
    col_mask = cols < k
    x = tl.load(
        x_ptr + rows[:, None].to(tl.int64) * x_stride_t + cols[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    fn = tl.load(
        fn_ptr + mixes[None, :] * k + cols[:, None],
        mask=(mixes[None, :] < M) & col_mask[:, None],
        other=0.0,
    )
    # IEEE fp32: Ampere and later would otherwise multiply in TF32.
    part = tl.dot(x, fn, input_precision="ieee")
    base = out_ptr + (split * num_tokens + rows).to(tl.int64) * (M + 1)
    tl.store(
        base[:, None] + mixes[None, :],
        part,
        mask=row_mask[:, None] & (mixes[None, :] < M),
    )
    tl.store(base + M, tl.sum(x * x, 1), mask=row_mask)


@triton.jit
def _sigmoid(x):
    return tldevice.div_rn(1.0, 1.0 + tldevice.exp(-x))


@triton.jit
def _mhc_gates_kernel(
    part_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    num_tokens,
    k,
    eps,
    NUM_SPLITS: tl.constexpr,
    S: tl.constexpr,  # streams
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    S_PAD: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Adds the split projections of one token and turns them into its gates."""
    token = tl.program_id(0)
    mixes = tl.arange(0, M_PAD)
    mix_mask = mixes < M
    total = tl.zeros((M_PAD,), dtype=tl.float32)
    squares = 0.0
    for split in range(NUM_SPLITS):
        base = part_ptr + (split * num_tokens + token).to(tl.int64) * (M + 1)
        total += tl.load(base + mixes, mask=mix_mask, other=0.0)
        squares += tl.load(base + M)
    # ERNIE: 1 / (rms + eps), not rsqrt(mean square + eps).
    inv_rms = tldevice.div_rn(1.0, tl.sqrt(squares / k) + eps)
    total = total * inv_rms

    streams = tl.arange(0, S_PAD)
    mask = streams < S
    pre_logit = tl.zeros((S_PAD,), dtype=tl.float32)
    post_logit = tl.zeros((S_PAD,), dtype=tl.float32)
    for s in tl.static_range(S):
        pre_logit += tl.where(
            streams == s, tl.sum(tl.where(mixes == s, total, 0.0), 0), 0.0
        )
        post_logit += tl.where(
            streams == s, tl.sum(tl.where(mixes == S + s, total, 0.0), 0), 0.0
        )
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    pre = _sigmoid(pre_logit * s0 + tl.load(base_ptr + streams, mask=mask, other=0.0))
    post = 2.0 * _sigmoid(
        post_logit * s1 + tl.load(base_ptr + S + streams, mask=mask, other=0.0)
    )
    tl.store(pre_ptr + token * S + streams, pre + eps, mask=mask)
    tl.store(post_ptr + token * S + streams, post, mask=mask)

    # comb[src, dst]: softmax over dst, then alternating normalizations.
    rows = streams[:, None]
    cols = tl.arange(0, S_PAD)[None, :]
    cell = (rows < S) & (cols < S)
    comb = tl.zeros((S_PAD, S_PAD), dtype=tl.float32)
    for i in tl.static_range(S * S):
        value = tl.sum(tl.where(mixes == 2 * S + i, total, 0.0), 0)
        comb = tl.where((rows == i // S) & (cols == i % S), value, comb)
    comb = comb * s2 + tl.load(base_ptr + 2 * S + rows * S + cols, mask=cell, other=0.0)
    comb = tl.where(cell, comb, float("-inf"))
    top = tl.max(comb, 1)
    comb = tl.where(cell, tldevice.exp(comb - tl.where(cell, top[:, None], 0.0)), 0.0)
    row_sum = tl.sum(comb, 1)
    row_sum = tl.where(streams < S, row_sum, 1.0)
    comb = tl.where(cell, tldevice.div_rn(comb, row_sum[:, None]) + eps, 0.0)
    col_sum = tl.sum(comb, 0)
    comb = tldevice.div_rn(comb, col_sum[None, :] + eps)
    for _ in tl.static_range(ITERS - 1):
        row_sum = tl.sum(comb, 1)
        comb = tldevice.div_rn(comb, row_sum[:, None] + eps)
        col_sum = tl.sum(comb, 0)
        comb = tldevice.div_rn(comb, col_sum[None, :] + eps)
    tl.store(comb_ptr + token * S * S + rows * S + cols, comb, mask=cell)


@triton.jit
def _mhc_post_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    hidden,
    x_stride_t,
    r_stride_t,
    r_stride_s,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``out[t, d] = post[t, d] * x[t] + sum_s comb[t, s, d] * residual[t, s]``."""
    token = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    dst = tl.arange(0, S_PAD)
    dmask = dst < S
    acc = tl.zeros((S_PAD, BLOCK_H), dtype=tl.float32)
    for s in tl.static_range(S):
        weight = tl.load(comb_ptr + token * S * S + s * S + dst, mask=dmask, other=0.0)
        residual = tl.load(
            residual_ptr + token * r_stride_t + s * r_stride_s + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight[:, None] * residual[None, :]
    x = tl.load(x_ptr + token * x_stride_t + offs, mask=mask, other=0.0).to(tl.float32)
    post = tl.load(post_ptr + token * S + dst, mask=dmask, other=0.0)
    acc += post[:, None] * x[None, :]
    tl.store(
        out_ptr + (token * S + dst[:, None]) * hidden + offs[None, :],
        acc,
        mask=dmask[:, None] & mask[None, :],
    )


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel version of :func:`.ops.mhc_pre`; contiguous ``residual``."""
    num_tokens, streams, hidden = residual.shape
    k = streams * hidden
    num_mixes = (2 + streams) * streams
    assert fn.shape == (num_mixes, k) and fn.is_contiguous()
    device = residual.device
    pre = torch.empty(num_tokens, streams, dtype=torch.float32, device=device)
    post = torch.empty_like(pre)
    comb = torch.empty(num_tokens, streams, streams, dtype=torch.float32, device=device)
    layer_input = torch.empty(num_tokens, hidden, dtype=residual.dtype, device=device)
    if num_tokens == 0:
        return layer_input, post, comb
    flat = residual.reshape(num_tokens, k)
    splits = triton.cdiv(k, PROJ_BLOCK_K)
    part = torch.empty(
        splits, num_tokens, num_mixes + 1, dtype=torch.float32, device=device
    )
    _mhc_proj_kernel[(triton.cdiv(num_tokens, PROJ_BLOCK_M), splits)](
        flat,
        fn,
        part,
        num_tokens,
        k,
        flat.stride(0),
        M=num_mixes,
        M_PAD=triton.next_power_of_2(num_mixes),
        BLOCK_M=PROJ_BLOCK_M,
        BLOCK_K=PROJ_BLOCK_K,
        num_warps=4,
        num_stages=1,
    )
    _mhc_gates_kernel[(num_tokens,)](
        part,
        scale,
        base,
        pre,
        post,
        comb,
        num_tokens,
        k,
        eps,
        NUM_SPLITS=splits,
        S=streams,
        M=num_mixes,
        M_PAD=triton.next_power_of_2(num_mixes),
        S_PAD=triton.next_power_of_2(streams),
        ITERS=sinkhorn_iters,
        num_warps=1,
        # Each operation rounds like the torch version's.
        enable_fp_fusion=False,
    )
    block_h = 1024
    _hc_head_reduce_store_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        pre,
        residual,
        layer_input,
        hidden,
        streams,
        pre.stride(0),
        pre.stride(1),
        residual.stride(0),
        residual.stride(1),
        residual.stride(2),
        layer_input.stride(0),
        layer_input.stride(1),
        BLOCK_H=block_h,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return layer_input, post, comb


def mhc_post(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """Kernel version of :func:`.ops.mhc_post`."""
    num_tokens, streams, hidden = residual.shape
    assert post.is_contiguous() and comb.is_contiguous() and x.stride(-1) == 1
    out = torch.empty_like(residual, memory_format=torch.contiguous_format)
    if num_tokens == 0:
        return out
    block_h = 512
    _mhc_post_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        x,
        residual,
        post,
        comb,
        out,
        hidden,
        x.stride(0),
        residual.stride(0),
        residual.stride(1),
        S=streams,
        S_PAD=triton.next_power_of_2(streams),
        BLOCK_H=block_h,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
