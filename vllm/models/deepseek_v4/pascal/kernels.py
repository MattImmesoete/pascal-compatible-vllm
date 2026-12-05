# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels of the pre-Hopper DeepSeek-V4 style layers."""

import torch

from vllm.triton_utils import tl, triton

# Values of one row a program copies.
ROW_BLOCK = 1024


@triton.jit
def _write_rows_kernel(
    rows_ptr,
    slots_ptr,
    cache_ptr,
    width,
    per_block,
    rows_stride,
    block_stride,
    row_stride,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0)
    slot = tl.load(slots_ptr + index).to(tl.int64)
    if slot >= 0:
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < width
        values = tl.load(
            rows_ptr + index.to(tl.int64) * rows_stride + offs, mask=mask, other=0.0
        )
        row = (
            cache_ptr
            + (slot // per_block) * block_stride
            + (slot % per_block) * row_stride
        )
        tl.store(row + offs, values.to(cache_ptr.dtype.element_ty), mask=mask)


def write_rows(cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Store ``rows[i]`` at global row ``slots[i]``; negative slots are skipped.

    One kernel with a shape-only grid: no host read of ``slots``, so it can be
    recorded in a CUDA graph.

    Args:
        cache: ``[num_blocks, rows_per_block, D]``, unit stride in ``D``.
        slots: ``[N]``.
        rows: ``[>= N, D]``; converted to the cache's dtype.

    """
    num_rows, width = slots.shape[0], cache.shape[2]
    assert rows.shape[0] >= num_rows and rows.shape[1] == width, (rows.shape, width)
    if num_rows == 0:
        return
    if not cache.is_cuda:
        keep = slots >= 0
        kept = slots[keep].long()
        per_block = cache.shape[1]
        cache[kept // per_block, kept % per_block] = rows[:num_rows][keep].to(
            cache.dtype
        )
        return
    assert cache.stride(2) == 1
    if rows.stride(1) != 1:
        rows = rows.contiguous()
    if slots.stride(0) != 1:
        slots = slots.contiguous()
    _write_rows_kernel[(num_rows, triton.cdiv(width, ROW_BLOCK))](
        rows,
        slots,
        cache,
        width,
        cache.shape[1],
        rows.stride(0),
        cache.stride(0),
        cache.stride(1),
        BLOCK=ROW_BLOCK,
        num_warps=4,
    )
