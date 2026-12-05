# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cache row writer of the pre-Hopper DeepSeek-V4 layers.

GPU tests: set ``PASCAL_GGUF_GPU_TESTS=1``.
"""

import os

import pytest
import torch

from vllm.models.deepseek_v4.pascal.kernels import write_rows

pytestmark = pytest.mark.skipif(
    os.environ.get("PASCAL_GGUF_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU test; set PASCAL_GGUF_GPU_TESTS=1",
)


def _case(num_rows: int, width: int, dtype: torch.dtype, row_dtype: torch.dtype):
    gen = torch.Generator("cuda").manual_seed(num_rows + width)
    blocks, per_block = 40, 16
    # Strided as the paged caches are: [blocks, layers, rows, width].
    storage = torch.full((blocks, 2, per_block, width), 7.0, device="cuda", dtype=dtype)
    cache = storage[:, 1]
    rows = torch.randn(num_rows + 3, width, generator=gen, device="cuda")
    rows = rows.to(row_dtype)
    slots = torch.randperm(blocks * per_block, generator=gen, device="cuda")
    slots = slots[:num_rows].to(torch.int32)
    slots[1::3] = -1  # padding tokens store nothing
    return storage, cache, slots, rows


@pytest.mark.parametrize("width", [512, 704, 1024, 1536])
@pytest.mark.parametrize("num_rows", [1, 2, 65, 600])
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
    ids=["fp16", "fp32-to-fp16", "fp32", "bf16"],
)
def test_matches_indexed_assignment(num_rows, width, dtypes):
    cache_dtype, row_dtype = dtypes
    storage, cache, slots, rows = _case(num_rows, width, cache_dtype, row_dtype)
    want = storage.clone()
    keep = slots >= 0
    kept = slots[keep].long()
    want[kept // 16, 1, kept % 16] = rows[:num_rows][keep].to(cache_dtype)
    write_rows(cache, slots, rows)
    # Every other row, and the other layer, keep their old values.
    assert torch.equal(storage, want)


def test_no_rows():
    storage, cache, slots, rows = _case(4, 512, torch.float16, torch.float16)
    before = storage.clone()
    write_rows(cache, slots[:0], rows)
    assert torch.equal(storage, before)
