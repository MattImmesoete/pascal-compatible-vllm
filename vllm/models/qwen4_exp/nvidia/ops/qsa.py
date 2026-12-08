# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA sparse attention and cache updates."""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.pascal_capability import require_pascal_for_opt_in

# Reduction temporaries on top of the staged K/V tiles. Upper bound of what has
# been measured for this kernel: 4096 B on sm_61, 2304-2560 B on sm_86, at
# HEAD_DIM=256 fp16. Over-estimating only ever declines a tile that would have
# fit. Setting this to 0 would predict 65536 B at BLOCK_N=64 and so admit that
# tile on a device with 69631 B, which the measured 69632 B says it cannot launch.
_SPLITK_SMEM_RESIDUAL = 4096
# Smallest K dimension fp16 tl.dot accepts, and so the floor of the search.
_SPLITK_MIN_BLOCK_N = 16
# Assumed ceiling when a device's real limit cannot be determined. Fail-closed
# without collapsing the tile to the floor: it admits BLOCK_N=32 (36864 B) and
# declines 64, matching every device this kernel is known to run on.
_SPLITK_SMALLEST_KNOWN_LIMIT = 49152
# Pascal prefill dispatch. Every GPU other than sm_61 runs the shipping Triton kernel
# and its GB300 config table unchanged.
#   PASCAL_QSA_PREFILL_KERNEL unset / =auto  (default since D3-8) chosen per call from
#       the executing device: `simt` on compute capability (6, 1) for the geometry that
# kernel supports (fp16, head_dim 256, group size 12 or 8), `triton` everywhere else,
#       so a mixed P40 + 3090 pipeline uses each where it applies. On the P40 SIMT is
#       ~37x faster than the shipping config; error vs a float64 oracle below the
#       shipping kernel's on 16/16 real serve captures; held-out non-inferiority vs a
#       benign reorder control passed with free and with pinned MoE routing
#       (D3-8 study; the D3-7 drift gate it failed also
#       fails that benign control).
#   PASCAL_QSA_PREFILL_KERNEL=triton      the shipping Triton kernel on every device
#   PASCAL_QSA_PREFILL_KERNEL=triton_p40  shipping Triton kernel with the launch
#       config measured fastest on sm_61 (BLOCK_N=16, 4 warps, 1 split)
#   PASCAL_QSA_PREFILL_KERNEL=simt        fp32 SIMT CUDA kernel (qsa_pascal.cu)
# Only batches with `use_prefill_config` and at least PASCAL_QSA_SIMT_MIN_ROWS rows
# are redirected (default 12: below that the shipping split-K path measured equal
# or faster on a P40): decode and tiny batches keep it. Requesting an unsupported
# shape under `simt` raises; there is no silent fallback.
_PREFILL_KERNEL_ENV = "PASCAL_QSA_PREFILL_KERNEL"
_PREFILL_MIN_ROWS_ENV = "PASCAL_QSA_SIMT_MIN_ROWS"
_PREFILL_MODES = ("triton", "triton_p40", "simt")
_SM61_DEVICE_CACHE: dict[int, bool] = {}


def _auto_prefill_mode(q: torch.Tensor, k_cache: torch.Tensor) -> str:
    """Prefill mode for PASCAL_QSA_PREFILL_KERNEL=auto: `simt` on an sm_61 device
    for the geometry the SIMT kernel supports, else `triton`."""
    idx = (
        q.device.index
        if q.device.index is not None
        else torch.accelerator.current_device_index()
    )
    sm61 = _SM61_DEVICE_CACHE.get(idx)
    if sm61 is None:
        sm61 = tuple(torch.cuda.get_device_capability(idx)) == (6, 1)
        _SM61_DEVICE_CACHE[idx] = sm61
    if (
        sm61
        and q.dtype == torch.float16
        and q.shape[2] == 256
        and k_cache.dtype in (torch.float16, torch.int8)
        and q.shape[1] in (12 * k_cache.shape[2], 8 * k_cache.shape[2])
    ):
        return "simt"
    return "triton"


# Launch counters per kernel family (process-local): dispatch tests and the
# end-to-end profiles read them.
DISPATCH_COUNTS: dict[str, int] = {"triton": 0, "triton_p40": 0, "simt": 0}
# Per-device smem limit, keyed by device index. Never a single process-global:
# this host mixes P40s and 3090s with different limits.
_SMEM_LIMIT_CACHE: dict[int, int] = {}


@lru_cache(maxsize=1)
def _is_sm120() -> bool:
    """True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table."""
    return current_platform.get_device_capability() == (12, 0)


@lru_cache(maxsize=1)
def _is_sm90() -> bool:
    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""
    return current_platform.get_device_capability() == (9, 0)


@triton.jit
def _int8_words(words, query_dtype: tl.constexpr):
    """[N, W] little-endian words of int8 values -> [N, 4 * W] in ``query_dtype``."""
    N: tl.constexpr = words.shape[0]
    W: tl.constexpr = words.shape[1]
    b0 = ((words << 24) >> 24).to(query_dtype)
    b1 = ((words << 16) >> 24).to(query_dtype)
    b2 = ((words << 8) >> 24).to(query_dtype)
    b3 = (words >> 24).to(query_dtype)
    return tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (N, 4 * W))


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_INT8: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # The packed selection buffer carries one TRAILING COUNT COLUMN per row
    # (column TOPK of a TOPK+1-wide buffer): the row's valid-entry count,
    # written by the expand kernel. It is never a token index — the tile loop
    # and the index load below only ever cover columns [0, TOPK).
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if IS_INT8:
            # int8_per_token_head: [HEAD_DIM int8 | fp32 scale] per (token, head).
            # Rows are read as 32-bit words (byte-sized loads cost sm_61 dearly).
            # The int8 values are exact in 16 bits; each scale is applied once per
            # score / probability below.
            k_rows = (
                k_cache_ptr
                + safe_page * stride_k_block
                + page_offset * stride_k_token
                + kv_head * stride_k_head
            )
            v_rows = (
                v_cache_ptr
                + safe_page * stride_v_block
                + page_offset * stride_v_token
                + kv_head * stride_v_head
            )
            word_offsets = tl.arange(0, HEAD_DIM // 4)
            k_words = tl.load(
                k_rows.to(tl.pointer_type(tl.int32))[:, None] + word_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            v_words = tl.load(
                v_rows.to(tl.pointer_type(tl.int32))[:, None] + word_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            keys = tl.trans(_int8_words(k_words, query_dtype=query.dtype))
            values = _int8_words(v_words, query_dtype=query.dtype)
            k_scales = tl.load(
                (k_rows + HEAD_DIM).to(tl.pointer_type(tl.float32)),
                mask=valid,
                other=0.0,
            )
            v_scales = tl.load(
                (v_rows + HEAD_DIM).to(tl.pointer_type(tl.float32)),
                mask=valid,
                other=0.0,
            )
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        if IS_FP8:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (fp8 QK
            # measured slower here and less accurate).
            keys = keys.to(query.dtype)
        scores = tl.dot(query, keys)
        if IS_INT8:
            scores *= k_scales[None, :]
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if IS_FP8:
            # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
            # softmax) so fp16 has the range, its wider mantissa is more
            # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        weights = probabilities
        if IS_INT8:
            # x64 keeps the products clear of FP16 subnormals; output_scale undoes it.
            weights = probabilities * (v_scales[None, :] * 64.0)
        accumulator = tl.dot(
            weights.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _splitk_smem_bytes(block_n: int, head_dim: int, itemsize: int) -> int:
    """Predicted dynamic shared memory for one split-K specialization.

    The staged term is derived from the kernel body: it loads a K tile of
    ``HEAD_DIM x BLOCK_N`` and a V tile of ``BLOCK_N x HEAD_DIM``, both in the cache
    dtype, so ``2 * BLOCK_N * head_dim * itemsize``. At HEAD_DIM=256 fp16 that is
    exactly ``1024 * BLOCK_N`` -- 32768 B at BLOCK_N=32, 65536 B at BLOCK_N=64.

    The residual is empirical, NOT derived, and is an upper bound rather than a
    prediction. Measured as ``metadata.shared`` minus the staged term: 4096 B
    constant on sm_61, but 2304-2560 B on sm_86 and varying with num_warps there.
    Predicted values therefore over-state sm_86 by ~1.5-4 KB, which is the safe
    direction (it can only decline a tile that would have fit).

    Scope, deliberately narrow. The query tile and the fp32 accumulator both scale
    with ``BLOCK_M = next_power_of_2(num_query_heads / num_kv_heads)`` (4 for this
    checkpoint), and they contribute to the residual -- but not at full tensor size,
    since query + accumulator + scores exceed 4096 B while sm_61's measured residual
    is 4096 B, so Triton is keeping part of them in registers. The residual is
    therefore carried as one measured bound rather than a decomposition: it is right
    for this checkpoint's group size and unverified for a wider GQA group, a wider
    HEAD_DIM, or a larger dtype. `perrow_splitk_smem_probe.py` compares the model
    against ``metadata.shared`` on hardware, which is what makes drift visible
    instead of silently tolerated.

    Deliberately not multiplied by ``num_stages``: all 97 compiled sm_61 artefacts
    measure one stage's tiles, so the tile loop is not software-pipelined here. A
    Triton that starts pipelining roughly doubles the staged term.
    """
    return 2 * block_n * head_dim * itemsize + _SPLITK_SMEM_RESIDUAL


def _device_smem_limit(device_index: int) -> int | None:
    """Per-block shared memory for one device, as Triton itself measures it.

    ``triton.compiler.compiler.max_shared_mem`` is the value the launcher compares
    against before raising ``OutOfResources``. It reads
    ``CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`` -- the *opt-in* limit,
    which from Volta on is larger than the plain per-block limit (a 3090 reports
    49152 plain and 101376 opt-in). Using the plain limit would decline tiles the
    device can launch. Reading Triton's own accessor rather than a hand-picked CUDA
    attribute keeps this check equal to the check that actually refuses the launch.

    Returns None when it cannot be determined; never raises, so a host with no
    usable device degrades to the conservative tile instead of failing the call.

    Cached per device index, which is the only correct key on this host: it mixes
    P40s and 3090s, so one process-global value would be right only for whichever
    GPU asked first. Cached on success only -- a failure during early startup must
    be retried, not latched for the life of the process.
    """
    limit = _SMEM_LIMIT_CACHE.get(device_index)
    if limit is not None:
        return limit
    try:
        from triton.compiler.compiler import max_shared_mem

        probed = max_shared_mem(device_index)
    except Exception:  # noqa: BLE001 - any driver/triton failure means unknown
        return None
    if not isinstance(probed, int) or probed <= 0:
        return None
    _SMEM_LIMIT_CACHE[device_index] = probed
    return probed


def _splitk_block_n_fits(
    block_n: int, head_dim: int, itemsize: int, limit: int | None
) -> bool:
    """Whether one tile fits the device. An unknown limit fits nothing: fail-closed.

    The asymmetry justifying it: declining a tile that would have fit costs a
    little throughput, admitting one that does not fit aborts the launch.
    """
    if limit is None:
        return False
    return _splitk_smem_bytes(block_n, head_dim, itemsize) <= limit


def _capability_at_least_80(device_index: int | None) -> bool:
    """Whether the device's compute capability is (8, 0) or above.

    Used to scope the split-K BLOCK_N cap: from Ampere on every opt-in
    per-block shared-memory limit is at least 101376 B, larger than the largest
    tile this kernel can build (69632 B for HEAD_DIM=256 fp16), so the tuned
    table value always launches there and the probe below can only ever say
    "fits". Skipping the probe on those devices is what keeps an unavailable
    or failing ``max_shared_mem`` from silently halving BLOCK_N -- a pure
    throughput loss with no error anywhere (finding F4). Volta and Turing are
    NOT covered: their limits (98304 / 65536 B) straddle the 69632 B tile, so
    they keep asking the device. Errors mean "not known to be Ampere+", which
    correctly falls through to the probe.
    """
    try:
        if device_index is None:
            device_index = torch.accelerator.current_device_index()
        major, _ = torch.cuda.get_device_capability(device_index)[:2]
    except Exception:  # noqa: BLE001 - no visible GPU: run the smem probe
        return False
    return major >= 8


def _splitk_max_block_n(
    block_n: int, head_dim: int, itemsize: int, device_index: int | None = None
) -> int:
    """Reduce a tuned `BLOCK_N` to the largest one this device can launch.

    `_select_config`'s table was tuned on GB300 and three of its branches pick
    BLOCK_N=64, which at HEAD_DIM=256 fp16 needs 69632 B of shared memory. Compute
    capability does not say whether that fits, because per-block shared memory is
    *not* monotonic in architecture. Opt-in limits measured on this host and in
    NVIDIA's tables, with the largest tile this kernel can therefore take:

        sm_61 Tesla P40    49152 B -> BLOCK_N 32 (needs 36864)
        sm_70 V100         98304 B -> BLOCK_N 64
        sm_75 Turing       65536 B -> BLOCK_N 32
        sm_86 RTX 3090    101376 B -> BLOCK_N 64

    So eligibility is asked of the device rather than inferred from its capability:
    keep the tuned tile when it fits, otherwise halve down to 16 (the smallest K
    dimension fp16 `tl.dot` accepts). Note sm_75 -- a `capability >= 70` test admits
    BLOCK_N=64 on Turing and is wrong for it, which is why cc < 8.0 here only ever
    asks the device; capability IS used, but only to exempt Ampere+ (whose limits
    are provably large enough) from the probe entirely.

    Two unknown cases both fail closed: no determinable limit, and no usable
    geometry. If even the floor does not fit, still return the floor and let Triton
    raise OutOfResources with real numbers rather than inventing a verdict from a
    model; the floor is 12288 B here, so that path needs a device too small to run
    this model at all.

    The device is the one *this call* runs on, not device 0 and not whichever device
    CUDA initialised first: Triton resolves its own launch device via
    `torch._C._cuda_getDevice()`, the same handle as
    `torch.accelerator.current_device_index()`
    (verified on this host, both returning 0), so consulting another card can check
    the wrong device's memory.
    """
    if head_dim <= 0 or itemsize <= 0:
        return min(block_n, _SPLITK_MIN_BLOCK_N)
    if _capability_at_least_80(device_index):
        # Ampere+ keeps the tuned table value no matter what the probe would
        # say (it can only say "fits" there); see _capability_at_least_80. The
        # unknown-limit fallback further below is therefore scoped to cc < 8.0.
        return block_n
    if device_index is None:
        # Raises when no CUDA device is visible, which is normal on a CPU-only host
        # and for warmup/config queries made before a device exists. Unknown limit
        # then means unknown limit: fall back to the smallest known device.
        try:
            device_index = torch.accelerator.current_device_index()
        except Exception:  # noqa: BLE001 - RuntimeError with no visible GPU
            device_index = -1
    limit = _device_smem_limit(device_index)
    if limit is None:
        # Undeterminable is not "nothing fits" -- that would walk the tile down to
        # the floor and pay a real throughput cost on a perfectly capable device.
        # Assume the smallest limit this kernel has ever been measured on instead,
        # which admits only tiles that launch on every device in that range, so it
        # cannot fail open. Triton remains the authority: if some device below this
        # exists, it raises OutOfResources with the real numbers.
        limit = _SPLITK_SMALLEST_KNOWN_LIMIT
    candidate = block_n
    # Halve while it does not fit, never below the floor -- and never upward, so a
    # table value already smaller than the floor is returned untouched.
    while candidate > _SPLITK_MIN_BLOCK_N and not _splitk_block_n_fits(
        candidate, head_dim, itemsize, limit
    ):
        candidate //= 2
    return candidate


def _select_sm120_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_sm90_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on sm_90 (H20)."""
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    is_fp8: bool = False,
    *,
    head_dim: int,
    itemsize: int,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Keyed on base_programs = num_rows * num_kv_heads. The bp > 2048 region splits
    on use_prefill_config (capture-stable: at FULL-graph capture max_query_len is
    the uniform decode/verify length). This default table was tuned on GB300;
    sm_120 (RTX PRO 6000 Blackwell) dispatches to _select_sm120_config instead,
    and sm_90 (Hopper) to _select_sm90_config.

    `head_dim` and `itemsize` are required, not defaulted: they decide the shared
    memory the tile needs, and a default that silently disagreed with the live
    checkpoint would make every eligibility answer on this page unfounded.

    Every branch's BLOCK_N goes through `_splitk_max_block_n()`, which only ever
    reduces it. The cap must be applied BEFORE `num_tiles` is derived: NUM_TILES
    bounds the kernel's tile loop, so deriving it first would launch a BLOCK_N=32
    kernel with a BLOCK_N=64 tile count -- every output element still written, half
    the columns silently skipped, no crash to find.
    """
    base_programs = num_rows * num_kv_heads
    if _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm90():
        BLOCK_N, target_splits, num_warps = _select_sm90_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    BLOCK_N = _splitk_max_block_n(BLOCK_N, head_dim, itemsize)
    num_tiles = triton.cdiv(num_columns, BLOCK_N)
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches.

    With fp8 caches, k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    logical_indices is the PACKED selection buffer: [rows, selection_width + 1]
    with the trailing column holding each row's valid-entry count (written by
    the expand kernel; never a token index). The kernel reads it as the
    tile-loop bound. use_prefill_config only steers the top of the config table; see
    _select_config.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError(
            "QSA packed indices need selection columns plus the count column"
        )
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    # int8 views of an int8_per_token_head cache (scales follow each row).
    is_int8 = k_cache.dtype == torch.int8
    if is_int8:
        assert q.dtype in (torch.bfloat16, torch.float16)
        assert k_cache.stride(1) % 4 == 0 and k_cache.stride(2) % 4 == 0
        softmax_scale = head_dim**-0.5
        output_scale = 1.0 / 64.0  # the kernel scales its PV weights by 64
    elif is_fp8:
        assert q.dtype == torch.bfloat16
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        # The property the kernel needs is "all three agree, in a 16-bit float",
        # not "all three are bfloat16": `out` is `empty_like(q)`.
        assert q.dtype == k_cache.dtype
        assert q.dtype in (torch.bfloat16, torch.float16), (
            f"QSA sparse attention needs a 16-bit dtype, got {q.dtype}"
        )
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    mode = os.environ.get(_PREFILL_KERNEL_ENV, "auto")
    if mode == "auto":
        mode = _auto_prefill_mode(q, k_cache)
    if mode not in _PREFILL_MODES:
        raise ValueError(
            f"{_PREFILL_KERNEL_ENV}={mode!r} is not one of {_PREFILL_MODES}"
        )
    if mode != "triton":
        require_pascal_for_opt_in(
            _PREFILL_KERNEL_ENV, mode, torch.cuda.get_device_capability(q.device)
        )
    redirect = (
        mode != "triton"
        and use_prefill_config
        and q.shape[0] >= int(os.environ.get(_PREFILL_MIN_ROWS_ENV, "12"))
    )
    if redirect and mode == "simt":
        # Unsupported geometry/dtype raises; it never falls back to Triton.
        from .qsa_pascal import qsa_sparse_paged_attention_simt

        if q.dtype != torch.float16:
            raise ValueError("PASCAL_QSA_PREFILL_KERNEL=simt supports fp16 only")
        result = qsa_sparse_paged_attention_simt(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out,
            output_gate=output_gate_view,
        )
        DISPATCH_COUNTS["simt"] += 1  # counted only after a successful launch
        return result

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    # The staged tiles are K and V, so their element size is what the shared-memory
    # prediction needs; max() in case the two caches ever differ.
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0],
        k_cache.shape[2],
        use_prefill_config,
        selection_width,
        is_fp8,
        head_dim=q.shape[2],
        # the kernel's K/V tiles are 16-bit also when the cache is int8
        itemsize=max(k_cache.element_size(), v_cache.element_size(), 2),
    )
    if redirect:  # triton_p40: same kernel, launch config tuned for sm_61
        block_n = _splitk_max_block_n(
            16, q.shape[2], max(k_cache.element_size(), v_cache.element_size())
        )
        partial_warps, num_splits = 4, 1
        num_tiles = triton.cdiv(selection_width, block_n)
    DISPATCH_COUNTS["triton_p40" if redirect else "triton"] += 1

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=is_fp8,
        IS_INT8=is_int8,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
) -> tuple[tuple[int, int, int], ...]:
    """Compile every production-reachable split-K/merge specialization."""
    is_int8 = kv_cache.dtype == torch.int8
    half = kv_cache.shape[-1] // 2
    # int8_per_token_head: each half is head_dim bytes plus a 4-byte scale.
    head_dim = half - 4 if is_int8 else half
    key_cache, value_cache = (
        part[..., :head_dim] for part in kv_cache.transpose(1, 2).split(half, dim=-1)
    )
    # An fp8 cache is allocated as uint8 and viewed as e4m3 at attention time.
    is_fp8 = kv_cache.dtype == torch.uint8
    cache_dtype = torch.float8_e4m3fn if is_fp8 else key_cache.dtype
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)

    # Every config the dispatch can pick for this group size. Geometry comes from
    # the cache itself, so a warmup can never compile a specialization the real
    # call would not select.
    profiles = {
        _select_config(
            num_rows,
            num_kv_heads,
            use_prefill_config,
            selection_width,
            is_fp8,
            head_dim=head_dim,
            itemsize=max(kv_cache.element_size(), 2),
        )
        for num_rows in range(1, 8193)
        for use_prefill_config in (False, True)
    }

    # Scalars constant per deployment get their real values (their divisibility
    # specialization is wanted); the batch-varying ones are do_not_specialize'd
    # on the kernels, so any value here compiles the only variant.
    num_rows = 16
    num_requests = 16
    # Derived from the cache, not hard-coded to bfloat16. The real call sets
    # `out = empty_like(q)` and asserts `out.dtype == q.dtype`, so a warmup that
    # pinned the format here would compile a specialization the fp16 path never
    # executes -- the JIT would then build it inside the first real decode.
    query_dtype = torch.bfloat16 if is_fp8 else kv_cache.dtype
    if is_int8:
        # fp16 is the Pascal path; a bf16 model compiles on first use.
        query_dtype = torch.float16
    q_ptr = TritonWarmupTensor(query_dtype, shape=(num_rows, num_query_heads, head_dim))
    k_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    # +1: the packed buffer's trailing count column.
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, selection_width + 1))
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(
        query_dtype, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        query_dtype, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = triton_scalar_specialization_rep(kv_cache.shape[0])

    warmed = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        _qsa_sparse_paged_gqa_splitk_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            indices_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            selection_width + 1,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_FP8=is_fp8,
            IS_INT8=is_int8,
            num_warps=warps,
            num_stages=2,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_qsa_sparse_paged_attention",
]
