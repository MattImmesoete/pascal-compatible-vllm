# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA index selection."""

import os

import torch

import vllm.envs as envs
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_TOPK_WORKSPACE_BYTES = 1024 * 1024
_DECODE_BLOCK_N = 64


def _device_index(device) -> int:
    """Index of ``device`` (``torch.device`` or int), else the current one, else 0.

    Capability-dependent launch choices must answer for the device the kernel runs on,
    not for device 0: on a mixed host (P40 + RTX 3090 in one pipeline) they differ.
    """
    idx = getattr(device, "index", device)
    if idx is not None:
        return int(idx)
    try:
        return torch.cuda.current_device()
    except Exception:  # noqa: BLE001 - no CUDA context
        return 0


def _key_eviction_policy(device=None) -> str:
    """L1 eviction hint for the compressed-key loads, "" where unsupported.

    `ld.global.L1::evict_first` is only emitted for sm_70 and newer. On Pascal
    ptxas rejects it outright:

        error : Modifier '.evict_first' on 'ld' requires .target sm_70 or higher

    which stops the two selection kernels from compiling at all, so QSA cannot
    run on a Tesla P40 regardless of the dtype in use.

    An eviction hint is a cache directive, not part of the arithmetic, so
    omitting it changes which lines L1 keeps rather than what is computed. The
    hinted and unhinted forms cannot be compared against each other on one
    device below sm_70, because the hinted form does not compile there. What was
    measured instead, on sm_61 with this gate active, is the unhinted kernel
    against an FP64 torch reference of the same operation at the checkpoint's own
    indexer dimensions (indexer_n_heads=4, indexer_head_dim=128). Over 16000
    scored columns the decode kernel gives max_abs 1.0e-05 / cosine 1.000000000
    at bfloat16, 2.0e-05 at float16 and 2.3e-05 at float32, against reference
    magnitudes near 93 -- so all three agree to within three ulp of the FP32
    output, and the residual is accumulation order rather than the arithmetic.
    The kernel is therefore correct on Pascal, not merely compiling.

    Passed to the kernels as a tl.constexpr, so Triton specializes on it at
    compile time and no string is resolved inside the hot loop. sm_70+ keeps the
    original "evict_first" string, and compiling both settings for sm_86 confirms
    the hint still reaches PTX as ld.global.L1::evict_first.L2::cache_hint plus
    createpolicy.fractional.L2::evict_first, so the modern path is unchanged.
    See PASCAL_PORT_STATUS.md 28.
    """
    if current_platform.has_device_capability(70, _device_index(device)):
        return "evict_first"
    return ""


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    KEY_EVICTION_POLICY: tl.constexpr,
) -> None:
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy=KEY_EVICTION_POLICY,
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


@triton.jit(do_not_specialize=["num_rows", "query_offset"])
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    KEY_EVICTION_POLICY: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy=KEY_EVICTION_POLICY,
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    visible_blocks = tl.load(visible_blocks_ptr + row)
    complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    # TRAILING COUNT COLUMN: the packed buffer is OUTPUT_WIDTH+1 wide; the
    # last column holds this row's valid-entry count (expanded blocks plus
    # causal tail). It is NOT a token index — the sparse attention kernel
    # reads it as the row's tile-loop bound.
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            expanded_count + tail_count,
        )


def _decode_tiles_per_program(num_requests: int, columns: int) -> int:
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N)
    if programs < 16384:
        return 1
    if programs < 32768:
        return 2
    if programs < 131072:
        return 4
    return 8


def _qsa_decode_warmup_profiles(
    max_dql: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    columns: int,
) -> tuple[tuple[int, int], ...]:
    profiles: list[tuple[int, int]] = []
    for dql in range(1, max_dql + 1):
        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)
        requests_by_grouping: dict[int, int] = {}
        for num_requests in range(1, max_reqs + 1):
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            requests_by_grouping.setdefault(tiles_per_program, num_requests)
        profiles.extend(
            (dql, num_requests) for num_requests in requests_by_grouping.values()
        )
    return tuple(profiles)


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """Compile every reachable decode specialization without launching it."""
    page_size = k_cache.shape[1]
    page_table_width = page_table.shape[1]
    columns = page_table_width * page_size
    profiles = _qsa_decode_warmup_profiles(
        max_decode_query_len,
        max_num_reqs,
        max_num_batched_tokens,
        columns,
    )
    if not profiles:
        return ()

    k_cache_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
    page_table_ptr = TritonWarmupTensor(
        page_table.dtype,
        shape=(max_num_reqs, page_table_width),
    )
    visible_blocks_ptr = TritonWarmupTensor(torch.int32)

    for decode_query_len, num_requests in profiles:
        num_rows = decode_query_len * num_requests
        # See the sparse-attention warmup: the query dtype follows the cache
        # it is scored against, so an fp16 cache warms the fp16 kernel.
        q_ptr = TritonWarmupTensor(
            k_cache.dtype,
            shape=(num_rows, num_heads, head_dim),
        )
        logits_ptr = TritonWarmupTensor(
            torch.float32,
            shape=(num_rows, columns),
        )
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        _qsa_mqa_paged_uniform_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            page_table_ptr,
            visible_blocks_ptr,
            logits_ptr,
            num_heads * head_dim,
            head_dim,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table_width,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=_DECODE_BLOCK_N,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            KEY_EVICTION_POLICY=_key_eviction_policy(k_cache.device),
            # tuned on GB300
            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
            grid=(
                num_requests,
                triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
            ),
        )
    return profiles


def qsa_allows_dtype(dtype: torch.dtype) -> bool:
    """Whether QSA may run in `dtype` on the device this process selected.

    bfloat16 is accepted everywhere, as before. float16 is accepted on any CUDA
    device (it was Pascal-only until 2026-11-18). The default stays BF16 wherever
    the platform supports it (``dtype=auto`` on the BF16 checkpoint); fp16 is used
    only when asked for, e.g. by a pipeline that includes a Pascal stage, where
    one model dtype spans every stage. Measured: P40 below, and on an RTX 3090
    fp16 4.037e-05 max_abs vs FP64, cosine 1.000000000 (see ``_prefill_tiles``).

    FP16 is the only option on Pascal, not the cheaper one: the platform layer
    rejects BF16 below cc 8.0 outright (`check_if_supports_dtype`, reached from
    `gpu_worker.py`), so a bf16 QSA engine cannot reach the first forward pass
    on a P40 at any setting. It is measured rather than merely permitted --
    decode 2.035e-05 and prefill 3.005e-05 max_abs against an FP64 reference,
    cosine 1.000000000 each, on an actual Tesla P40. No QSA restriction turned
    out to be an unsupported CUDA operation; see PASCAL_PORT_STATUS.md 30.5.
    """
    if dtype == torch.bfloat16:
        return True
    if dtype == torch.float16:
        return current_platform.is_cuda()
    return False


def _prefill_tiles(device=None) -> tuple[int, int, int]:
    """Return ``(TILE_R, BLOCK_N, K_TILES)`` for the prefill score kernel.

    Production tiles are 64/64/16, and those are what every sm_70+ device keeps.
    They are not available below sm_70: with the checkpoint's indexer shape
    (NUM_HEADS=4, HEAD_DIM=128) a 64x64 tile needs 163840 B of shared memory
    against a per-block ceiling of 49152 B, and Pascal cannot raise that ceiling
    -- the larger opt-in carve-outs arrived with Volta. The driver refuses the
    launch outright:

        OutOfResources: out of resource: shared memory,
        Required: 163840, Hardware limit: 49152

    8/32 needs 32768 B, which leaves 16 KB of margin, and it was measured on an
    actual Tesla P40 rather than reasoned about: against an FP64 torch reference
    at the checkpoint's own dimensions, max_abs 1.591e-05 (bf16) and 3.005e-05
    (fp16), cosine 1.000000000 in both, with zero unwritten and zero non-finite
    outputs. Tile size is numerically inert here, and that is a measurement, not
    an assumption: on an RTX 3090, where BOTH tiles fit, 8/32 and production
    64/64 give the same error against the FP64 reference to every reported
    digit (bf16 2.316e-05 and fp16 4.037e-05 for each tile, cosine 1.000000000
    for each). Equal error statistics, so equal arithmetic to within fp32
    output precision -- not a proof that the two buffers are bit-identical,
    which was not measured.

    This is a resource-layout specialization, not a numerical fallback. The
    kernel body is untouched and each output column is still produced by exactly
    one program from the same dot product; changing TILE_R/BLOCK_N changes how
    the work is partitioned across shared memory, not what is computed.
    K_TILES is held at 8 rather than production's 16 for one reason: 8/32/8 is
    the exact triple that was run on hardware, on both cards. K_TILES does not
    change shared memory -- compiling 8/32/8 and 8/32/16 both report 32768 B on
    sm_61 and 16512 B on sm_86, because K_TILES only sizes the grid -- so 16
    would fit, but it has never been executed anywhere and an unmeasured launch
    is not worth shipping next to a measured one that costs nothing.

    Shared memory is a property of the device, so this is the same
    capability-dispatch shape as _key_eviction_policy() above, and it is resolved
    at launch time from the same platform helper rather than from a new arch
    probe. sm_70+ keeps the production triple exactly.
    """
    if current_platform.has_device_capability(70, _device_index(device)):
        return 64, 64, 16
    return 8, 32, 8


def _prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits_workspace: torch.Tensor,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
) -> torch.Tensor:
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    # slice from pre-allocated workspace
    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )
    # Single source of truth for the tiles: the launch below and any warmup of
    # this kernel must agree, the way the eviction policy does. See
    # PASCAL_PORT_STATUS.md 29.1 for what a second, hand-copied constant costs.
    TILE_R, BLOCK_N, K_TILES = _prefill_tiles(q.device)
    STAGES, num_warps = 2, 4
    if k_cache.dtype == torch.float8_e4m3fn:
        # tuned on GB300
        TILE_R, num_warps = 32, 8
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    _qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        KEY_EVICTION_POLICY=_key_eviction_policy(q.device),
        num_warps=num_warps,
    )
    return logits


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
) -> None:
    """Expand compressed blocks and compact the causal tail of the open group."""
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert visible_blocks.shape == query_positions.shape
    # +1: the packed buffer's trailing column holds each row's valid-entry
    # count (never a token index); the index region below only writes
    # columns [0, output_width).
    assert out.shape == (block_indices.shape[0], output_width + 1)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        visible_blocks,
        out,
        *block_indices.stride(),
        *out.stride(),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )


# Opt-in canonical ordering of the selected block ids (PASCAL_QSA_SORT_TOPK=1).
# On sm < 70 the selection runs through the per-row top-k fallback whose output slots
# are assigned with shared-memory atomicAdd, so the ORDER of the selected block ids is
# thread-arrival order: it varies run to run whenever a row has more visible blocks
# than the budget (membership is unchanged unless the k-th logit is tied). The sparse
# attention kernels accumulate keys in index order, so the changed order changes the
# floating-point summation order and the output by an ulp, which then flips downstream
# routing (F1_QSA_DETERMINISM_AUDIT.md). Sorting each row ascending, with the -1
# padding of short rows kept last (the expansion kernel reads the first
# `min(visible, k)` entries as the valid ones), removes the nondeterminism.
def _flag_on(name: str) -> bool:
    """Boolean opt-in: set and not ``""``/``"0"``. Honoured on any GPU architecture.

    The canonical-order / tiebreak steps are plain torch ops on the selection
    output (no Pascal kernel), so they apply wherever they are requested.
    """
    return os.environ.get(name) not in (None, "", "0")


_SORT_TOPK_ENV = "PASCAL_QSA_SORT_TOPK"
CANONICALIZE_CALLS = [0]


def canonicalize_block_order(block_indices: torch.Tensor) -> None:
    """Sorts each row of selected block ids ascending in place, padding (-1) last.

    Args:
        block_indices: ``[rows, k]`` int32 selected compressed-block ids; entries
            are unique within a row except for the -1 padding.

    """
    pad = torch.iinfo(torch.int32).max
    keys = torch.where(block_indices >= 0, block_indices, pad)
    keys, _ = torch.sort(keys, dim=1)
    block_indices.copy_(torch.where(keys == pad, -1, keys))
    CANONICALIZE_CALLS[0] += 1


_TIEBREAK_ENV = "PASCAL_QSA_TOPK_TIEBREAK"
# Decode selection follows the same flag; "0" here switches only the decode part off.
_TIEBREAK_DECODE_ENV = "PASCAL_QSA_TOPK_TIEBREAK_DECODE"
TIEBREAK_CALLS = [0]
# Device-side count of rows whose repaired selection did not hold min(visible, k)
# ids; read with ``tiebreak_bad_rows`` (no host sync on the hot path). Retention is
# capped, drop-oldest: a long-lived server appends one scalar per QSA layer per
# prefill chunk and would otherwise grow without bound. ``_TIEBREAK_BAD_TOTAL``
# counts every append since process start, so the diagnostic rate stays observable
# after the oldest entries are dropped.
_TIEBREAK_BAD: list[torch.Tensor] = []
_TIEBREAK_BAD_CAP = 4096
_TIEBREAK_BAD_TOTAL = [0]


def deterministic_topk_order(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    count_bad: bool = True,
) -> None:
    """Makes the selected block ids independent of top-k arrival order, in place.

    The sm_61 fallback top-k keeps an arbitrary subset of the entries tied at the
    k-th largest logit (slots are assigned by atomicAdd). For rows with more than
    ``k`` visible blocks this keeps every id with ``logit > t`` and the smallest ids
    with ``logit == t``, where ``t`` is the smallest selected logit (the k-th
    largest); rows with at most ``k`` visible blocks keep all visible ids. Ids are
    written ascending with -1 padding last.

    Args:
        logits: ``[rows, width]`` float32 indexer scores (valid for columns below
            ``visible_blocks``).
        visible_blocks: ``[rows]`` int32 number of visible compressed blocks.
        block_indices: ``[rows, k]`` int32 selected ids from the top-k op,
            overwritten.
        count_bad: Whether to record the rows whose repaired selection has the
            wrong size (host-side list growth); False for decode, where it must
            stay graph-capture safe.

    """
    rows, width = logits.shape
    # The repair below makes about ten temporaries the size of ``logits`` (int32
    # cumsums, masks). ``logits`` can be hundreds of MB at long context, so work in
    # row slices: the transient stays near _TIEBREAK_SLICE_BYTES per temporary, a
    # peak memory profiling at short context never sees (rows are independent, so
    # the result is identical).
    slice_rows = max(1, _TIEBREAK_SLICE_BYTES // (width * 4))
    if rows > slice_rows:
        bad = []
        for lo in range(0, rows, slice_rows):
            hi = min(lo + slice_rows, rows)
            bad.append(
                _deterministic_topk_order_slice(
                    logits[lo:hi], visible_blocks[lo:hi], block_indices[lo:hi]
                )
            )
        _record_tiebreak_bad(sum(bad), count_bad)
        return
    _record_tiebreak_bad(
        _deterministic_topk_order_slice(logits, visible_blocks, block_indices),
        count_bad,
    )


# Bytes of logits per slice in deterministic_topk_order (temporaries ~4x this).
_TIEBREAK_SLICE_BYTES = 16 * 1024 * 1024


def _record_tiebreak_bad(bad: torch.Tensor, count_bad: bool) -> None:
    if count_bad:  # off for decode: no host-side list growth, graph-capture safe
        if len(_TIEBREAK_BAD) >= _TIEBREAK_BAD_CAP:
            del _TIEBREAK_BAD[0]
        _TIEBREAK_BAD.append(bad)
        _TIEBREAK_BAD_TOTAL[0] += 1
        TIEBREAK_CALLS[0] += 1


def _deterministic_topk_order_slice(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
) -> torch.Tensor:
    """One row slice of ``deterministic_topk_order``; returns the bad-row count."""
    rows, width = logits.shape
    k = block_indices.shape[1]
    col = torch.arange(width, device=logits.device, dtype=torch.int32)[None, :]
    vis = visible_blocks[:, None]
    in_vis = col < vis
    selected = block_indices >= 0
    picked = torch.gather(logits, 1, block_indices.clamp(min=0).long())
    thr = torch.where(selected, picked, torch.full_like(picked, float("inf")))
    thr = thr.amin(dim=1, keepdim=True)
    above = in_vis & (logits > thr)
    tied = in_vis & (logits == thr)
    need = k - above.sum(dim=1, keepdim=True, dtype=torch.int32)
    tie_rank = tied.cumsum(dim=1, dtype=torch.int32)
    keep = torch.where(vis <= k, in_vis, above | (tied & (tie_rank <= need)))
    dest = keep.cumsum(dim=1, dtype=torch.int32) - 1
    dest = torch.where(keep, dest, torch.full_like(dest, k))
    out = torch.full((rows, k + 1), -1, dtype=torch.int32, device=logits.device)
    out.scatter_(1, dest.long(), col.expand(rows, width))
    block_indices.copy_(out[:, :k])
    expected = torch.minimum(visible_blocks, torch.full_like(visible_blocks, k))
    return (keep.sum(dim=1, dtype=torch.int32) != expected).sum()


def tiebreak_bad_rows() -> int:
    """Total rows whose repaired selection had the wrong size (syncs the device).

    Sums the retained entries only; ``_TIEBREAK_BAD_TOTAL[0]`` counts every
    append since process start.
    """
    total = sum(int(t) for t in _TIEBREAK_BAD)
    _TIEBREAK_BAD.clear()
    return total


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor,
) -> None:
    # similar dispatch logic as DeepSeek indexer
    block_topk = token_topk // compress_ratio
    use_cooperative_topk = (
        logits.shape[0] <= 64
        and logits.stride(0) % 4 == 0
        and current_platform.has_device_capability(90)
        and not current_platform.is_device_capability_family(120)
    )
    topk_op = (
        torch.ops._C.cooperative_topk
        if use_cooperative_topk
        else torch.ops._C.persistent_topk
    )
    topk_op(
        logits,
        visible_blocks,
        block_indices,
        topk_workspace,
        block_topk,
        logits.shape[1],
    )


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
) -> None:
    """Score and select compressed blocks for a request-major decode batch.

    Args:
        q: Query tensor shaped ``[num_requests * decode_query_len, heads,
            head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Request block table shaped ``[num_requests, max_pages]``.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        decode_query_len: Number of query tokens per request.
        block_indices: Compressed-index output buffer.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)

    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        KEY_EVICTION_POLICY=_key_eviction_policy(q.device),
        # tuned on GB300
        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
    )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
    )
    if _flag_on(_TIEBREAK_ENV) and os.environ.get(_TIEBREAK_DECODE_ENV, "1") == "1":
        # The raw top-k output order (atomicAdd slot assignment) and, beyond k visible
        # blocks, the member chosen at an exact k-th-score tie both vary run to run;
        # the sparse attention reduces in index order. Canonical order, as in prefill.
        deterministic_topk_order(logits, visible_blocks, block_indices, count_bad=False)


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
) -> None:
    """Score and select compressed prefill blocks in bounded chunks.

    Args:
        q: Packed prefill query tensor shaped ``[num_tokens, heads, head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Block table shaped ``[num_requests, max_pages]``.
        query_start_loc: Packed prefill query offsets with a terminal offset.
            Offsets may share the base of a larger backing tensor.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        max_query_len: Maximum number of query tokens in one request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Longest context length in the batch this step.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    rows = q.shape[0]
    # No row scores beyond cdiv(max_seq_len, compress_ratio) compressed
    # columns. Round up to 64 to keep the logits row stride
    # cooperative_topk-compatible.
    logits_width = triton.cdiv(triton.cdiv(max_seq_len, compress_ratio), 64) * 64
    logits_width = min(max(64, logits_width), page_table.shape[1] * k_cache.shape[1])

    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    # always allocate the worst case to avoid memory fragmentation.
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))

    budget_bytes = max(max_logits_bytes, page_table.shape[1] * k_cache.shape[1] * 4)
    logits_workspace = q.new_empty(budget_bytes // 4, dtype=torch.float32)

    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )

    for query_start in range(0, rows, rows_per_chunk):
        query_end = min(query_start + rows_per_chunk, rows)
        query_slice = slice(query_start, query_end)
        logits = _prefill_logits(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            logits_workspace,
            max_query_len,
            logits_width,
            query_offset=query_start,
            num_queries=query_end - query_start,
        )
        _topk(
            logits,
            visible_blocks[query_slice],
            token_topk,
            compress_ratio,
            block_indices[query_slice],
            topk_workspace,
        )
        if _flag_on(_TIEBREAK_ENV):
            deterministic_topk_order(
                logits, visible_blocks[query_slice], block_indices[query_slice]
            )
        elif _flag_on(_SORT_TOPK_ENV):
            canonicalize_block_order(block_indices[query_slice])


__all__ = [
    "expand_qsa_block_indices",
    "qsa_allows_dtype",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "warmup_qsa_mqa_paged_decode",
]
