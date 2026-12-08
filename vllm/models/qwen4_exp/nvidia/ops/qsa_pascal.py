# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pascal (sm_61) fp32 SIMT sparse paged attention for Qwen4Exp QSA prefill (opt-in).

JIT-builds ``qsa_pascal.cu`` (never falls back to another kernel: a failed build or
an unsupported shape raises). The kernel has the semantics of
``qsa.qsa_sparse_paged_attention`` for head_dim 256 / group size 12 (Qwen3.8-Flash-Next)
or 8 (Qwen4-35B-A3B) fp16 caches; see
the .cu header for the arithmetic contract.
"""

import os

import torch

_SRC = os.path.join(os.path.dirname(__file__), "qsa_pascal.cu")
_EXT: dict[str, object] = {}


def load(name: str = "qsa_pascal", flags: tuple[str, ...] = ()):
    """Builds (once per process and flag set) and returns the extension module.

    Args:
        name: Extension name; also part of the build identity (mutation tests
            and tile sweeps use distinct ``name`` values so their builds never
            share a directory).
        flags: Extra nvcc flags; part of the build identity, so a changed
            flag set rebuilds into its own content-keyed directory under
            ``VLLM_CACHE_ROOT``.

    Returns:
        The loaded extension module.

    """
    key = name + "|" + " ".join(flags)
    if key not in _EXT:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _EXT[key] = load_pascal_cuda_extension(name, [_SRC], extra_cflags=flags)
    return _EXT[key]


def qsa_sparse_paged_attention_simt(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    output_gate: torch.Tensor | None = None,
    ext=None,
) -> torch.Tensor:
    """Sparse GQA over paged fp16 K/V caches with the Pascal SIMT kernel.

    Args:
        q: ``[rows, heads, 256]`` fp16 queries.
        k_cache: ``[blocks, page, kv_heads, 256]`` fp16 view (token/head strides as
            in the QSA main cache), or the int8 view of an int8_per_token_head
            cache, where each row is followed by its fp32 scale.
        v_cache: Same shape and strides as ``k_cache``.
        logical_indices: Packed selection ``[rows, topk + 1]`` int32 (last column is
            the valid-entry count).
        block_table: ``[requests, width]`` int32 logical-to-physical page map.
        token_to_req: ``[rows]`` int32 request of every row.
        out: Optional fp16 output ``[rows, heads, 256]``.
        output_gate: Optional fp16 gate shaped like ``q``; the output becomes
            ``fp16(attention) * sigmoid(gate)``, as in the Triton kernels.
        ext: Extension module (defaults to the production build).

    Returns:
        The output tensor.

    Raises:
        ValueError: On inconsistent shapes or a non-fp16 query.
        RuntimeError: When the extension rejects the geometry (head_dim != 256,
            group size not 8 or 12, misaligned strides).

    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    if q.dtype != torch.float16:
        raise ValueError("the SIMT QSA kernel supports fp16 only")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype:
        raise ValueError("QSA sparse output must match its query")
    group = q.shape[1] // k_cache.shape[2]
    (ext or load()).qsa_simt(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        logical_indices.shape[1] - 1,
        group,
        output_gate,
    )
    return out
