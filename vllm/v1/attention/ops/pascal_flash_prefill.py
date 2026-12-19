# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-style prefill attention for GPUs without tensor cores or fast fp16 (Pascal).

A register-tiled fp32-FMA kernel (``pascal_flash_prefill.cu``) for the usual case:
causal, optionally sliding-window, attention over a paged KV cache with
power-of-two blocks, grouped queries (4, 8 or 16 query heads per KV head), head size
128, fp16 queries and an fp16, int8-per-token-head or int4-per-token-head cache.
Triton reaches about 1.7 TFLOPS on this shape; this kernel is several times faster.
Everything else (ALiBi, softcap, sinks, multimodal prefixes, other cache formats, ...)
stays on the general kernel; :func:`flash_prefill_supported` says which calls qualify.
"""

import os

import torch

_SRC = os.path.join(os.path.dirname(__file__), "pascal_flash_prefill.cu")
_ext = None


def _load_ext():
    global _ext
    if _ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _ext = load_pascal_cuda_extension(
            "pascal_flash_prefill", [_SRC], for_device=True
        )
    return _ext


def flash_prefill_unsupported_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    quant_int8: bool,
    quant_int4: bool = False,
    softcap: float,
    sinks,
    alibi_slopes,
    qq_bias,
    mm_prefix_range,
    rswa_prefix_lens,
    chunk_lookback: int,
    use_td: bool,
    use_causal: bool,
    use_per_seq_causal: bool,
    output_scale,
    mm_prefix_clamp_sliding_window: bool,
) -> str | None:
    """Why :func:`flash_prefill` cannot take this call, or ``None`` if it can.

    The q/k/v descales are not parameters: for the caches accepted here the general
    kernel ignores them.
    """
    if softcap > 0:
        return "softcap"
    for name, value in (
        ("sinks", sinks),
        ("alibi_slopes", alibi_slopes),
        ("qq_bias", qq_bias),
        ("mm_prefix_range", mm_prefix_range),
        ("rswa_prefix_lens", rswa_prefix_lens),
        ("output_scale", output_scale),
    ):
        if value is not None:
            return name
    if chunk_lookback >= 0 or use_td or mm_prefix_clamp_sliding_window:
        return "chunked / tensor-descriptor / clamped-prefix attention"
    if not use_causal or use_per_seq_causal:
        return "non-causal attention"
    if q.dtype != torch.float16:
        return f"query dtype {q.dtype}"
    if quant_int4:
        # packed: head size / 2 bytes, possibly padded
        if k.dtype != torch.uint8 or k.shape[3] < 64:
            return f"int4 cache of dtype {k.dtype} and last dim {k.shape[3]}"
    elif k.dtype != (torch.int8 if quant_int8 else torch.float16):
        return f"cache dtype {k.dtype}"
    queries_per_kv = q.shape[1] // k.shape[2]
    align = 4 if quant_int8 or quant_int4 else 8  # elements per aligned vector load
    strides = [*k.stride()[:3], *v.stride()[:3]]
    if any(st % align for st in strides):
        return f"cache strides {strides} not multiples of {align}"
    if k.data_ptr() % 16 or v.data_ptr() % 4:
        return "misaligned cache pointers"
    if q.shape[2] != 128 or queries_per_kv not in (4, 8, 16):
        return f"head size {q.shape[2]} with {queries_per_kv} queries per KV head"
    if k.shape[1] != v.shape[1] or k.shape[1] & (k.shape[1] - 1):
        return f"cache block size {k.shape[1]}"
    if k.stride(3) != 1 or q.stride(2) != 1:
        return "non-contiguous head dimension"
    return None


def flash_prefill_supported(*args, **kwargs) -> bool:
    """Whether :func:`flash_prefill` handles this call like the general kernel."""
    return flash_prefill_unsupported_reason(*args, **kwargs) is None


def flash_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    window_size: tuple[int, int],
    block_table: torch.Tensor,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> None:
    """Causal (sliding-window) attention of ``q`` over the paged cache ``k``, ``v``.

    ``window_size[0]`` is the number of earlier tokens a query sees (negative: all).
    """
    window = 1 + window_size[0] if window_size[0] >= 0 else 0
    _load_ext().flash_prefill(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        block_table,
        softmax_scale,
        window,
        k_scale_cache,
        v_scale_cache,
    )


def flash_prefill_int4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    window_size: tuple[int, int],
    block_table: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
) -> None:
    """:func:`flash_prefill` over the int4-per-token-head cache.

    The cache holds randomized-Hadamard-rotated keys and values, so the queries are
    rotated the same way and the result is rotated back; the rotation scales norms by
    ``head_size ** 0.5`` each way, which ``softmax_scale`` and the final division
    absorb (as in the general int4 path).
    """
    from vllm.v1.attention.ops.int4_per_token_head import single_rht

    norm = q.shape[2]
    rotated = single_rht(q.float()).to(q.dtype)
    tmp = torch.empty_like(out)
    flash_prefill(
        rotated,
        k,
        v,
        tmp,
        cu_seqlens_q,
        seqused_k,
        softmax_scale / norm,
        window_size,
        block_table,
        k_scale_cache,
        v_scale_cache,
    )
    out.copy_((single_rht(tmp.float(), inverse=True) / norm).to(out.dtype))
