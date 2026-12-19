# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-style prefill attention for GPUs without tensor cores or fast fp16 (Pascal).

A register-tiled fp32-FMA kernel (``pascal_flash_prefill.cu``) for the common case:
causal, optionally sliding-window, attention over a paged KV cache with 16-token
blocks, grouped queries (4, 8 or 16 query heads per KV head), head size 128, fp16
queries and an fp16 or int8-per-token-head cache.  Triton reaches about 1.7 TFLOPS
on this shape; this kernel is several times faster.  Everything else (ALiBi, softcap,
sinks, multimodal prefixes, other cache formats, ...) stays on the general kernel;
:func:`flash_prefill_supported` says which calls qualify.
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


def flash_prefill_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    quant_int8: bool,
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
) -> bool:
    """Whether :func:`flash_prefill` handles this call like the general kernel.

    The q/k/v descales are not parameters: for the unquantized and the
    int8-per-token-head caches (the only ones accepted) the general kernel ignores them.
    """
    plain = (
        softcap <= 0
        and sinks is None
        and alibi_slopes is None
        and qq_bias is None
        and mm_prefix_range is None
        and rswa_prefix_lens is None
        and chunk_lookback < 0
        and not use_td
        and use_causal
        and not use_per_seq_causal
        and output_scale is None
        and not mm_prefix_clamp_sliding_window
    )
    if not plain or q.dtype != torch.float16:
        return False
    if k.dtype != (torch.int8 if quant_int8 else torch.float16):
        return False
    queries_per_kv = q.shape[1] // k.shape[2]
    align = 4 if quant_int8 else 8  # elements per aligned vector load
    strides = [*k.stride()[:3], *v.stride()[:3]]
    if any(st % align for st in strides) or k.data_ptr() % 16 or v.data_ptr() % 4:
        return False
    return (
        q.shape[2] == 128
        and queries_per_kv in (4, 8, 16)
        and k.shape[1] == 16
        and k.stride(3) == 1
        and q.stride(2) == 1
    )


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
