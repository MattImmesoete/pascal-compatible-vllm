# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch operators of DeepSeek-V4 style attention for pre-Hopper GPUs.

Plain torch, computing in FP32: these are the correct-first versions that later
kernels are checked against. Layouts are per token: ``q`` is ``[T, H, D]``, a
single KV head is shared by all query heads.
"""

import os

import torch

# Decode converts a few fp16/bf16 weights to fp32 on every step (the converted copy is only read once). On Pascal the
# conversion costs more than the matmul it feeds, so the converted copy is kept: "auto" keeps it on devices below
# compute capability 8.0 (Ampere converts four times faster and the 3090 here has no memory to spare), "1" always, "0" never.
_F32_CACHE = os.environ.get("PASCAL_F32_WEIGHT_CACHE", "auto")


def f32_cached(owner: torch.nn.Module, key: str, make) -> torch.Tensor:
    """``make()`` (an exact fp32 conversion of a weight of ``owner``), computed once when caching is enabled."""
    cache = owner.__dict__.get("_f32_cache")
    if cache is not None and key in cache:
        return cache[key]
    value = make()
    keep = _F32_CACHE == "1" or (
        _F32_CACHE == "auto"
        and value.is_cuda
        and torch.cuda.get_device_capability(value.device)[0] < 8
    )
    if keep:
        owner.__dict__.setdefault("_f32_cache", {})[key] = value
    return value


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, computed in FP32 and returned in ``x.dtype``."""
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def apply_tail_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate the last ``rope_dim`` values of ``x`` by interleaved pairs.

    Args:
        x: ``[T, ..., D]``.
        positions: ``[T]``.
        cos_sin_cache: ``[max_positions, rope_dim]``: cosines, then sines.
        inverse: Undo the rotation.

    """
    rope_dim = cos_sin_cache.shape[-1]
    cos, sin = cos_sin_cache[positions.long()].float().chunk(2, dim=-1)
    shape = (cos.shape[0],) + (1,) * (x.dim() - 2) + (rope_dim // 2,)
    cos, sin = cos.view(shape), sin.view(shape)
    if inverse:
        sin = -sin
    tail = x[..., -rope_dim:].float()
    even, odd = tail[..., 0::2], tail[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)
    return torch.cat((x[..., :-rope_dim], rotated.to(x.dtype)), dim=-1)


def attend(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    valid: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Softmax attention of each token over its own rows, with a per-head sink.

    The sink is one more (unscaled) logit per head whose value is zero.

    Args:
        q: ``[T, H, D]``.
        keys: ``[T, M, D]``, the rows of token ``t``.
        values: ``[T, M, V]``.
        valid: ``[T, M]`` bool; invalid rows get no weight.
        sink: ``[H]`` logits.
        scale: Logit scale.

    Returns:
        ``[T, H, V]`` in FP32.

    """
    logits = torch.einsum("thd,tmd->thm", q.float(), keys.float()) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    sink = sink.float()[None, :, None].expand(logits.shape[0], -1, 1)
    probs = torch.softmax(torch.cat((logits, sink), dim=-1), dim=-1)[..., :-1]
    return torch.einsum("thm,tmv->thv", probs, values.float())


def compress_groups(
    state_kv: torch.Tensor,
    state_score: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """One cache row per group of tokens (before the rotary embedding).

    Args:
        state_kv: ``[G, ratio, D]`` per-token values.
        state_score: ``[G, ratio, D]`` per-token, per-feature scores, position
            embedding included.
        norm_weight: ``[D]`` RMSNorm weight.
        eps: RMSNorm epsilon.

    Returns:
        ``[G, D]`` in FP32.

    """
    weights = torch.softmax(state_score.float(), dim=1)
    return rms_norm((weights * state_kv.float()).sum(dim=1), norm_weight, eps)


def group_proj(o: torch.Tensor, weight: torch.Tensor, groups: int) -> torch.Tensor:
    """Per-group projection of ``[T, H, D]`` head outputs.

    Args:
        o: ``[T, H, D]`` head outputs.
        weight: ``[groups * rank, (H / groups) * D]``, rows grouped by group.
        groups: Number of head groups.

    Returns:
        ``[T, groups * rank]`` in ``o.dtype``.

    """
    grouped = o.reshape(o.shape[0], groups, -1).transpose(0, 1)
    w = weight.view(groups, -1, weight.shape[-1])
    out = torch.bmm(grouped.to(w.dtype), w.transpose(1, 2))
    return out.transpose(0, 1).flatten(1).to(o.dtype)
