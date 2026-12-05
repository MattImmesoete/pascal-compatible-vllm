# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch operators specific to ERNIE 5.5: hyper-connections, DSA indexer, VHA.

Correct-first versions in plain torch, computing in FP32. The model runs
``mhc_pre`` and ``mhc_post`` from :mod:`.kernels`; the ones here are their
reference.
"""

import torch

from vllm.models.deepseek_v4.pascal.ops import rms_norm


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MHC before a sublayer (without the sublayer's RMSNorm).

    Unlike DeepSeek-V4, the mixer input is scaled by ``1 / (rms(x) + eps)``,
    not ``rsqrt(mean(x^2) + eps)``.

    Args:
        residual: ``[T, S, H]`` streams.
        fn: ``[(2 + S) * S, S * H]``.
        scale: ``[3]``.
        base: ``[(2 + S) * S]``.
        eps: Used for the RMS factor, the pre mix and Sinkhorn.
        sinkhorn_iters: Row/column normalizations of the residual mix.

    Returns:
        ``(layer_input [T, H], post [T, S], comb [T, S, S])``; the layer input
        has the residual's dtype, the mixes are FP32. ``comb[t, src, dst]``.

    """
    streams = residual.shape[1]
    flat = residual.flatten(1).float()
    inv_rms = 1.0 / (flat.square().mean(-1, keepdim=True).sqrt() + eps)
    mixes = (flat @ fn.float().T) * inv_rms
    pre_logits, post_logits, comb = mixes.split(
        [streams, streams, streams * streams], dim=-1
    )
    pre = torch.sigmoid(pre_logits * scale[0] + base[:streams]) + eps
    post = 2.0 * torch.sigmoid(post_logits * scale[1] + base[streams : 2 * streams])
    comb = comb * scale[2] + base[2 * streams :]
    comb = torch.softmax(comb.view(-1, streams, streams), dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    layer_input = (pre[..., None] * residual.float()).sum(dim=1)
    return layer_input.to(residual.dtype), post, comb


def mhc_post(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """``out[dst] = post[dst] * x + sum_src comb[src, dst] * residual[src]``."""
    mixed = torch.einsum("tsd,tsh->tdh", comb, residual.float())
    return (mixed + post[..., None] * x.float()[:, None, :]).to(residual.dtype)


def mhc_head(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Collapse ``[T, S, H]`` streams into ``[T, H]`` before the final norm.

    This one uses the ordinary RMSNorm factor.
    """
    flat = rms_norm(streams.flatten(1).float(), None, rms_eps)
    pre = torch.sigmoid((flat @ fn.float().T) * scale + base) + hc_eps
    return (pre[..., None] * streams.float()).sum(dim=1).to(streams.dtype)


def indexer_scores(
    q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """``score[t, j] = sum_h weights[t, h] * relu(q[t, h] . keys[j])``.

    Args:
        q: ``[T, H, D]``.
        keys: ``[N, D]``.
        weights: ``[T, H]``, scaling included.

    """
    logits = torch.einsum("thd,nd->thn", q.float(), keys.float()).relu_()
    return torch.einsum("thn,th->tn", logits, weights.float())


def dsa_selection(
    scores: torch.Tensor, positions: torch.Tensor, window: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cached rows a DSA layer attends to.

    Every token in the sliding window ``[p - window + 1, p]``, plus the
    ``top_k`` best-scoring older tokens.

    Args:
        scores: ``[T, N]`` over token positions ``0..N-1``.
        positions: ``[T]``.
        window: Sliding-window length.
        top_k: Number of older tokens kept.

    Returns:
        ``(indices [T, M], valid [T, M])`` token positions, ascending within
        the older part and within the window.

    """
    num_tokens, num_cached = scores.shape
    positions = positions.long()
    columns = torch.arange(num_cached, device=scores.device)
    older = columns[None, :] <= (positions - window)[:, None]
    k = min(top_k, num_cached)
    picked = scores.masked_fill(~older, float("-inf")).topk(k, dim=-1).indices
    # Canonical order: attention sums are order sensitive in finite precision.
    picked = picked.sort(dim=-1).values
    picked_valid = older.gather(1, picked)
    offsets = torch.arange(window, device=scores.device)
    in_window = positions[:, None] - window + 1 + offsets[None, :]
    indices = torch.cat((picked, in_window.clamp(min=0)), dim=1)
    valid = torch.cat((picked_valid, in_window >= 0), dim=1)
    assert indices.shape == (num_tokens, k + window)
    return indices, valid
