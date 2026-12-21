# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A2 prototype: direct quantized expert execution (DP4A on compact GGUF blocks). Not wired into the engine."""

import os
from dataclasses import dataclass

import numpy as np
import torch

from .expand_cuda import QTYPE_IDS
from .quants import _IQ3S_GRID_NP, _IQ3XXS_GRID_U32

_SRC = os.path.join(os.path.dirname(__file__), "pascal_gguf_mmvq.cu")
_ext = None


def load(src: str = _SRC, name: str = "pascal_gguf_mmvq", build_dir: str | None = None):
    """JIT-builds (or reuses) the MMVQ extension for the given kernel source.

    Args:
        src: Kernel source file; its content is part of the build identity.
        name: Extension name; also part of the build identity (use distinct
            names for experimental builds so they never share a directory).
        build_dir: Optional explicit build directory; by default the
            content-keyed directory under ``VLLM_CACHE_ROOT`` chosen by
            :func:`vllm.utils.pascal_jit.load_pascal_cuda_extension`.

    """
    from vllm.utils.pascal_jit import load_pascal_cuda_extension

    global _ext
    if name == "pascal_gguf_mmvq" and _ext is not None:
        return _ext
    if build_dir is None:
        ext = load_pascal_cuda_extension(
            name, [src], for_device=True
        )  # arch-neutral kernel
    else:
        from torch.utils.cpp_extension import load as _load

        os.makedirs(build_dir, exist_ok=True)
        from vllm.utils.pascal_jit import device_gencode, pascal_cuda_cflags

        ext = _load(
            name,
            [src],
            extra_cuda_cflags=pascal_cuda_cflags(gencode=device_gencode()),
            build_directory=build_dir,
        )
    if name == "pascal_gguf_mmvq":
        _ext = ext
    return ext


_GRIDS: dict[str, torch.Tensor] = {}


_IDENT: dict[str, torch.Tensor] = {}


def ident(device: torch.device, n: int) -> torch.Tensor:
    """int32 ``[n]`` 0..n-1 as a view of a cached tensor (the kernels only read it): saves a launch per call."""
    key = str(device)
    cached = _IDENT.get(key)
    if cached is None or cached.numel() < n:
        cached = _IDENT[key] = torch.arange(
            max(n, 4096), dtype=torch.int32, device=device
        )
    return cached[:n]


def _grid(device: torch.device) -> torch.Tensor:
    """int32 [768] lookup tables of the MMVQ kernels: the IQ3_S grid (512 words) then the IQ3_XXS grid (256)."""
    key = str(device)
    if key not in _GRIDS:
        words = np.concatenate(
            [
                _IQ3S_GRID_NP.astype(np.uint8).view(np.uint32).reshape(512),
                np.asarray(_IQ3XXS_GRID_U32, dtype=np.uint32),
            ]
        )
        _GRIDS[key] = torch.from_numpy(words.view(np.int32).copy()).to(device)
    return _GRIDS[key]


_GEMM_SRC = os.path.join(os.path.dirname(__file__), "pascal_gguf_gemm.cu")
_gemm_ext = None


def load_gemm():
    """Prefill prototype: tiled grouped expert GEMM (fp32 activations, exact decoded weights); see pascal_gguf_gemm.cu."""
    global _gemm_ext
    if _gemm_ext is None:
        _gemm_ext = load(src=_GEMM_SRC, name="pascal_gguf_gemm")
    return _gemm_ext


_COMBINE_SRC = os.path.join(os.path.dirname(__file__), "pascal_gguf_combine.cu")
_combine_ext = None


def load_combine():
    """Legacy-order combine kernel (bit-exact emulation of the per-chunk accumulation); see pascal_gguf_combine.cu."""
    global _combine_ext
    if _combine_ext is None:
        _combine_ext = load(src=_COMBINE_SRC, name="pascal_gguf_combine")
    return _combine_ext


def group_tokens(topk_ids: torch.Tensor, n_staged: int, staged: list[int]):
    """Sorts (token, slot) pairs by staged expert. Returns tok_idx, tok_start (int32), slot_order."""
    t, k = topk_ids.shape
    ids = topk_ids.cpu().numpy()
    toks, slots, starts = [], [], [0]
    for e in staged:
        tt, ss = (ids == e).nonzero()
        toks += tt.tolist()
        slots += ss.tolist()
        starts.append(len(toks))
    dev = topk_ids.device
    return (
        torch.tensor(toks, dtype=torch.int32, device=dev),
        torch.tensor(starts, dtype=torch.int32, device=dev),
        torch.tensor(slots, dtype=torch.long, device=dev),
        torch.tensor(toks, dtype=torch.long, device=dev),
    )


@dataclass
class Dispatch:
    """Per-call token grouping built once from the host (order, bounds) that the executor already computed.

    Attributes:
        tok: int32 [pairs] token index of every (token, router slot) pair, grouped by expert.
        slot: int32 [pairs] router slot of every pair.
        bounds: int32 [unique + 1] group starts into ``tok``/``slot``.
        bounds_h: Host copy of ``bounds`` (chunk slicing needs no device sync).

    """

    tok: torch.Tensor
    slot: torch.Tensor
    bounds: torch.Tensor
    bounds_h: np.ndarray
    pos: torch.Tensor | None = None


def make_dispatch(
    order: np.ndarray, bounds: np.ndarray, k: int, device, n_tokens: int | None = None
) -> Dispatch:
    """One H2D copy for the whole call; same grouping as :func:`group_tokens` (token-ascending per expert).

    With ``n_tokens`` the inverse map ``pos[t * k + j]`` (sorted position of the (token, router slot) pair, -1 if the id is not routed here)
    is built as well; the prefill combine kernel reads it.
    """
    n = order.size
    parts = [order // k, order % k, bounds]
    if n_tokens is not None:
        inv = np.full(n_tokens * k, -1, np.int64)
        inv[order] = np.arange(n)
        parts.append(inv)
    buf = torch.from_numpy(np.concatenate(parts).astype(np.int32)).to(device)
    nb = len(bounds)
    return Dispatch(
        buf[:n],
        buf[n : 2 * n],
        buf[2 * n : 2 * n + nb],
        np.asarray(bounds),
        buf[2 * n + nb :] if n_tokens is not None else None,
    )


def nt_for(max_tokens_per_expert: int) -> int:
    """Tokens per weight pass for the MMVQ kernels: the smallest compiled NT (1, 2, 4, 8) covering the call's largest
    per-expert token count. Each token keeps its own accumulators, so the result does not depend on NT."""
    m = int(max_tokens_per_expert)
    return 1 if m <= 1 else 2 if m <= 2 else 4 if m <= 4 else 8


def tiled_min() -> int | None:
    """D3-7: per-expert token count from which the tiled kernel (``mmvq_f32_tiled``) is used, or None when disabled.

    On by default since its D3-7 serve gate (bit-identical gen + TF, 1,800-token TTFT 15.97 -> 12.60 s);
    ``PASCAL_GGUF_EXPERT_TILED=0`` restores mmvq_f32 everywhere. ``PASCAL_GGUF_EXPERT_TILED_MIN`` (default 8) is the
    threshold on the call's largest per-expert token count. Both kernels give bit-identical outputs (speed choice only).
    """
    if os.environ.get("PASCAL_GGUF_EXPERT_TILED", "1") == "0":
        return None
    return int(os.environ.get("PASCAL_GGUF_EXPERT_TILED_MIN", "8"))


_SMALLT_BY_DEVICE: dict[int, bool] = {}


def smallt_ok(device: torch.device) -> bool:
    """D3-7 lever 3: whether ``mmvq_f32_smallt`` (activations staged in shared memory, few tokens per expert) is used on
    ``device``. On by default for devices other than sm_61 (3090: 1.1-1.8x at 1-20 tokens; the P40 measured no clear
    gain over ``mmvq_f32``); ``PASCAL_GGUF_EXPERT_SMALLT=0`` disables it. Outputs are identical either way."""
    if os.environ.get("PASCAL_GGUF_EXPERT_SMALLT", "1") == "0":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _SMALLT_BY_DEVICE.get(idx)
    if ok is None:
        ok = _SMALLT_BY_DEVICE[idx] = tuple(torch.cuda.get_device_capability(idx)) != (
            6,
            1,
        )
    return ok


def expert_f32(
    ext,
    raw,
    qtype,
    expert_bytes,
    off_a,
    off_b,
    fused,
    x,
    nrows,
    tok,
    tok_start,
    y,
    grid,
    max_count,
    slots,
    *act,
):
    """fp32-activation expert matmul for one call: the tiled kernel when the call has enough tokens per expert (see
    :func:`tiled_min`), the shared-memory small-T kernel for decode-sized calls where enabled (:func:`smallt_ok`), else
    ``mmvq_f32`` with NT from :func:`nt_for`. All three give bit-identical outputs."""
    tm = tiled_min()
    if tm is not None and max_count >= tm:
        ext.mmvq_f32_tiled(
            raw,
            qtype,
            expert_bytes,
            off_a,
            off_b,
            fused,
            x,
            nrows,
            tok,
            tok_start,
            y,
            grid,
            slots,
            *act,
        )
    elif max_count <= 4 and smallt_ok(x.device):
        ext.mmvq_f32_smallt(
            raw,
            qtype,
            expert_bytes,
            off_a,
            off_b,
            fused,
            x,
            nrows,
            tok,
            tok_start,
            y,
            grid,
            nt_for(max_count),
            slots,
            *act,
        )
    else:
        ext.mmvq_f32(
            raw,
            qtype,
            expert_bytes,
            off_a,
            off_b,
            fused,
            x,
            nrows,
            tok,
            tok_start,
            y,
            grid,
            nt_for(max_count),
            slots,
            *act,
        )


_H2D_RING = 4
_h2d_rings: dict[str, dict] = {}


def h2d_int32(a: np.ndarray, dev: torch.device) -> torch.Tensor:
    """``torch.from_numpy(a).to(dev)`` for a small int32 array without blocking the host.

    A pageable host-to-device copy is synchronous: the host waits until the stream has drained every queued
    expert fill and kernel before it can launch the call's kernels (~250 us per decode MoE call on a P40). The
    array goes through a ring of pinned buffers instead; a buffer is rewritten only after the event recorded
    behind its previous copy has completed, so a queued copy never reads a later host write.
    """
    if dev.type != "cuda":
        return torch.from_numpy(a).to(dev)
    ring = _h2d_rings.get(str(dev))
    if ring is None:
        ring = _h2d_rings[str(dev)] = {
            "i": 0,
            "bufs": [None] * _H2D_RING,
            "evs": [None] * _H2D_RING,
        }
    i = ring["i"]
    ring["i"] = (i + 1) % _H2D_RING
    ev = ring["evs"][i]
    if ev is not None:
        ev.synchronize()
    host = ring["bufs"][i]
    if host is None or host.numel() < a.size:
        host = ring["bufs"][i] = torch.empty(
            max(a.size, 4096), dtype=torch.int32, pin_memory=True
        )
    host[: a.size].numpy()[:] = a
    out = torch.empty(a.size, dtype=torch.int32, device=dev)
    out.copy_(host[: a.size], non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    ring["evs"][i] = ev
    return out


def resident_call(
    ext,
    le,
    pool,
    x,
    order: np.ndarray,
    bounds: np.ndarray,
    k: int,
    n_tokens: int,
    slots: list[int],
    w32: torch.Tensor,
    prec: str = "f32",
) -> torch.Tensor:
    """One-pass MoE for a call whose experts are all resident in the layer's cache (D3-4 Fix 1).

    One H2D carries the dispatch (token, router slot, group bounds), the inverse map and the cache slots; one fused
    gate/up launch and one down launch cover every unique expert; the slot-order combine kernel reduces the router
    slots. Per (token, expert) pair the MMVQ kernels compute exactly what the per-chunk path computes, and
    ``moe_combine_slot_f32`` mirrors the per-chunk slot combine bit for bit, so the output equals the chunked path's.
    Returns fp32 ``[n_tokens, H]``.
    """
    dev = x.device
    n = order.size
    nb = len(bounds)
    inv = np.full(n_tokens * k, -1, np.int64)
    inv[order] = np.arange(n)
    buf = h2d_int32(
        np.concatenate(
            [order // k, order % k, bounds, inv, np.asarray(slots, np.int64)]
        ).astype(np.int32),
        dev,
    )
    tok, tok_start = buf[:n], buf[2 * n : 2 * n + nb]
    pos = buf[2 * n + nb : 2 * n + nb + n_tokens * k]
    slots_t = buf[2 * n + nb + n_tokens * k :]
    mc = int(np.diff(bounds).max())
    nt = nt_for(mc)
    i, h = le.inter, le.hidden
    act = torch.empty(n, i, dtype=torch.float32, device=dev)
    y = torch.empty(n, h, dtype=torch.float32, device=dev)
    ident_ = ident(dev, n)
    qg, qd = QTYPE_IDS[le.gate.qtype], QTYPE_IDS[le.down.qtype]
    if prec == "f32":
        expert_f32(
            ext,
            pool,
            qg,
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            x,
            i,
            tok,
            tok_start,
            act,
            _grid(dev),
            mc,
            slots_t,
            *le.act.kernel_args(),
        )
        expert_f32(
            ext,
            pool,
            qd,
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            act,
            h,
            ident_,
            tok_start,
            y,
            _grid(dev),
            mc,
            slots_t,
        )
    elif prec == "q8":
        le.act.require_swiglu("the int8-activation MMVQ kernel")
        xq, xd = ext.quantize_act(x)
        ext.mmvq(
            pool,
            qg,
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            xq,
            xd,
            i,
            tok,
            tok_start,
            act,
            _grid(dev),
            nt,
            slots_t,
        )
        aq, ad = ext.quantize_act(act)
        ext.mmvq(
            pool,
            qd,
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            aq,
            ad,
            h,
            ident_,
            tok_start,
            y,
            _grid(dev),
            nt,
            slots_t,
        )
    else:
        raise ValueError(f"prec must be q8|f32, got {prec!r}")
    out = torch.empty(n_tokens, h, dtype=torch.float32, device=dev)
    load_combine().moe_combine_slot_f32(y, pos, w32, out)
    return out


def _chunk_dispatch(disp: Dispatch, c0: int, n: int):
    lo, hi = int(disp.bounds_h[c0]), int(disp.bounds_h[c0 + n])
    tok_idx = disp.tok[lo:hi]
    return (
        tok_idx,
        disp.bounds[c0 : c0 + n + 1] - lo,
        disp.slot[lo:hi].long(),
        tok_idx.long(),
    )


def expert_chunk(
    ext,
    le,
    raw,
    x,
    topk_ids,
    topk_w,
    staged,
    nt=8,
    ext_override=None,
    cache_slots=None,
    disp=None,
    c0=0,
    prec="q8",
    z_out=None,
):
    """Applies the staged experts to x via direct quantized GEMV; returns fp32 [T, H] partial output.

    raw: staged compact bytes (executor layout, len(staged) experts of le.expert_bytes each).
    disp/c0: optional :class:`Dispatch` of the whole call and the chunk's first expert index in it; without it the
    grouping is recomputed from ``topk_ids`` on the host (legacy path, one D2H sync per chunk).
    prec: ``"q8"`` (A2: int8 activations, DP4A) or ``"f32"`` (A3: fp32 activations, fp32 FMA, no activation quantization).
    z_out: optional call-level fp32 ``[T, k, H]`` buffer. When given, each (token, router slot) result ``y * w`` is written to
    ``z_out[token, slot]`` and nothing is returned; the caller reduces over slots once, so a token's output no longer depends
    on how the call's unique experts were split into chunks (i.e. on the other tokens' routing).
    """
    ext = ext_override or ext
    dev = x.device
    i, h = le.inter, le.hidden
    if disp is not None:
        tok_idx, tok_start, slots, toks = _chunk_dispatch(disp, c0, len(staged))
    else:
        tok_idx, tok_start, slots, toks = group_tokens(topk_ids, len(staged), staged)
    n_slots = tok_idx.numel()
    if n_slots == 0:
        return (
            None
            if z_out is not None
            else torch.zeros(x.shape[0], h, dtype=torch.float32, device=dev)
        )
    act = torch.empty(n_slots, i, dtype=torch.float32, device=dev)
    y = torch.empty(n_slots, h, dtype=torch.float32, device=dev)
    # the down kernel indexes activations by token id: slot s uses row s of the activations, so use identity token ids
    ident = torch.arange(n_slots, dtype=torch.int32, device=dev)
    if prec == "f32":
        ext.mmvq_f32(
            raw,
            QTYPE_IDS[le.gate.qtype],
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            x.float().contiguous(),
            i,
            tok_idx,
            tok_start,
            act,
            _grid(dev),
            nt,
            cache_slots,
            *le.act.kernel_args(),
        )
        ext.mmvq_f32(
            raw,
            QTYPE_IDS[le.down.qtype],
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            act,
            h,
            ident,
            tok_start,
            y,
            _grid(dev),
            nt,
            cache_slots,
        )
    elif prec == "q8":
        le.act.require_swiglu("the int8-activation MMVQ kernel")
        xq, xd = ext.quantize_act(x.float().contiguous())
        ext.mmvq(
            raw,
            QTYPE_IDS[le.gate.qtype],
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            xq,
            xd,
            i,
            tok_idx,
            tok_start,
            act,
            _grid(dev),
            nt,
            cache_slots,
        )
        aq, ad = ext.quantize_act(act)
        ext.mmvq(
            raw,
            QTYPE_IDS[le.down.qtype],
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            aq,
            ad,
            h,
            ident,
            tok_start,
            y,
            _grid(dev),
            nt,
            cache_slots,
        )
    else:
        raise ValueError(f"prec must be q8|f32, got {prec!r}")
    # deterministic reduction: (token, router slot) pairs are unique, so scatter has no atomics;
    # the per-token sum over slots then runs in a fixed order
    if z_out is not None:
        z_out[toks, slots] = y * topk_w[toks, slots].float().unsqueeze(1)
        return None
    z = torch.zeros(x.shape[0], topk_ids.shape[1], h, dtype=torch.float32, device=dev)
    z[toks, slots] = y * topk_w[toks, slots].float().unsqueeze(1)
    return z.sum(1)


def expert_call_chunk(
    ext, gext, le, raw, xf, disp, c0, n, act_all, y_all, ident, cache_slots=None, tm=16
):
    """Prefill: runs experts [c0, c0 + n) of the call's dispatch, writing into the call-level buffers.

    ``gext`` selects the tiled GEMM (experts with many assigned tokens); ``None`` uses the A3 MMVQ kernel. ``act_all`` [pairs, I] and ``y_all``
    [pairs, H] are slices-by-position of the whole call (no per-chunk allocation, no scatter buffer); the caller combines them once per layer.
    """
    lo, hi = int(disp.bounds_h[c0]), int(disp.bounds_h[c0 + n])
    if hi == lo:
        return
    i, h = le.inter, le.hidden
    tok_idx, tok_start = disp.tok[lo:hi], disp.bounds[c0 : c0 + n + 1] - lo
    act, y, idn = act_all[lo:hi], y_all[lo:hi], ident[: hi - lo]
    dev = xf.device
    qg, qd = QTYPE_IDS[le.gate.qtype], QTYPE_IDS[le.down.qtype]
    if gext is not None:
        le.act.require_swiglu("the grouped expert GEMM kernel")
        gext.moe_gemm_f32(
            raw,
            qg,
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            xf,
            i,
            tok_idx,
            tok_start,
            act,
            _grid(dev),
            cache_slots,
            tm,
        )
        gext.moe_gemm_f32(
            raw,
            qd,
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            act,
            h,
            idn,
            tok_start,
            y,
            _grid(dev),
            cache_slots,
            tm,
        )
    else:
        ext.mmvq_f32(
            raw,
            qg,
            le.expert_bytes,
            le.offsets[0],
            le.offsets[1],
            True,
            xf,
            i,
            tok_idx,
            tok_start,
            act,
            _grid(dev),
            8,
            cache_slots,
            *le.act.kernel_args(),
        )
        ext.mmvq_f32(
            raw,
            qd,
            le.expert_bytes,
            le.offsets[2],
            le.offsets[2],
            False,
            act,
            h,
            idn,
            tok_start,
            y,
            _grid(dev),
            8,
            cache_slots,
        )


def combine_legacy(cext, y_all, disp, w32, cid, n_tokens, h):
    """out[t] accumulated chunk by chunk in the per-chunk executor's order (``cid`` = chunk id of every (token, slot) pair, -1 if not routed here)."""
    out = torch.empty(n_tokens, h, dtype=torch.float32, device=y_all.device)
    cext.moe_combine_legacy_f32(y_all, disp.pos, w32, cid, out)
    return out


def combine_slot(cext, y_all, disp, w32, n_tokens, h):
    """out[t] = slot-order sum, bit-exact mirror of the executor's PASCAL_GGUF_MOE_SLOT_COMBINE reduction (see pascal_gguf_combine.cu)."""
    out = torch.empty(n_tokens, h, dtype=torch.float32, device=y_all.device)
    cext.moe_combine_slot_f32(y_all, disp.pos, w32, out)
    return out


def combine(gext, y_all, disp, w32, n_tokens, h):
    """out[t] = sum_j w[t, j] * y[pos(t, j)] in router-slot order (deterministic)."""
    out = torch.empty(n_tokens, h, dtype=torch.float32, device=y_all.device)
    gext.moe_combine_f32(y_all, disp.pos, w32, out)
    return out


def dense_dp4a(raw_rows: torch.Tensor, qtype: str, x: torch.Tensor) -> torch.Tensor:
    """Multiply by compact GGUF rows using 32-value Q8 activation groups.

    The caller supplies the actual tensor type, independent of file name and
    architecture. The result is fp32 and differs from unrounded activations.
    """
    if qtype not in QTYPE_IDS:
        raise ValueError(f"unsupported compact GGUF type {qtype}")
    if x.ndim < 1 or not x.is_floating_point() or not x.is_cuda:
        raise ValueError("expected CUDA floating point activations")
    if raw_rows.ndim != 2 or x.size(-1) == 0:
        raise ValueError("expected a matrix of raw rows and positive width")
    with torch.cuda.device(x.device):
        x2 = x.reshape(-1, x.size(-1)).float().contiguous()
        out = load().dense_dp4a(raw_rows, QTYPE_IDS[qtype], x2, _grid(x.device))
    return out.view(*x.shape[:-1], raw_rows.size(0))
