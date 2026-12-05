# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing hints for expert prefetch (``PASCAL_GGUF_SWAP_PREFETCH``).

A model that can score the next MoE layer's router early (from this layer's input) publishes the experts it expects
that layer to pick into a static device buffer, inside the decode graph. The expert executor reads the buffer in the
host readback it does anyway, and copies the hinted experts that are not resident to the device while the current
layer computes. The model needs only :func:`publish`; everything else lives in the executor.
"""

import os

import torch

ROWS = 16  # decode-sized calls only
WIDTH = 20  # candidates per token, best first

_BUFFERS: dict[int, torch.Tensor] = {}


def budget() -> int:
    """Experts prefetched per layer call (0 = off)."""
    return int(os.environ.get("PASCAL_GGUF_SWAP_PREFETCH", "0") or 0)


def publish(target_layer: int, candidates: torch.Tensor) -> None:
    """Records ``candidates`` (``[T, >=WIDTH]`` int expert ids, best first) as the hint for ``target_layer``.

    Call before the current layer's experts run. Calls with more than ``ROWS`` tokens publish nothing. The buffer is
    allocated by an eager call, so a graph capture that finds none skips publishing (its warm-up runs eagerly first).
    """
    t = candidates.shape[0]
    if t > ROWS:
        return
    buf = _BUFFERS.get(target_layer)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return
        buf = _BUFFERS[target_layer] = torch.full(
            (ROWS, WIDTH), -1, dtype=torch.int32, device=candidates.device
        )
    buf[:t].copy_(candidates[:, :WIDTH])


def hint(target_layer: int) -> torch.Tensor | None:
    return _BUFFERS.get(target_layer)
