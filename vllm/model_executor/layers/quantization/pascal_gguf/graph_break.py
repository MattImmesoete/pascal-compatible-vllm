# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture break points for the host-driven streamed ops (opt-in).

With ``PASCAL_GGUF_SEGMENTED_GRAPH=1`` the FULL decode capture is driven by a
:class:`BreakableCUDAGraphCapture`. The streamed expert call and the PLE gather
read router ids on the host, so each ends the current graph segment, runs
eagerly (also on every replay) and resumes capture. Everything else, including
GDN/QSA, stays inside graph segments under the FULL-mode attention metadata.
"""

import functools
from collections.abc import Callable
from typing import Any, TypeVar

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
import os

from vllm.utils.torch_utils import weak_ref_tensor

F = TypeVar("F", bound=Callable[..., Any])


_STREAMED_GGUF_IN_USE = False


def mark_streamed_gguf_in_use() -> None:
    """Records that this process built a model with the streamed-GGUF quant method."""
    global _STREAMED_GGUF_IN_USE
    _STREAMED_GGUF_IN_USE = True


def streamed_gguf_in_use() -> bool:
    return _STREAMED_GGUF_IN_USE


def segmented_graph_opt_in() -> bool:
    """Whether the ``PASCAL_GGUF_SEGMENTED_GRAPH`` opt-in applies here (F5).

    The single authority for both readers (``cudagraph_utils`` capture side and
    the streamed MoE/PLE call side), re-read at call time, never cached at
    import: an env change between import and capture can no longer split them.

    Honoured on any GPU architecture, but only in a process whose model uses the
    streamed-GGUF quant method: the segmented capture replaces the plain capture
    for the whole model, so a stale flag must not change capture for other models.
    Truthy values: set and not ``""``/``"0"``.
    """
    v = os.environ.get("PASCAL_GGUF_SEGMENTED_GRAPH")
    return v not in (None, "", "0") and _STREAMED_GGUF_IN_USE


def eager_break(stub: Callable[..., None]) -> Callable[[F], F]:
    """Makes a function a break point; it must write into caller-provided buffers.

    Capture records kernels without running them, so tensors read at that moment
    hold stale pool memory. The real function therefore never runs during
    capture: ``stub`` (same arguments) makes the buffers safe and the function
    is recorded for replay only.

    The breakable-capture decoration is always applied (F5): the wrapper is a
    no-op whenever no :class:`BreakableCUDAGraphCapture` is capturing, so
    decorating unconditionally defers the opt-in decision to capture time
    instead of an import-time env snapshot.
    """

    def decorate(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any) -> Any:
            capture = BreakableCUDAGraphCapture.current()
            if capture is None or not capture._capturing:
                return fn(*args)
            weak = tuple(
                weak_ref_tensor(a) if isinstance(a, torch.Tensor) else a for a in args
            )
            first = [True]

            def run() -> None:
                if first[0]:
                    first[0] = False
                    stub(*weak)
                else:
                    fn(*weak)

            return capture.add_eager(run)

        return wrapper  # type: ignore[return-value]

    return decorate
