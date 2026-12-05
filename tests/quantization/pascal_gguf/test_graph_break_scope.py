# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The segmented streamed-GGUF graph breaks only at its own ops (CPU)."""

import pytest

from vllm.compilation import breakable_cudagraph as bcg
from vllm.model_executor.layers.quantization.pascal_gguf.graph_break import (
    eager_break,
)


class _Capture(bcg.BreakableCUDAGraphCapture):
    """A capture that is "recording" without touching CUDA."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._capturing = True
        self.broken: list = []

    def add_eager(self, fn):
        self.broken.append(fn)
        return fn()


@pytest.fixture
def breakable(monkeypatch):
    monkeypatch.setattr(bcg, "is_breakable_cudagraph_enabled", lambda: True)
    monkeypatch.setattr(bcg, "is_forward_context_available", lambda: False)
    calls: list[str] = []

    @bcg.eager_break_during_capture
    def decorated() -> None:
        calls.append("decorated")

    @eager_break(lambda: calls.append("stub"))
    def streamed() -> None:
        calls.append("streamed")

    return decorated, streamed, calls


@pytest.mark.parametrize("break_decorated, expected", [(True, 1), (False, 0)])
def test_decorated_ops_break_only_when_the_capture_asks(
    monkeypatch, breakable, break_decorated, expected
):
    decorated, _, calls = breakable
    capture = _Capture(break_decorated_ops=break_decorated)
    monkeypatch.setattr(
        bcg.BreakableCUDAGraphCapture._tls, "active", capture, raising=False
    )
    decorated()
    assert len(capture.broken) == expected
    assert calls == ["decorated"]


def test_streamed_ops_break_regardless(monkeypatch, breakable):
    _, streamed, calls = breakable
    capture = _Capture(break_decorated_ops=False)
    monkeypatch.setattr(
        bcg.BreakableCUDAGraphCapture._tls, "active", capture, raising=False
    )
    streamed()
    assert len(capture.broken) == 1
    assert calls == ["stub"]  # the real op never runs during capture


def test_default_capture_keeps_upstream_behaviour():
    assert bcg.BreakableCUDAGraphCapture().break_decorated_ops is True
