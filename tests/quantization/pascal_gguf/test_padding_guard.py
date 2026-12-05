# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The pascal_gguf unsafe-padding refusal (D2 gap G2).

CUDA-graph padding rows are only safe because ``VLLM_MOE_SKIP_PADDING``
(default ``"1"``) marks them so the expert executor skips their ids. With it
off, a padded row routes on stale hidden states: spurious experts pollute the
expert-cache LRU and a non-finite stale row trips the finite-weights check,
killing the step for every co-batched request. The config must refuse that
mode unless ``PASCAL_GGUF_ALLOW_UNSAFE_PADDING=1``.
"""

import logging

import pytest

from vllm.model_executor.layers.quantization.pascal_gguf.quant_config import (
    PascalGgufConfig,
)


def _make_config() -> PascalGgufConfig:
    return PascalGgufConfig(gguf_path="/nonexistent.gguf")


def test_unset_env_takes_the_documented_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A guard that string-compared ('!= \\'1\\'') would refuse the UNSET env.

    The documented default is allow; the UNSET environment must pass.
    """
    monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
    monkeypatch.delenv("PASCAL_GGUF_ALLOW_UNSAFE_PADDING", raising=False)
    _make_config()


def test_refuses_when_padding_unmarked_and_not_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    monkeypatch.delenv("PASCAL_GGUF_ALLOW_UNSAFE_PADDING", raising=False)
    with pytest.raises(ValueError, match="PASCAL_GGUF_ALLOW_UNSAFE_PADDING"):
        _make_config()


@pytest.mark.parametrize("skip_padding", ["1", "2"])
def test_allows_default_and_marked_modes(
    monkeypatch: pytest.MonkeyPatch, skip_padding: str
) -> None:
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", skip_padding)
    monkeypatch.delenv("PASCAL_GGUF_ALLOW_UNSAFE_PADDING", raising=False)
    _make_config()


def test_allows_unsafe_padding_with_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    monkeypatch.setenv("PASCAL_GGUF_ALLOW_UNSAFE_PADDING", "1")
    with caplog.at_level(logging.WARNING, logger="vllm.model_executor.layers"
                       ".quantization.pascal_gguf.quant_config"):
        _make_config()
    assert any("VLLM_MOE_SKIP_PADDING=0" in r.message for r in caplog.records)


def test_guard_uses_the_dynamic_envs_accessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal must track the env at construction, not import time."""
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    _make_config()
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    monkeypatch.delenv("PASCAL_GGUF_ALLOW_UNSAFE_PADDING", raising=False)
    with pytest.raises(ValueError, match="VLLM_MOE_SKIP_PADDING=1"):
        _make_config()
