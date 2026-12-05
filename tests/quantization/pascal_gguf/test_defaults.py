# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Architecture defaults and ``PASCAL_GGUF_CACHE_SLOTS=auto`` of the Pascal GGUF path (no GPU needed)."""

import os
from pathlib import Path

import pytest

from vllm.model_executor.layers.quantization.pascal_gguf import defaults
from vllm.model_executor.layers.quantization.pascal_gguf.expert_store import (
    AUTO_SLOTS,
    DEFAULT_SWAP_PROFILE,
)
from vllm.model_executor.layers.quantization.pascal_gguf.quant_config import (
    parse_cache_slots,
)


def test_ernie_defaults_fill_only_unset(monkeypatch):
    monkeypatch.setattr(defaults, "architecture_of", lambda path: "ernie5_5")
    env = {"PASCAL_GGUF_A2_PREC": "q8", "PASCAL_GGUF_CACHE_SLOTS": "100"}
    applied = defaults.apply("x.gguf", env)
    assert (
        env["PASCAL_GGUF_A2_PREC"] == "q8" and env["PASCAL_GGUF_CACHE_SLOTS"] == "100"
    )  # never overridden
    assert (
        "PASCAL_GGUF_A2_PREC" not in applied
        and "PASCAL_GGUF_CACHE_SLOTS" not in applied
    )
    assert (
        env["PASCAL_GGUF_RESIDENCY"] == "swap" and env["PASCAL_GGUF_EXPAND"] == "mmvq"
    )
    assert env["PASCAL_GGUF_SWAP_PROFILE"] == DEFAULT_SWAP_PROFILE and os.path.isabs(
        DEFAULT_SWAP_PROFILE
    )
    assert os.path.exists(DEFAULT_SWAP_PROFILE)


def test_qwen4exp_defaults_fill_only_unset(monkeypatch):
    monkeypatch.setattr(defaults, "architecture_of", lambda path: "qwen4exp")
    env = {"PASCAL_GGUF_CACHE_SLOTS": "128"}
    applied = defaults.apply("x.gguf", env)
    assert (
        env["PASCAL_GGUF_CACHE_SLOTS"] == "128"
        and "PASCAL_GGUF_CACHE_SLOTS" not in applied
    )
    assert (
        env["PASCAL_GGUF_PARTIAL_SLOTS"] == "96" and env["PASCAL_GGUF_A2_PREC"] == "f32"
    )
    assert (
        "PASCAL_GGUF_RESIDENCY" not in env and "PASCAL_GGUF_PIN_MMAP" not in env
    )  # no pinned host RAM by default
    env = {}
    defaults.apply("x.gguf", env)
    assert env["PASCAL_GGUF_CACHE_SLOTS"] == "auto"


def test_other_architectures_untouched(monkeypatch):
    for arch in ("qwen35", None):
        monkeypatch.setattr(defaults, "architecture_of", lambda path, a=arch: a)
        env: dict[str, str] = {}
        assert defaults.apply("x.gguf", env) == [] and env == {}


def test_parse_auto_slots():
    assert parse_cache_slots("auto") == AUTO_SLOTS == -1
    assert parse_cache_slots("330,192,184") == (330, 192, 184)
    with pytest.raises(ValueError):
        parse_cache_slots("-3")


def test_packaged_profile_shape():
    import json

    counts = json.loads(Path(DEFAULT_SWAP_PROFILE).read_text())["counts"]
    assert len(counts) == 42 and all(len(v) == 512 for v in counts.values())


def test_host_memory_preflight(monkeypatch):
    import torch

    from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as es

    dev = torch.device("cpu")
    monkeypatch.delenv("PASCAL_GGUF_SKIP_HOST_CHECK", raising=False)
    monkeypatch.setattr(es, "_available_host_bytes", lambda: 10 << 30)
    es._check_host_memory(4 << 30, dev)
    with pytest.raises(RuntimeError, match="pinned host RAM"):
        es._check_host_memory(9 << 30, dev)  # fits, but not with the margin
    monkeypatch.setenv("PASCAL_GGUF_SKIP_HOST_CHECK", "1")
    es._check_host_memory(64 << 30, dev)
    monkeypatch.delenv("PASCAL_GGUF_SKIP_HOST_CHECK")
    monkeypatch.setattr(es, "_available_host_bytes", lambda: None)
    es._check_host_memory(64 << 30, dev)  # unknown availability: do not block
