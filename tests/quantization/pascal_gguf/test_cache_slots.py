# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``PASCAL_GGUF_CACHE_SLOTS``: one count, or one per CUDA device index (CPU)."""

import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf.quant_config import (
    PascalGgufConfig,
    parse_cache_slots,
)
from vllm.model_executor.layers.quantization.pascal_gguf.runtime import (
    slots_for_device,
)


def test_one_count_stays_an_int():
    assert parse_cache_slots("192") == parse_cache_slots(192) == 192
    assert slots_for_device(192, torch.device("cuda:2")) == 192


def test_one_count_per_device(monkeypatch):
    monkeypatch.setenv("PASCAL_GGUF_CACHE_SLOTS", "320,180,170")
    config = PascalGgufConfig("unused.gguf")
    assert config.expert_cache_slots == (320, 180, 170)
    hash(config.expert_cache_slots)  # part of the runtime's cache key
    got = [
        slots_for_device(config.expert_cache_slots, torch.device(f"cuda:{i}"))
        for i in range(3)
    ]
    assert got == [320, 180, 170]
    with pytest.raises(ValueError, match="none for cuda:3"):
        slots_for_device(config.expert_cache_slots, torch.device("cuda:3"))


@pytest.mark.parametrize("bad", ["", "1,,2", "-1", "3,-2", "many"])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        parse_cache_slots(bad)
