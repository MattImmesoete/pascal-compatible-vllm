# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``PASCAL_GGUF_CACHE_SLOTS``: one count, or one per CUDA device index, and the ``auto`` sizing (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as ES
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


# --- PASCAL_GGUF_CACHE_SLOTS=auto (StreamedExpertExecutor._auto_slots) ---
MIB = 1 << 20
EB = 1 * MIB  # bytes of one expert in each of the two fake layers
E = 16  # experts per layer


def _auto(monkeypatch, fit, residency=None, writeback=None, partial=None, e=(E, E)):
    """``_auto_slots`` on a fake 2-layer store whose free memory holds exactly ``fit`` slots per layer."""
    for var in (
        "PASCAL_GGUF_RESIDENCY",
        "PASCAL_GGUF_SWAP_WRITEBACK",
        "PASCAL_GGUF_PARTIAL_SLOTS",
    ):
        monkeypatch.delenv(var, raising=False)
    if residency:
        monkeypatch.setenv("PASCAL_GGUF_RESIDENCY", residency)
    if writeback:
        monkeypatch.setenv("PASCAL_GGUF_SWAP_WRITEBACK", writeback)
    if partial:
        monkeypatch.setenv("PASCAL_GGUF_PARTIAL_SLOTS", str(partial))
    # explicit KV reserve of 1 MiB, no headroom, no fp32 weight cache: budget = free - kv - staging
    monkeypatch.setenv("PASCAL_GGUF_KV_RESERVE_MIB", "1")
    monkeypatch.setenv("PASCAL_GGUF_HEADROOM_MIB", "0")
    monkeypatch.setenv("PASCAL_F32_WEIGHT_CACHE", "0")
    staging = 2 * 8 * EB
    per_slot = 2 * EB
    free = MIB + staging + fit * per_slot + per_slot // 2  # half a slot left over
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (free, 4 * free)
    )
    store = SimpleNamespace(
        layers={
            i: SimpleNamespace(expert_bytes=EB, num_experts=n) for i, n in enumerate(e)
        }
    )
    ex = object.__new__(ES.StreamedExpertExecutor)
    ex.layers = sorted(store.layers)
    return ex._auto_slots(store, torch.device("cuda:0"))


def test_auto_slots_host_backed_all_fit_takes_every_expert_no_spares(monkeypatch):
    assert _auto(monkeypatch, fit=100) == E
    assert _auto(monkeypatch, fit=E) == E
    # PARTIAL_SLOTS only applies when not every expert fits
    assert _auto(monkeypatch, fit=100, partial=4) == E


@pytest.mark.parametrize("writeback", [None, "async", "sync"])
def test_auto_slots_swap_all_fit_stays_below_the_expert_count(monkeypatch, writeback):
    slots = _auto(monkeypatch, fit=100, residency="swap", writeback=writeback)
    # one expert per layer keeps a pinned host home: _check_swap needs 0 < slots < e_min (and > the spares)
    assert slots == E - 1
    assert ES.SWAP_SPARES < slots < E
    # the smallest layer bounds swap
    assert _auto(monkeypatch, fit=100, residency="swap", e=(E, 12)) == 11


@pytest.mark.parametrize("residency", [None, "swap"])
def test_auto_slots_partial_fit_is_unchanged(monkeypatch, residency):
    assert _auto(monkeypatch, fit=12, residency=residency) == 12
    assert _auto(monkeypatch, fit=12, residency=residency, partial=10) == 10
    assert _auto(monkeypatch, fit=12, residency=residency, partial=20) == 12


@pytest.mark.parametrize("fit", [1, ES.SWAP_SPARES])
def test_auto_slots_host_backed_takes_a_few_slots(monkeypatch, fit):
    assert _auto(monkeypatch, fit=fit) == fit


def test_auto_slots_refuses_what_cannot_start(monkeypatch):
    with pytest.raises(ValueError, match="only 0 slots fit"):
        _auto(monkeypatch, fit=0)
    with pytest.raises(ValueError, match="swap needs more than its 8 spare slots"):
        _auto(monkeypatch, fit=ES.SWAP_SPARES, residency="swap")
    # sync write-back keeps no spare slots: one slot is enough
    assert _auto(monkeypatch, fit=1, residency="swap", writeback="sync") == 1
