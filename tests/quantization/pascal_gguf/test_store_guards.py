# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-store guards on the CPU: swap prefetch entries never outlive their call, and PASCAL_GGUF_PIN_MMAP
registers whole pages once and rolls back on failure (cudart stubbed)."""

import gc
import logging
import mmap
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as ES
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import GgufModel

from . import gguf_synth as S

CPU = torch.device("cpu")
PAGE = mmap.PAGESIZE


# --- C3: swap prefetch entries ---


def _cpu_executor(tmp_path, monkeypatch):
    for var in (
        "PASCAL_GGUF_FULL_RESIDENT",
        "PASCAL_GGUF_STATIC_RESIDENT",
        "PASCAL_GGUF_CACHE_SLOTS",
        "PASCAL_GGUF_RESIDENCY",
    ):
        monkeypatch.delenv(var, raising=False)
    rng = np.random.default_rng(5)
    m = GgufModel(
        S.write_gguf(tmp_path / "w.gguf", S.ernie_meta(), S.ernie_tensors(rng))
    )
    store = ES.ExpertStore(m, 3, layers=[1, 2], activation=ES.SWIGLU)
    return ES.StreamedExpertExecutor(store, CPU, workspace_experts=2)


@pytest.mark.parametrize(
    ("pending", "layer"), [({2: "for 2"}, 2), ({2: "for 2"}, 1), ({1: "a", 2: "b"}, 1)]
)
def test_swap_call_routing_no_expert_drops_every_prefetch(
    tmp_path, monkeypatch, pending, layer
):
    """A call with no routed expert must still take the pending prefetch: left behind, a later call of that layer
    would read a buffer half another layer's prefetch has since refilled."""
    ex = _cpu_executor(tmp_path, monkeypatch)
    ex._swap = True
    ex._pf_entry = {lyr: (0, {}, tag) for lyr, tag in pending.items()}
    x = torch.randn(2, S.H)
    ids = torch.full((2, 3), -1, dtype=torch.int32)
    out = ex.run(layer, x, ids, torch.full((2, 3), 1 / 3))
    assert ex._pf_entry == {}
    assert torch.equal(out, torch.zeros_like(x))


class _Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


@pytest.mark.parametrize("cuda", [False, True])
def test_take_prefetch_returns_only_this_layers_entry(monkeypatch, cuda):
    ex = object.__new__(ES.StreamedExpertExecutor)
    ex._cuda, ex.device = cuda, CPU
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    ex._pf_entry = {}
    assert ex._take_prefetch(3) is None
    ex._pf_entry = {3: (1, {7: 0}, "ev3"), 5: (0, {9: 0}, "ev5")}
    assert ex._take_prefetch(3) == (1, {7: 0}, "ev3")
    assert (
        ex._pf_entry == {}
    )  # the entry for layer 5 was not consumed by its own call: dropped
    # every dropped or taken copy is waited for (it read that layer's homes)
    assert sorted(stream.waited) == (["ev3", "ev5"] if cuda else [])
    ex._pf_entry = {5: (0, {9: 0}, "ev5")}
    assert ex._take_prefetch(4) is None  # another layer's prefetch is never handed out
    assert ex._pf_entry == {}


# --- C4: PASCAL_GGUF_PIN_MMAP registration ---


class FakeCudart:
    def __init__(self, fail_on=None):
        self.fail_on, self.calls = fail_on, 0
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []

    def cudaHostRegister(self, ptr, size, flags):
        self.calls += 1
        if self.calls == self.fail_on:
            return 1  # cudaErrorInvalidValue
        assert ptr % PAGE == 0 and size % PAGE == 0, (ptr, size)
        for p, n in self.registered.items():  # no page registered twice
            assert ptr + size <= p or p + n <= ptr, (ptr, size, p, n)
        self.registered[ptr] = size
        return 0

    def cudaHostUnregister(self, ptr):
        self.unregistered.append(ptr)
        self.registered.pop(ptr)
        return 0

    def cudaGetLastError(self):
        return 0


class _Owner:  # stands in for the GgufModel that owns the mapping (weakly referenceable)
    pass


def _fake_store(n_layers=3, gap=0):
    """Layers of gate/up/down matrices laid out back to back at 32-byte alignment in one buffer (as in a GGUF file),
    so neighbouring matrices share pages; ``gap`` bytes separate the layers."""
    sizes = [5000, 3000, 7000]
    per_layer = sum(sizes) + gap
    buf = np.zeros(n_layers * per_layer + 3 * PAGE, dtype=np.uint8)
    base = (-buf.ctypes.data) % PAGE + 32  # start 32 bytes into a page
    owner = _Owner()
    src = SimpleNamespace(_model=owner)
    layers, off = {}, base
    for layer in range(n_layers):
        mats = []
        for n in sizes:
            mats.append(ES.ExpertMatrix("Q8_0", 1, 32, n, buf[off : off + n], src))
            off += n
        off += gap
        layers[layer] = SimpleNamespace(gate=mats[0], up=mats[1], down=mats[2])
    return SimpleNamespace(layers=layers), owner, buf


def _executor(store, layers):
    ex = object.__new__(ES.StreamedExpertExecutor)
    ex.layers, ex._pinned_src = layers, None
    return ex


def _covered(cudart):
    pages: set[int] = set()
    for p, n in cudart.registered.items():
        pages.update(range(p, p + n, PAGE))
    return pages


def test_pin_registers_whole_pages_once_and_covers_every_matrix(monkeypatch):
    store, owner, buf = _fake_store(gap=3 * PAGE)
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    _executor(store, [0, 1])._pin_mapped_experts(store)
    _executor(store, [1, 2])._pin_mapped_experts(
        store
    )  # second executor on the same model: layer 1 is skipped
    pages = _covered(cudart)
    for le in store.layers.values():
        for m in (le.gate, le.up, le.down):
            a = m.raw.ctypes.data
            assert set(range(a // PAGE * PAGE, a + m.raw.nbytes, PAGE)) <= pages
    assert (
        len(cudart.registered) == 3
    )  # one merged range per layer (the gap keeps layers apart)
    assert set(owner._cuda_registered) == {
        (p, p + n) for p, n in cudart.registered.items()
    }


@pytest.mark.parametrize("fail_on", [1, 2, 3])
def test_pin_failure_rolls_back_every_registration_of_the_call(
    monkeypatch, caplog, fail_on
):
    store, owner, buf = _fake_store(gap=3 * PAGE)
    cudart = FakeCudart(fail_on=fail_on)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    ex = _executor(store, [0, 1, 2])
    with caplog.at_level(logging.WARNING):
        ex._pin_mapped_experts(store)
    assert ex._pinned_src is None  # staged path kept
    assert "direct cache fills off" in caplog.text
    assert cudart.calls == fail_on
    assert (
        len(cudart.unregistered) == fail_on - 1
    )  # every successful registration undone
    assert cudart.registered == {}
    assert owner._cuda_registered == {}
    # the finalizers were detached: collecting the model unregisters nothing more
    del owner, store
    gc.collect()
    assert len(cudart.unregistered) == fail_on - 1


def test_pin_failure_keeps_earlier_calls_registrations(monkeypatch):
    store, owner, buf = _fake_store(gap=3 * PAGE)
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    _executor(store, [0])._pin_mapped_experts(store)
    kept = dict(cudart.registered)
    cudart.fail_on = cudart.calls + 2
    ex = _executor(store, [1, 2])
    ex._pin_mapped_experts(store)
    assert ex._pinned_src is None
    assert cudart.registered == kept and set(owner._cuda_registered) == {
        (p, p + n) for p, n in kept.items()
    }
    del owner, store
    gc.collect()  # the model's own registrations are released with it
    assert cudart.registered == {}


def test_page_ranges_merge_shared_pages_only():
    buf = np.zeros(8 * PAGE, dtype=np.uint8)
    b = (-buf.ctypes.data) % PAGE
    a0 = buf[b + 32 : b + 100]  # page 0
    a1 = buf[b + 200 : b + PAGE + 10]  # pages 0-1: shares page 0 with a0
    a2 = buf[b + 2 * PAGE : b + 3 * PAGE]  # page 2: touches, does not overlap
    p0 = buf.ctypes.data + b
    assert ES._page_ranges([a2, a0, a1]) == [
        (p0, p0 + 2 * PAGE),
        (p0 + 2 * PAGE, p0 + 3 * PAGE),
    ]
    assert ES._subtract_ranges(
        [(0, 10 * PAGE)], [(2 * PAGE, 3 * PAGE), (5 * PAGE, 12 * PAGE)]
    ) == [
        (0, 2 * PAGE),
        (3 * PAGE, 5 * PAGE),
    ]
