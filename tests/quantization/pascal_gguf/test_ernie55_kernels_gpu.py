# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IQ3_XXS and SiTU in the MMVQ kernels and the executor, on a real GPU.

Run with exactly one visible GPU (sm_61 or newer)::

    PASCAL_GGUF_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=<one uuid> pytest test_ernie55_kernels_gpu.py

``PASCAL_GGUF_TEST_FAKE=1`` rehearses the *test code* on the CPU against the torch stand-in extension; it proves
nothing about the kernels.
"""

import os

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as ES
from vllm.model_executor.layers.quantization.pascal_gguf import mmvq_cuda as MV
from vllm.model_executor.layers.quantization.pascal_gguf import prefetch_hint
from vllm.model_executor.layers.quantization.pascal_gguf.expand_cuda import (
    INT8_ACT_QTYPES,
    QTYPE_IDS,
)
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import GgufModel
from vllm.model_executor.layers.quantization.pascal_gguf.quants import (
    FORMATS,
    dequantize,
)

from . import gguf_synth as S
from .test_ernie55_executor_wiring import FakeExt, _fake_mmvq
from .test_iq3_xxs_decode import _all_pattern_blocks

FAKE = os.environ.get("PASCAL_GGUF_TEST_FAKE") == "1"
GPU = os.environ.get("PASCAL_GGUF_GPU_TESTS") == "1" and torch.cuda.is_available()
pytestmark = pytest.mark.skipif(
    not (GPU or FAKE), reason="set PASCAL_GGUF_GPU_TESTS=1 with one visible GPU"
)
DEV = torch.device("cpu" if FAKE else "cuda:0")
SITU = ES.ExpertActivation("situ", 4.0, 25.0)
QTYPES = list(QTYPE_IDS)


class _FakeAll(FakeExt):
    """Adds the int8-activation entry points to the stand-in."""

    def quantize_act(self, x):
        g = x.reshape(x.shape[0], -1, 32)
        d = g.abs().amax(-1) / 127.0
        q = (
            torch.where(d[..., None] > 0, g / d[..., None], torch.zeros_like(g))
            .round()
            .to(torch.int8)
        )
        return q.reshape(x.shape), d

    def mmvq(
        self,
        raw,
        qtype,
        eb,
        off_a,
        off_b,
        fused,
        xq,
        xd,
        nrows,
        tok,
        starts,
        y,
        grid,
        nt,
        slots,
    ):
        x = (xq.reshape(xq.shape[0], -1, 32).float() * xd[..., None]).reshape(xq.shape)
        self._run(
            "q8",
            raw,
            qtype,
            eb,
            off_a,
            off_b,
            fused,
            x,
            nrows,
            tok,
            starts,
            y,
            grid,
            slots,
        )


@pytest.fixture(scope="module")
def ext():
    if FAKE:
        return _FakeAll()
    assert torch.cuda.device_count() == 1, "run with exactly one visible GPU"
    tree = os.path.abspath(__file__).split("/tests/")[0]
    assert MV._SRC.startswith(tree + "/"), (
        f"testing a different tree: {MV._SRC} is not under {tree}"
    )
    return MV.load()


class Pool:
    """``n_exp`` synthetic experts (gate | up | down per expert) with ``inter`` x ``hidden`` matrices."""

    def __init__(self, gate_q, down_q, n_exp, inter, hidden, seed):
        rng = np.random.default_rng(seed)
        self.gate_q, self.down_q, self.inter, self.hidden = (
            gate_q,
            down_q,
            inter,
            hidden,
        )
        mats = []
        for q, n, k in (
            (gate_q, inter, hidden),
            (gate_q, inter, hidden),
            (down_q, hidden, inter),
        ):
            nb = n * (k // FORMATS[q].block_size)
            blocks = []
            for _ in range(n_exp):
                b = S.random_blocks(rng, q, nb)
                if (
                    q == "IQ3_XXS" and nb >= 8
                ):  # every grid index / sign pattern / scale somewhere in the matrix
                    cover = _all_pattern_blocks(rng, min(nb, 512))
                    b[: cover.shape[0]] = cover
                blocks.append(b.reshape(-1))
            mats.append(blocks)
        sizes = [mats[i][0].size for i in range(3)]
        self.offsets = (0, sizes[0], sizes[0] + sizes[1])
        self.eb = sum(sizes)
        raw = np.concatenate(
            [np.concatenate([mats[i][e] for i in range(3)]) for e in range(n_exp)]
        )
        self.raw = torch.from_numpy(raw).to(DEV)

    def matrix(self, e, which):
        q, n, k = (
            (self.gate_q, self.inter, self.hidden),
            (self.gate_q, self.inter, self.hidden),
            (self.down_q, self.hidden, self.inter),
        )[which]
        nbytes = n * (k // FORMATS[q].block_size) * FORMATS[q].type_size
        s = e * self.eb + self.offsets[which]
        return dequantize(
            q, self.raw[s : s + nbytes].cpu().reshape(-1, FORMATS[q].type_size)
        ).reshape(n, k)


def call_plan(counts, t, seed):
    rng = np.random.default_rng(seed)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    tok = np.concatenate(
        [rng.choice(t, c, replace=False) for c in counts] + [np.empty(0, int)]
    ).astype(np.int32)
    return torch.from_numpy(tok).to(DEV), torch.from_numpy(starts).to(DEV)


def run_kernel(ext, name, pool, x, fused, counts, tok, starts, slots, act=None, nt=8):
    q = pool.gate_q if fused else pool.down_q
    off_a, off_b = (
        (pool.offsets[0], pool.offsets[1])
        if fused
        else (pool.offsets[2], pool.offsets[2])
    )
    nrows = pool.inter if fused else pool.hidden
    y = torch.full((int(starts[-1]), nrows), float("nan"), device=DEV)
    extra = act.kernel_args() if act is not None else ()
    head = (pool.raw, QTYPE_IDS[q], pool.eb, off_a, off_b, fused)
    tail = (nrows, tok, starts, y, MV._grid(DEV))
    if name == "q8":
        xq, xd = ext.quantize_act(x)
        ext.mmvq(*head, xq, xd, *tail, nt, slots)
    elif name == "f32":
        ext.mmvq_f32(*head, x, *tail, nt, slots, *extra)
    elif name == "tiled":
        ext.mmvq_f32_tiled(*head, x, *tail, slots, *extra)
    else:
        ext.mmvq_f32_smallt(*head, x, *tail, nt, slots, *extra)
    return y


def oracle(pool, x, fused, counts, tok, starts, slots, act):
    out = torch.zeros(
        int(starts[-1]), pool.inter if fused else pool.hidden, dtype=torch.float64
    )
    xd = x.cpu().double()
    for e in range(len(counts)):
        t0, t1 = int(starts[e]), int(starts[e + 1])
        if t1 == t0:
            continue
        src = int(slots[e]) if slots is not None else e
        xe = xd[tok[t0:t1].cpu().long()]
        a = xe @ pool.matrix(src, 0 if fused else 2).double().t()
        if fused:
            b = xe @ pool.matrix(src, 1).double().t()
            a = act.apply(a, b)
        out[t0:t1] = a
    return out


def assert_close(y, ref, what):
    y = y.cpu().double()
    assert torch.isfinite(y).all(), f"{what}: unwritten or non-finite outputs"
    err = float((y - ref).norm() / ref.norm().clamp_min(1e-30))
    assert err < 2e-5, f"{what}: rel-L2 {err:.2e} vs the float64 oracle"


def inputs(t, k, scale, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(t, k, generator=g) * scale).to(DEV)


# --------------------------------------------------------------------------- B: against a float64 oracle
@pytest.mark.parametrize("scale", [1.0, 0.003])
@pytest.mark.parametrize("act", [ES.SWIGLU, SITU], ids=lambda a: a.name)
@pytest.mark.parametrize("gate_q", QTYPES)
def test_full_size_expert_against_oracle(ext, gate_q, act, scale):
    """K = N = 2048 (ERNIE's expert shape), fused and unfused, every fp32 kernel."""
    if FAKE and (gate_q != "IQ3_XXS" or scale != 1.0):
        pytest.skip("rehearsal runs one combination")
    down_q = (
        "IQ4_XS" if gate_q in INT8_ACT_QTYPES else gate_q
    )  # new formats also as the down matrix
    pool = Pool(gate_q, down_q, 2, 2048, 2048, QTYPE_IDS[gate_q])
    counts = [3, 1]
    tok, starts = call_plan(counts, 4, 1)
    for fused in (True, False):
        x = inputs(4, 2048, scale, 11)
        ref = oracle(pool, x, fused, counts, tok, starts, None, act)
        for name, nt in (
            ("f32", 8),
            ("f32", 1),
            ("tiled", 8),
            ("smallt", 4),
            ("smallt", 1),
        ):
            y = run_kernel(
                ext,
                name,
                pool,
                x,
                fused,
                counts,
                tok,
                starts,
                None,
                act if fused else None,
                nt,
            )
            assert_close(
                y,
                ref,
                f"{gate_q} {act.name} {name} nt={nt} fused={fused} scale={scale}",
            )


@pytest.mark.parametrize("gate_q", sorted(INT8_ACT_QTYPES, key=QTYPE_IDS.get))
def test_int8_activation_kernel_against_oracle(ext, gate_q):
    pool = Pool(gate_q, "IQ3_XXS", 3, 256, 512, 20 + QTYPE_IDS[gate_q])
    counts = [5, 0, 9]
    tok, starts = call_plan(counts, 12, 2)
    for fused in (True, False):
        k = 512 if fused else 256
        x = inputs(12, k, 1.0, 12)
        xq, xd = ext.quantize_act(x)
        xr = (xq.reshape(12, -1, 32).float() * xd[..., None]).reshape(12, k)
        ref = oracle(pool, xr, fused, counts, tok, starts, None, ES.SWIGLU)
        for nt in (1, 2, 4, 8):
            assert_close(
                run_kernel(ext, "q8", pool, x, fused, counts, tok, starts, None, nt=nt),
                ref,
                f"q8 {gate_q} nt={nt} fused={fused}",
            )


# --------------------------------------------------------------------------- C: bit identity across kernels
COUNTS = [0, 1, 2, 4, 5, 8, 15, 16, 17, 32, 33, 70]


@pytest.mark.parametrize("scale", [1.0, 1e3, 1e-8])
@pytest.mark.parametrize("inter", [2048, 40, 17, 5])
@pytest.mark.parametrize("act", [ES.SWIGLU, SITU], ids=lambda a: a.name)
@pytest.mark.parametrize("gate_q", ["IQ3_XXS", "IQ3_S", "Q4_K", "Q5_K", "Q6_K", "Q4_1"])
def test_fp32_kernels_are_bit_identical(ext, gate_q, act, inter, scale):
    """The executor picks a kernel from the call size, so the choice must never change an output bit."""
    if FAKE and (inter != 17 or scale != 1.0 or gate_q != "IQ3_XXS"):
        pytest.skip("rehearsal runs one combination")
    hidden = 2048 if inter == 2048 else 512
    pool = Pool(gate_q, "IQ4_XS", len(COUNTS), inter, hidden, 31)
    tok, starts = call_plan(COUNTS, 70, 3)
    perm = torch.from_numpy(
        np.random.default_rng(4).permutation(len(COUNTS)).astype(np.int32)
    ).to(DEV)
    for fused in (True, False):
        if not fused and inter % 256:
            continue  # the down matrix reads K = inter, which must be whole blocks
        x = inputs(70, hidden if fused else inter, scale, 13)
        for slots in (None, perm):
            a = act if fused else None
            base = run_kernel(
                ext, "f32", pool, x, fused, COUNTS, tok, starts, slots, a, 8
            )
            assert torch.isfinite(base).all()
            if scale == 1.0:
                assert_close(
                    base,
                    oracle(pool, x, fused, COUNTS, tok, starts, slots, act),
                    f"{gate_q} {inter} {fused}",
                )
            for name, nt in (
                ("f32", 1),
                ("f32", 2),
                ("f32", 4),
                ("tiled", 8),
                ("smallt", 1),
                ("smallt", 2),
                ("smallt", 4),
            ):
                y = run_kernel(
                    ext, name, pool, x, fused, COUNTS, tok, starts, slots, a, nt
                )
                if FAKE:
                    torch.testing.assert_close(y, base)
                else:
                    assert torch.equal(y, base), (
                        name,
                        nt,
                        fused,
                        slots is not None,
                        float((y - base).abs().max()),
                    )


@pytest.mark.skipif(FAKE, reason="selects CUDA kernels")
@pytest.mark.parametrize("inter", [512, 2048])
@pytest.mark.parametrize("q", ["Q4_K", "Q5_K", "Q6_K"])
def test_kquant_decode_kernel_choice_is_bit_identical(ext, monkeypatch, q, inter):
    """mmvq_f32 picks the legacy, vector-load (PASCAL_GGUF_MMVQ_KQ) or shared-memory (PASCAL_GGUF_MMVQ_SMEM)
    K-quant kernel per call; every choice must give the legacy kernel's bits (fused SwiGLU and down, K = 512 uses
    16 lanes per row)."""
    hidden = 2048 if inter == 512 else 512
    pool = Pool(q, q, len(COUNTS), inter, hidden, 37)
    tok, starts = call_plan(COUNTS, 70, 5)
    perm = torch.from_numpy(
        np.random.default_rng(6).permutation(len(COUNTS)).astype(np.int32)
    ).to(DEV)
    for fused in (True, False):
        x = inputs(70, hidden if fused else inter, 1.0, 17)
        a = ES.SWIGLU if fused else None
        for nt in (1, 2, 8):
            monkeypatch.setenv("PASCAL_GGUF_MMVQ_KQ", "0")
            monkeypatch.setenv("PASCAL_GGUF_MMVQ_SMEM", "")
            base = run_kernel(
                ext, "f32", pool, x, fused, COUNTS, tok, starts, perm, a, nt
            )
            assert torch.isfinite(base).all()
            for kq, smem in (("1", ""), ("0", "9,10,11"), ("1", "11")):
                monkeypatch.setenv("PASCAL_GGUF_MMVQ_KQ", kq)
                monkeypatch.setenv("PASCAL_GGUF_MMVQ_SMEM", smem)
                y = run_kernel(
                    ext, "f32", pool, x, fused, COUNTS, tok, starts, perm, a, nt
                )
                assert torch.equal(y, base), (q, inter, fused, nt, kq, smem)


# --------------------------------------------------------------------------- D: positive controls
def test_outputs_depend_on_index_sign_scale_and_betas(ext):
    pool = Pool("IQ3_XXS", "IQ4_XS", 1, 64, 256, 41)
    tok, starts = call_plan([2], 2, 5)
    x = inputs(2, 256, 0.05, 14)
    run = lambda act: run_kernel(ext, "f32", pool, x, True, [2], tok, starts, None, act)  # noqa: E731
    base = run(SITU)
    for byte in (
        2,
        66,
        69,
    ):  # a grid index, a sign bit, a scale nibble of the first block
        old = pool.raw[byte].item()
        pool.raw[byte] = old ^ (0x10 if byte == 69 else 0x01)
        assert not torch.equal(run(SITU), base), byte
        pool.raw[byte] = old
    assert torch.equal(run(SITU), base)
    assert not torch.equal(run(ES.ExpertActivation("situ", 25.0, 4.0)), base)
    assert not torch.equal(run(ES.SWIGLU), base)


# --------------------------------------------------------------------------- F: the executor
ENVS = {
    "chunked": ({}, 0),
    # every expert has a slot: full residency is the default there, so "0" keeps this the host-dispatched path
    "resident": (
        {"PASCAL_GGUF_MOE_SLOT_COMBINE": "1", "PASCAL_GGUF_FULL_RESIDENT": "0"},
        S.E,
    ),
    # half the experts cached, misses filled straight from the registered checkpoint mapping
    "resident_pinned": (
        {"PASCAL_GGUF_MOE_SLOT_COMBINE": "1", "PASCAL_GGUF_PIN_MMAP": "1"},
        S.E // 2,
    ),
    "bypass": ({"PASCAL_GGUF_MOE_SLOT_COMBINE": "1"}, 2),
    "prefill_mmvq": (
        {
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
            "PASCAL_GGUF_PREFILL_KERNEL": "mmvq",
            "PASCAL_GGUF_PREFILL_MIN_TOKENS": "4",
        },
        0,
    ),
    "bypass_preloaded": (
        {"PASCAL_GGUF_MOE_SLOT_COMBINE": "1", "PASCAL_GGUF_CACHE_PRELOAD": "1"},
        2,
    ),
    "full_resident": ({"PASCAL_GGUF_FULL_RESIDENT": "1"}, S.E),
    "static_resident": ({"PASCAL_GGUF_STATIC_RESIDENT": "1"}, S.E // 2),
    # Single-home residency. Four device slots: small calls move experts, large ones mix both homes.
    "swap_heat": (
        {
            "PASCAL_GGUF_RESIDENCY": "swap",
            "PASCAL_GGUF_SWAP_WRITEBACK": "sync",
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
        },
        S.E // 2,
    ),
    "swap_lru": (
        {
            "PASCAL_GGUF_RESIDENCY": "swap",
            "PASCAL_GGUF_SWAP_WRITEBACK": "sync",
            "PASCAL_GGUF_SWAP_POLICY": "lru",
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
        },
        S.E // 2,
    ),
    # one spare slot (SWAP_SPARES is patched), so promotions are capped and every spare is reused at once
    "swap_heat_async": (
        {
            "PASCAL_GGUF_RESIDENCY": "swap",
            "PASCAL_GGUF_SWAP_WRITEBACK": "async",
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
        },
        S.E // 2 + 1,
    ),
    "swap_lru_async": (
        {
            "PASCAL_GGUF_RESIDENCY": "swap",
            "PASCAL_GGUF_SWAP_WRITEBACK": "async",
            "PASCAL_GGUF_SWAP_POLICY": "lru",
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
        },
        S.E // 2 + 1,
    ),
    # routing hints: the next layer's experts are copied ahead (two per call) and computed from the prefetch buffer
    "swap_heat_prefetch": (
        {
            "PASCAL_GGUF_RESIDENCY": "swap",
            "PASCAL_GGUF_SWAP_WRITEBACK": "async",
            "PASCAL_GGUF_SWAP_PREFETCH": "2",
            "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
        },
        S.E // 2 + 1,
    ),
}


def routing(t, seed, k=3, pad=False):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(S.E, generator=g)[:k] for _ in range(t)]).int()
    if pad:
        ids[-1] = -1
    w = torch.softmax(torch.randn(t, k, generator=g), -1)
    return ids.to(DEV), w.to(DEV)


def executors(tmp_path, monkeypatch, mode, act):
    """(executor under test on the MMVQ kernels in ``mode``, torch reference executor) over one synthetic store."""
    rng = np.random.default_rng(5)
    path = S.write_gguf(tmp_path / "x.gguf", S.ernie_meta(), S.ernie_tensors(rng))
    store = ES.ExpertStore(GgufModel(path), 3, layers=[1, 2], activation=act)
    env, slots = ENVS[mode]
    for var in list(os.environ):
        if var.startswith("PASCAL_GGUF_") and var not in (
            "PASCAL_GGUF_TEST_FAKE",
            "PASCAL_GGUF_GPU_TESTS",
        ):
            monkeypatch.delenv(var)
    monkeypatch.setenv("PASCAL_GGUF_A2_PREC", "f32")
    ref = ES.StreamedExpertExecutor(store, DEV, 2)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(ES, "SWAP_SPARES", 1)
    if FAKE:  # rehearsal: the real executor paths on the torch stand-in kernels
        for key in env:
            monkeypatch.delenv(key)
        ex = ES.StreamedExpertExecutor(store, DEV, 2)
        _fake_mmvq(
            ex,
            FakeExt(),
            monkeypatch,
            slots=slots,
            full=mode == "full_resident",
            slot_combine="PASCAL_GGUF_MOE_SLOT_COMBINE" in env,
            prefill=env.get("PASCAL_GGUF_PREFILL_KERNEL", ""),
        )
    else:
        ex = ES.StreamedExpertExecutor(
            store, DEV, 2, expand_backend="mmvq", cache_slots=slots
        )
    if mode == "bypass_preloaded":
        if FAKE:
            ex._preload_lowest()
        assert all(sorted(ex._maps[layer]) == [0, 1] for layer in ex.layers), (
            "slots filled at start-up"
        )
    assert not (ref.full_resident or ref.static_resident)
    assert (ex.full_resident, ex.static_resident) == (
        mode == "full_resident",
        mode == "static_resident",
    )
    return ex, ref


def assert_one_home_each(ex):
    """Every expert is in exactly one place, no slot is shared, and each home holds that expert's bytes."""
    torch.cuda.synchronize()
    for layer in ex.layers:
        le, resident, homes = ex.store.layers[layer], ex._maps[layer], ex._homes[layer]
        assert not set(resident) & set(homes.slot) and set(resident) | set(
            homes.slot
        ) == set(range(le.num_experts))
        n_res = len(resident)
        assert sorted([*resident.values(), *ex._spares[layer]]) == list(
            range(ex.cache_slots)
        )
        hosts = list(homes.slot.values())
        if ex.swap_writeback == "sync":
            hosts.append(
                homes.free
            )  # the extra slot is free; async write-back leaves it unused
            assert sorted(hosts) == list(range(le.num_experts - n_res + 1))
        else:
            assert len(set(hosts)) == le.num_experts - n_res
        eb = le.expert_bytes
        for e in range(le.num_experts):
            row = (
                ex._pools[layer][resident[e] * eb : (resident[e] + 1) * eb]
                if e in resident
                else homes.row(homes.slot[e])
            )
            want = np.concatenate([m.raw[e] for m in (le.gate, le.up, le.down)])
            assert np.array_equal(row.cpu().numpy(), want), (layer, e, e in resident)


def assert_path_ran(ex, mode):
    """A dispatch fallback would still give right numbers: require the counters of the path the mode names."""
    st = ex.stats
    if mode.startswith("swap"):
        assert (
            st.swap_promotions > 0 and st.fused_calls > 0 and st.fused_bypass_calls > 0
        )
        if mode.endswith("prefetch"):
            assert 0 < st.pf_used < st.pf_issued
        assert st.bypass_streamed_experts > 0 and st.bypass_inplace_experts > 0
        assert_one_home_each(ex)
    elif mode == "chunked":
        assert st.experts_staged > 0 and not (
            st.fused_calls or st.fused_bypass_calls or st.prefill_calls
        )
    elif mode == "resident":
        assert st.fused_calls > 0 and not st.fused_bypass_calls
    elif mode == "resident_pinned":
        assert ex._pinned_src is not None and st.fused_calls > 0
        assert st.cache_misses > 0 and st.cache_evictions > 0
    elif mode == "bypass":
        assert (
            st.fused_bypass_calls > 0
            and st.bypass_inplace_experts > 0
            and st.bypass_streamed_experts > 0
        )
    elif mode == "bypass_preloaded":
        assert st.bypass_inplace_experts > 0 and not st.cache_evictions
    elif mode == "prefill_mmvq":
        assert st.prefill_calls > 0
    elif mode == "static_resident":
        assert ex.static_counters()["misses"] > 0
    else:
        assert ex.full_resident and st.calls > 0 and not st.experts_staged


@pytest.mark.parametrize("act", [ES.SWIGLU, SITU], ids=lambda a: a.name)
@pytest.mark.parametrize("mode", ENVS)
def test_executor_matches_torch_reference(ext, tmp_path, monkeypatch, mode, act):
    if FAKE and (mode == "static_resident" or mode.startswith("swap")):
        pytest.skip("needs the real kernels' host memory")
    ex, ref = executors(tmp_path, monkeypatch, mode, act)
    if (
        mode == "bypass"
    ):  # make two experts resident so that later cache-bypass calls read them in place
        for layer in (1, 2):
            ids = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
            ex.run(
                layer, inputs(1, S.H, 3.0, 99), ids, torch.full((1, 2), 0.5, device=DEV)
            )
    if mode.startswith(
        "swap"
    ):  # repeated demand for host-homed experts, so that both policies move them
        for n, first in enumerate((5, 5, 5, 6, 6, 0, 0, 1, 7, 7, 7, 2, 2, 2) * 3):
            x = inputs(1, S.H, 3.0, 500 + n)
            ids = torch.tensor(
                [[first, (first + 1) % S.E]], dtype=torch.int32, device=DEV
            )
            w = torch.tensor([[0.75, 0.25]], device=DEV)
            for layer in (1, 2):
                if (
                    mode.endswith("prefetch") and layer == 1
                ):  # right guess, one wrong guess, every third time none
                    guess = torch.full(
                        (1, prefetch_hint.WIDTH), -1, dtype=torch.int32, device=DEV
                    )
                    if n % 3:
                        guess[0, :3] = torch.tensor(
                            [first, (first + 3) % S.E, (first + 1) % S.E],
                            dtype=torch.int32,
                        )
                    prefetch_hint.publish(2, guess)
                got, want = ex.run(layer, x, ids, w), ref.run(layer, x, ids, w)
                assert float((got - want).norm() / want.norm()) < 2e-5, (mode, layer, n)
    for n, t in enumerate((1, 3, 9, 2, 64, ES.DEVICE_TILED_T, 300, 1)):
        x = inputs(t, S.H, 3.0, 100 + n)
        ids, w = routing(t, 200 + n, pad=t > 2)
        for layer in (1, 2):
            got, want = ex.run(layer, x, ids, w), ref.run(layer, x, ids, w)
            err = float((got - want).norm() / want.norm())
            assert err < 2e-5, (mode, act.name, layer, t, err)
    assert_path_ran(ex, mode)


@pytest.mark.skipif(FAKE, reason="registers host memory with the CUDA driver")
def test_pinned_mapping_fills_match_staged_fills(ext, tmp_path, monkeypatch):
    """PASCAL_GGUF_PIN_MMAP=1 changes only how a cache miss reaches the device: outputs and every cached slot's
    bytes equal the staged path's."""
    rng = np.random.default_rng(9)
    path = S.write_gguf(tmp_path / "x.gguf", S.ernie_meta(), S.ernie_tensors(rng))
    store = ES.ExpertStore(GgufModel(path), 3, layers=[1, 2], activation=ES.SWIGLU)
    for var in list(os.environ):
        if var.startswith("PASCAL_GGUF_") and var not in (
            "PASCAL_GGUF_TEST_FAKE",
            "PASCAL_GGUF_GPU_TESTS",
        ):
            monkeypatch.delenv(var)
    monkeypatch.setenv("PASCAL_GGUF_A2_PREC", "f32")
    monkeypatch.setenv("PASCAL_GGUF_MOE_SLOT_COMBINE", "1")
    exs = []
    for pin in ("0", "1"):
        monkeypatch.setenv("PASCAL_GGUF_PIN_MMAP", pin)
        exs.append(
            ES.StreamedExpertExecutor(
                store, DEV, 2, expand_backend="mmvq", cache_slots=S.E // 2
            )
        )
    assert exs[0]._pinned_src is None and exs[1]._pinned_src is not None
    for step in range(40):
        layer, t = 1 + step % 2, (1, 1, 3, 8)[step % 4]
        x = inputs(t, S.H, 3.0, 100 + step)
        ids, w = routing(t, 200 + step, k=2)
        a, b = (ex.run(layer, x, ids, w) for ex in exs)
        assert torch.equal(a, b), step
    torch.cuda.synchronize()
    assert exs[1].stats.cache_misses > 0 and exs[1].stats.cache_evictions > 0
    for layer in (1, 2):
        m0, m1 = exs[0]._maps[layer], exs[1]._maps[layer]
        assert dict(m0) == dict(m1)
        eb = store.layers[layer].expert_bytes
        for e, slot in m1.items():
            assert torch.equal(
                exs[0]._pools[layer][slot * eb : (slot + 1) * eb],
                exs[1]._pools[layer][slot * eb : (slot + 1) * eb],
            ), (layer, e)


@pytest.mark.skipif(FAKE, reason="builds the real executor")
@pytest.mark.parametrize(
    ("env", "slots", "want"),
    [(None, S.E, True), ("0", S.E, False), (None, S.E // 2, False), ("1", S.E, True)],
)
def test_full_residency_is_automatic_when_every_expert_fits(
    ext, tmp_path, monkeypatch, env, slots, want
):
    rng = np.random.default_rng(5)
    path = S.write_gguf(tmp_path / "x.gguf", S.ernie_meta(), S.ernie_tensors(rng))
    store = ES.ExpertStore(GgufModel(path), 3, layers=[1, 2], activation=SITU)
    for var in list(os.environ):
        if var.startswith("PASCAL_GGUF_") and var not in (
            "PASCAL_GGUF_TEST_FAKE",
            "PASCAL_GGUF_GPU_TESTS",
        ):
            monkeypatch.delenv(var)
    monkeypatch.setenv("PASCAL_GGUF_A2_PREC", "f32")
    if env is not None:
        monkeypatch.setenv("PASCAL_GGUF_FULL_RESIDENT", env)
    ex = ES.StreamedExpertExecutor(
        store, DEV, 2, expand_backend="mmvq", cache_slots=slots
    )
    assert ex.full_resident is want


@pytest.mark.skipif(FAKE, reason="needs CUDA graphs")
@pytest.mark.parametrize("mode", ["full_resident", "static_resident"])
def test_device_path_replays_from_a_cuda_graph(ext, tmp_path, monkeypatch, mode):
    ex, _ = executors(tmp_path, monkeypatch, mode, SITU)
    for t in (1, 8, 300):
        x = inputs(t, S.H, 3.0, 1)
        ids, w = routing(t, 2)
        ex.run(1, x, ids, w)  # warm-up: build, grid, buffers
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            out = ex.run(1, x, ids, w)
        for seed in (7, 8):
            x.copy_(inputs(t, S.H, 3.0, seed))
            i2, w2 = routing(t, 10 + seed)
            ids.copy_(i2)
            w.copy_(w2)
            graph.replay()
            torch.cuda.synchronize()
            replayed = out.clone()
            assert torch.equal(replayed, ex.run(1, x, ids, w)), (mode, t, seed)


@pytest.mark.parametrize("name", ["q8", "f32", "tiled", "smallt"])
@pytest.mark.parametrize("n_exp", [0, 2])
@pytest.mark.parametrize("with_slots", [False, True])
def test_kernels_with_no_expert_or_no_token_return_without_launch(
    ext, name, n_exp, with_slots
):
    """``tok_start=[0]`` (no expert) or experts with no token: no launch (a 0-sized grid fails), ``y`` untouched."""
    pool = Pool("IQ3_XXS", "IQ4_XS", 2, 256, 256, 43)  # both widths whole blocks
    tok = torch.zeros(0, dtype=torch.int32, device=DEV)
    starts = torch.zeros(n_exp + 1, dtype=torch.int32, device=DEV)
    slots = torch.arange(n_exp, dtype=torch.int32, device=DEV) if with_slots else None
    for fused in (True, False):
        # the input width must match the weights: hidden for gate/up, inter for down
        x = inputs(1, pool.hidden if fused else pool.inter, 1.0, 44)
        nrows = pool.inter if fused else pool.hidden
        q = pool.gate_q if fused else pool.down_q
        y = torch.full((1, nrows), 7.0, device=DEV)
        off_a, off_b = (
            (pool.offsets[0], pool.offsets[1])
            if fused
            else (pool.offsets[2], pool.offsets[2])
        )
        head = (pool.raw, QTYPE_IDS[q], pool.eb, off_a, off_b, fused)
        tail = (nrows, tok, starts, y, MV._grid(DEV))
        extra = SITU.kernel_args() if fused else ()
        if name == "q8":
            xq, xd = ext.quantize_act(x)
            ext.mmvq(*head, xq, xd, *tail, 8, slots)
        elif name == "f32":
            ext.mmvq_f32(*head, x, *tail, 8, slots, *extra)
        elif name == "tiled":
            ext.mmvq_f32_tiled(*head, x, *tail, slots, *extra)
        else:
            ext.mmvq_f32_smallt(*head, x, *tail, 1, slots, *extra)
        if not FAKE:
            torch.cuda.synchronize()
        assert bool((y == 7.0).all()), (name, n_exp, fused)


@pytest.mark.skipif(FAKE, reason="the stand-in does not validate arguments")
@pytest.mark.parametrize("name", ["q8", "f32", "smallt"])
def test_kernels_refuse_an_empty_tok_start(ext, name):
    pool = Pool("IQ3_XXS", "IQ4_XS", 1, 64, 256, 45)
    x = inputs(1, pool.hidden, 1.0, 46)
    tok = torch.zeros(0, dtype=torch.int32, device=DEV)
    starts = torch.zeros(0, dtype=torch.int32, device=DEV)
    y = torch.full((1, pool.inter), 7.0, device=DEV)
    head = (pool.raw, QTYPE_IDS["IQ3_XXS"], pool.eb, 0, pool.offsets[1], True)
    tail = (pool.inter, tok, starts, y, MV._grid(DEV))
    with pytest.raises(RuntimeError, match="tok_start must hold"):
        if name == "q8":
            xq, xd = ext.quantize_act(x)
            ext.mmvq(*head, xq, xd, *tail, 8, None)
        elif name == "f32":
            ext.mmvq_f32(*head, x, *tail, 8, None, *SITU.kernel_args())
        else:
            ext.mmvq_f32_smallt(*head, x, *tail, 1, None, *SITU.kernel_args())
