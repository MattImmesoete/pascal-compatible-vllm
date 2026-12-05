# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Executor wiring on the CPU: every expert path hands the kernels the right format, grid and activation.

A stand-in for the CUDA extension implements the documented kernel contracts in torch (decoding the *bytes it is
given* with the *qtype id it is given*, and applying the activation *its arguments select*). Each executor path is
then compared with the torch reference backend. A fused gate/up call that dropped the SiTU arguments, passed the
wrong qtype or a grid without the IQ3_XXS table produces a mismatch. It does not test the kernels themselves
(``test_iq3_xxs_decode.py`` covers their decode source; the GPU runs them).
"""

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as ES
from vllm.model_executor.layers.quantization.pascal_gguf import mmvq_cuda as MV
from vllm.model_executor.layers.quantization.pascal_gguf.expand_cuda import QTYPE_IDS
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import GgufModel
from vllm.model_executor.layers.quantization.pascal_gguf.quants import (
    FORMATS,
    dequantize,
)

from . import gguf_synth as S

CPU = torch.device("cpu")
NAMES = {v: k for k, v in QTYPE_IDS.items()}


class FakeExt:
    def __init__(self):
        self.fused, self.down = [], 0

    def _mat(self, raw, qtype, start, nrows, k, grid):
        qt = NAMES[qtype]
        if qt == "IQ3_XXS":
            assert grid.numel() >= 768, "IQ3_XXS needs the combined grid"
        fmt = FORMATS[qt]
        nbytes = nrows * (k // fmt.block_size) * fmt.type_size
        return dequantize(
            qt, raw[start : start + nbytes].reshape(-1, fmt.type_size)
        ).reshape(nrows, k)

    def _run(
        self,
        name,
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
        act=0,
        beta=0.0,
        lbeta=-1.0,
    ):
        if fused:
            self.fused.append((name, NAMES[qtype], act, beta, lbeta))
        else:
            assert act == 0
            self.down += 1
        yy = y.reshape(-1, nrows)
        for e in range(starts.numel() - 1):
            t0, t1 = int(starts[e]), int(starts[e + 1])
            if t1 <= t0:
                continue
            src = int(slots[e]) if slots is not None else e
            xe = x.index_select(0, tok[t0:t1].long())
            a = (
                xe
                @ self._mat(raw, qtype, src * eb + off_a, nrows, x.shape[1], grid).t()
            )
            if not fused:
                yy[t0:t1] = a
                continue
            b = (
                xe
                @ self._mat(raw, qtype, src * eb + off_b, nrows, x.shape[1], grid).t()
            )
            spec = ES.ExpertActivation("situ", beta, lbeta) if act == 1 else ES.SWIGLU
            yy[t0:t1] = spec.apply(a, b)

    def mmvq_f32(
        self,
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
        nt,
        slots,
        *act,
    ):
        self._run(
            "f32",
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
            *act,
        )

    def mmvq_f32_tiled(
        self,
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
        *act,
    ):
        self._run(
            "tiled",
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
            *act,
        )

    def mmvq_f32_smallt(
        self,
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
        nt,
        slots,
        *act,
    ):
        self._run(
            "smallt",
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
            *act,
        )

    def moe_combine_slot_f32(self, y, pos, w, out):
        t, k = w.shape
        out.zero_()
        for i in range(t):
            for j in range(k):
                p = int(pos[i * k + j])
                if p >= 0:
                    out[i] += w[i, j] * y[p]

    def moe_dispatch(self, ids, num_experts):
        t, k = ids.shape
        n_max = max(1, min(t * k, num_experts))
        flat = ids.reshape(-1).tolist()
        order = sorted((e, p) for p, e in enumerate(flat) if 0 <= e < num_experts)
        uniq = sorted({e for e, _ in order})
        starts = [0]
        for e in uniq:
            starts.append(starts[-1] + sum(1 for ee, _ in order if ee == e))
        uniq += [0] * (n_max - len(uniq))
        starts += [len(order)] * (n_max + 1 - len(starts))
        tok = [p // k for _, p in order] + [0] * (t * k - len(order))
        pos = [-1] * (t * k)
        for gp, (_, p) in enumerate(order):
            pos[p] = gp
        return [torch.tensor(v, dtype=torch.int32) for v in (uniq, starts, tok, pos)]


QTYPES = [("IQ3_XXS", "IQ4_XS"), ("IQ3_S", "IQ4_NL")]
ACTS = [ES.ExpertActivation("situ", 4.0, 25.0), ES.SWIGLU]


def _store(tmp_path, gate_q, down_q, act):
    rng = np.random.default_rng(5)
    m = GgufModel(
        S.write_gguf(
            tmp_path / "w.gguf",
            S.ernie_meta(),
            S.ernie_tensors(rng, gate_q, gate_q, down_q),
        )
    )
    return ES.ExpertStore(m, 3, layers=[1, 2], activation=act)


def _inputs(t, k=3):
    g = torch.Generator().manual_seed(t)
    x = (
        torch.randn(t, S.H, generator=g) * 3.0
    )  # large enough that SiTU and SwiGLU differ clearly
    ids = torch.stack([torch.randperm(S.E, generator=g)[:k] for _ in range(t)]).int()
    w = torch.softmax(torch.randn(t, k, generator=g), -1)
    return x, ids, w


def _fake_mmvq(
    ex,
    ext,
    monkeypatch,
    slots=0,
    slot_combine=False,
    prefill="",
    full=False,
    smallt=False,
):
    monkeypatch.setattr(MV, "load_combine", lambda: ext)
    monkeypatch.setattr(MV, "load_gemm", lambda: None)
    monkeypatch.setattr(MV, "smallt_ok", lambda device: smallt)
    ex.expand_backend, ex.act_prec, ex._mmvq = "mmvq", "f32", (MV, ext)
    ex._slot_combine, ex._fused, ex._fused_bypass = slot_combine, True, True
    ex._prefill_kernel, ex._prefill_min_tokens = prefill, 4
    ex.cache_slots = slots
    if slots:
        for layer in ex.layers:
            le = ex.store.layers[layer]
            ex._pools[layer] = torch.zeros(slots * le.expert_bytes, dtype=torch.uint8)
            ex._maps[layer] = ES.OrderedDict()
            ex._free[layer] = list(range(slots - 1, -1, -1))
    if full:
        ex.full_resident = True
        ex._preload_all()


# path -> (executor setup, tokens, tiled threshold env, kernels that must have run the fused call)
PATHS = {
    "chunked": (dict(), 5, "0", {"f32"}),
    "chunked_slot_combine": (dict(slot_combine=True), 5, "0", {"f32"}),
    "cache_chunked": (dict(slots=S.E), 5, "0", {"f32"}),
    "resident_f32": (dict(slots=S.E, slot_combine=True), 5, "0", {"f32"}),
    "resident_smallt": (
        dict(slots=S.E, slot_combine=True, smallt=True),
        2,
        "0",
        {"smallt"},
    ),
    "resident_tiled": (dict(slots=S.E, slot_combine=True), 12, "1", {"tiled"}),
    "bypass": (dict(slots=2, slot_combine=True), 5, "0", {"f32"}),
    # two experts are made resident first: the bypass call then reads them in place from the pool and streams the rest
    "bypass_with_residents": (dict(slots=2, slot_combine=True), 5, "0", {"f32"}),
    "prefill_mmvq": (dict(slot_combine=True, prefill="mmvq"), 9, "0", {"f32"}),
    "device_f32": (dict(slots=S.E, full=True), 9, "0", {"f32"}),
    "device_smallt": (dict(slots=S.E, full=True, smallt=True), 3, "0", {"smallt"}),
    "device_tiled": (dict(slots=S.E, full=True), ES.DEVICE_TILED_T, "1", {"tiled"}),
}


@pytest.mark.parametrize("act", ACTS, ids=lambda a: a.name)
@pytest.mark.parametrize("qtypes", QTYPES, ids=lambda q: q[0])
@pytest.mark.parametrize("path", PATHS)
def test_expert_path_matches_torch_reference(tmp_path, monkeypatch, path, qtypes, act):
    setup, t, tiled, kernels = PATHS[path]
    monkeypatch.setenv("PASCAL_GGUF_EXPERT_TILED", tiled)
    monkeypatch.setenv("PASCAL_GGUF_EXPERT_TILED_MIN", "1")
    monkeypatch.setenv("PASCAL_GGUF_EXPERT_SMALLT", "1")
    for var in (
        "PASCAL_GGUF_FULL_RESIDENT",
        "PASCAL_GGUF_STATIC_RESIDENT",
        "PASCAL_GGUF_CACHE_SLOTS",
    ):
        monkeypatch.delenv(var, raising=False)
    gate_q, down_q = qtypes
    store = _store(tmp_path, gate_q, down_q, act)
    x, ids, w = _inputs(t)
    ref = ES.StreamedExpertExecutor(store, CPU, workspace_experts=2).run(1, x, ids, w)
    ext = FakeExt()
    ex = ES.StreamedExpertExecutor(store, CPU, workspace_experts=2)
    _fake_mmvq(ex, ext, monkeypatch, **setup)
    if path == "bypass_with_residents":
        warm = ids[:1, :2]
        ex.run(1, x[:1], warm, w[:1, :2])
        assert sorted(ex._maps[1]) == sorted(warm.reshape(-1).tolist())
        ext.fused.clear()
    got = ex.run(1, x, ids, w)
    if path == "bypass_with_residents":
        assert (
            ex.stats.bypass_inplace_experts > 0 and ex.stats.bypass_streamed_experts > 0
        )
    torch.testing.assert_close(
        got, ref, rtol=1e-4, atol=1e-3 * float(ref.abs().max()) * 0.1
    )
    assert ext.fused and ext.down
    assert {c[0] for c in ext.fused} == kernels, ext.fused
    want = (1, 4.0, 25.0) if act.name == "situ" else (0, 0.0, -1.0)
    assert {c[1:] for c in ext.fused} == {(qtypes[0], *want)}


def test_the_comparison_can_see_a_wrong_activation(tmp_path):
    """Positive control: on the same inputs SiTU and SwiGLU differ far more than the tolerance above."""
    x, ids, w = _inputs(5)
    out = [
        ES.StreamedExpertExecutor(_store(tmp_path, "IQ3_XXS", "IQ4_XS", a), CPU, 2).run(
            1, x, ids, w
        )
        for a in ACTS
    ]
    assert float((out[0] - out[1]).norm() / out[1].norm()) > 0.05


@pytest.mark.parametrize(
    "env", [{"PASCAL_GGUF_A2_PREC": "q8"}, {"PASCAL_GGUF_PREFILL_KERNEL": "gemm"}]
)
def test_swiglu_only_kernels_refuse_situ(tmp_path, monkeypatch, env):
    """The int8-activation and grouped-GEMM kernels implement SwiGLU only: configuring them with SiTU must raise."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PASCAL_GGUF_A2_PREC", env.get("PASCAL_GGUF_A2_PREC", "f32"))
    store = _store(tmp_path, "IQ3_XXS", "IQ4_XS", ACTS[0])
    monkeypatch.setattr(MV, "load", lambda *a, **k: FakeExt())
    monkeypatch.setattr(ES.torch, "device", lambda d: type("D", (), {"type": "cuda"})())
    with pytest.raises((NotImplementedError, ValueError), match="SwiGLU only"):
        ES.StreamedExpertExecutor(store, "cuda", expand_backend="mmvq")


def test_executor_refuses_gate_up_mismatch_on_the_mmvq_backend(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    m = GgufModel(
        S.write_gguf(
            tmp_path / "m.gguf",
            S.ernie_meta(),
            S.ernie_tensors(rng, "IQ3_S", "IQ3_XXS"),
        )
    )
    store = ES.ExpertStore(m, 3, layers=[1, 2])
    monkeypatch.setattr(MV, "load", lambda *a, **k: FakeExt())
    monkeypatch.setattr(ES.torch, "device", lambda d: type("D", (), {"type": "cuda"})())
    with pytest.raises(ValueError, match="differ"):
        ES.StreamedExpertExecutor(store, "cuda", expand_backend="mmvq")


def test_dispatch_helpers_refuse_situ(tmp_path):
    le = _store(tmp_path, "IQ3_XXS", "IQ4_XS", ACTS[0]).layers[1]
    x, ids, w = _inputs(4)
    order = np.argsort(ids.numpy().reshape(-1), kind="stable")
    flat = ids.numpy().reshape(-1)[order]
    uniq, starts = np.unique(flat, return_index=True)
    bounds = np.append(starts, order.size)
    disp = MV.make_dispatch(order, bounds, ids.shape[1], CPU, n_tokens=4)
    buf = (
        torch.zeros(order.size, S.LATENT),
        torch.zeros(order.size, S.H),
        torch.arange(order.size, dtype=torch.int32),
    )
    with pytest.raises(NotImplementedError, match="SwiGLU only"):
        MV.expert_call_chunk(FakeExt(), object(), le, None, x, disp, 0, len(uniq), *buf)
    with pytest.raises(NotImplementedError, match="SwiGLU only"):
        MV.expert_chunk(
            FakeExt(), le, None, x, ids, w, list(uniq), disp=disp, prec="q8"
        )
