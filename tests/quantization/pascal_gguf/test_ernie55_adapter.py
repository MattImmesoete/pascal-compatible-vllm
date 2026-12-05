# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 adapter, adapter selection and the guards against silent wrong loads (CPU only).

The optional last two tests use real artifacts: ``ERNIE_GGUF_FIRST_SHARD`` (the published GGUF; header-only sparse
copies suffice), ``ERNIE_CKPT_HEADERS`` (json ``name -> [dtype, shape, nbytes]`` of the checkpoint) and
``ERNIE_CKPT_CONFIG`` (its ``config.json``).
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import regex as re
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.pascal_gguf import arch_ernie5_5 as A
from vllm.model_executor.layers.quantization.pascal_gguf import expert_store as ES
from vllm.model_executor.layers.quantization.pascal_gguf import inverse_map as I
from vllm.model_executor.layers.quantization.pascal_gguf import loader as L
from vllm.model_executor.layers.quantization.pascal_gguf.arch import (
    Qwen4ExpArch,
    get_arch,
)
from vllm.model_executor.layers.quantization.pascal_gguf.dense_quant import (
    DEFAULT_PACKED,
    resolve_dense_layer,
)
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import GgufModel
from vllm.model_executor.layers.quantization.pascal_gguf.quant_config import (
    _check_activation,
)
from vllm.model_executor.layers.quantization.pascal_gguf.runtime import (
    PascalGgufRuntime,
)

from . import gguf_synth as S

CPU = torch.device("cpu")


def _model(tmp_path, tensors=None, meta=None):
    rng = np.random.default_rng(0)
    return GgufModel(
        S.write_gguf(
            tmp_path / "e.gguf", meta or S.ernie_meta(), tensors or S.ernie_tensors(rng)
        )
    )


def test_runtime_selects_ernie_and_skips_the_dense_layer(tmp_path):
    m = _model(tmp_path)
    rt = PascalGgufRuntime(m.files[0], 2, torch.float32)
    assert rt.arch.name == "ernie5_5"
    assert sorted(rt.store.layers) == [1, 2]
    assert rt.ple is None
    for le in rt.store.layers.values():
        assert (le.gate.qtype, le.up.qtype, le.down.qtype) == (
            "IQ3_XXS",
            "IQ3_XXS",
            "IQ4_XS",
        )
        assert le.act == ES.ExpertActivation("situ", 4.0, 25.0)
        assert le.act.kernel_args() == (1, 4.0, 25.0)


@pytest.mark.parametrize("layer,part", [(0, "gate"), (1, "up")])
def test_expert_layer_set_is_strict(tmp_path, layer, part):
    rng = np.random.default_rng(0)
    t = S.ernie_tensors(rng)
    if layer == 0:
        t[f"blk.0.ffn_{part}_exps.weight"] = t["blk.1.ffn_gate_exps.weight"]
    else:
        del t[f"blk.1.ffn_{part}_exps.weight"]
    m = _model(tmp_path, t)
    with pytest.raises(ValueError, match="unexpected routed expert tensors"):
        get_arch(m).expert_layers(m)


def test_classify_rejects_unknown_and_missing(tmp_path):
    rng = np.random.default_rng(0)
    t = S.ernie_tensors(rng)
    t["blk.1.mystery.weight"] = S.quant_tensor(rng, "F32", (4,))
    m = _model(tmp_path, t)
    with pytest.raises(ValueError, match="unaccounted"):
        get_arch(m).classify(m, 3)
    t = S.ernie_tensors(rng)
    del t["blk.2.attn_v_b.weight"]
    m = _model(tmp_path, t)
    with pytest.raises(ValueError, match="missing tensors"):
        get_arch(m).classify(m, 3)
    # an HCA tensor on the MLA-DSA layer is not accepted
    t = S.ernie_tensors(rng)
    t["blk.2.attn_compressor_kv.weight"] = t["blk.1.attn_compressor_kv.weight"]
    m = _model(tmp_path, t)
    with pytest.raises(ValueError, match="unaccounted"):
        get_arch(m).classify(m, 3)


def test_layers_beyond_block_count_are_ignored(tmp_path):
    rng = np.random.default_rng(0)
    t = S.ernie_tensors(rng)
    t["blk.3.nextn.eh_proj.weight"] = S.quant_tensor(rng, "Q8_0", (4, 64))
    m = _model(
        tmp_path,
        t,
        S.ernie_meta(
            block_count=4,
            nextn_predict_layers=1,
            **{"attention.compress_ratios": [128, 128, 0, 0]},
        ),
    )
    arch = get_arch(m)
    assert arch.num_layers(m) == 3
    assert list(arch.classify(m, 3).ignored) == ["blk.3.nextn.eh_proj.weight"]


def test_transforms_invert_the_converter(tmp_path):
    """Builds the GGUF tensors from checkpoint-shaped ones the way the llama.cpp converter does; loads them back."""
    rng = np.random.default_rng(3)
    r = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    t = S.ernie_tensors(rng)
    f32 = lambda x: ("F32", x.shape, np.ascontiguousarray(x).tobytes())  # noqa: E731
    fn = r(40, 6)  # mapping_proj [in, out], stored transposed
    t["blk.1.hc_attn_fn.weight"] = f32(fn.T)
    head_fn = r(40, 4)
    t["output_hc_fn.weight"] = f32(head_fn.T)
    alphas = r(3)
    t["blk.1.hc_ffn_scale.weight"] = f32(alphas)
    g0, g1 = r(S.E, 32), r(S.E, 32)  # two routers stacked
    t["blk.1.ffn_gate_inp.weight"] = f32(np.concatenate([g0, g1], 0))
    kv_b = r(S.HEADS * (S.QK_NOPE + S.V_DIM), 64)
    split = kv_b.reshape(S.HEADS, S.QK_NOPE + S.V_DIM, 64)
    t["blk.2.attn_k_b.weight"] = f32(split[:, : S.QK_NOPE].transpose(0, 2, 1))
    t["blk.2.attn_v_b.weight"] = f32(split[:, S.QK_NOPE :])
    shexp = {p: r(4, 64) for p in ("gate", "down", "up")}
    for p, x in shexp.items():
        t[f"blk.1.ffn_{p}_shexp.weight"] = f32(x)
    m = _model(tmp_path, t)
    arch = get_arch(m)
    out = dict(arch.iter_dense(m, {"num_hidden_layers": 3}, CPU))
    eq = lambda name, x: np.testing.assert_array_equal(out[name].numpy(), x)  # noqa: E731
    p = "model.layers.1."
    eq(p + "self_attention_hyper_connection.mapping_proj.weight", fn)
    eq("model.mhc_contract.hc_head_fn", head_fn)
    for i, n in enumerate(("alpha_pre", "alpha_post", "alpha_res")):
        eq(p + f"mlp_hyper_connection.{n}", alphas[i : i + 1])
    eq(p + "block_sparse_moe.gate.weight", g0)
    eq(p + "block_sparse_moe.gate.weight_1", g1)
    eq("model.layers.2.self_attn.kv_b_proj.weight", kv_b)
    eq(p + "block_sparse_moe.shared_experts.w1.weight", shexp["gate"])
    eq(p + "block_sparse_moe.shared_experts.w2.weight", shexp["down"])
    eq(p + "block_sparse_moe.shared_experts.w3.weight", shexp["up"])
    eq("model.lm_head.multimax_ranges", np.array([1, 2, 3, 4], np.float32))
    eq("model.lm_head.multimax_ts", np.array([5, 6, 7, 8], np.float32))
    assert "model.layers.0.mlp.gate_proj.weight" in out
    assert not any("_exps" in n or ".experts." in n for n in out)


@pytest.mark.parametrize("name", ["qwen35", "ernie55", None])
def test_unknown_architecture_raises(name):
    meta = {} if name is None else {"general.architecture": name}
    with pytest.raises(ValueError, match="supports GGUF architectures"):
        get_arch(SimpleNamespace(meta=meta))


def test_qwen4exp_is_selected_with_and_without_the_architecture_key():
    for meta in ({"general.architecture": "qwen4exp"}, {"qwen4exp.block_count": 48}):
        assert isinstance(get_arch(SimpleNamespace(meta=meta)), Qwen4ExpArch)


def _moe(act, beta=None, linear=None):
    return SimpleNamespace(
        activation=act, activation_situ_beta=beta, activation_situ_linear_beta=linear
    )


def test_activation_must_match_the_model():
    situ = ES.ExpertActivation("situ", 4.0, 25.0)
    _check_activation(1, _moe(MoEActivation.SITU, 4.0, 25.0), situ)
    _check_activation(1, _moe(MoEActivation.SILU), ES.SWIGLU)
    for moe, stored in (
        (_moe(MoEActivation.SILU), situ),
        (_moe(MoEActivation.SITU, 4.0, 25.0), ES.SWIGLU),
        (_moe(MoEActivation.GELU), ES.SWIGLU),
        (_moe(MoEActivation.SITU, 1.0, 25.0), situ),
        (_moe(MoEActivation.SITU, 4.0, None), situ),
        (_moe(MoEActivation.SITU, None, 25.0), situ),
    ):
        with pytest.raises(ValueError):
            _check_activation(1, moe, stored)


@pytest.mark.parametrize(
    "kw", [{"up_q": "IQ4_XS"}, {"gate_q": "IQ3_S", "up_q": "IQ3_XXS"}]
)
def test_mmvq_refuses_gate_up_mismatch(tmp_path, kw):
    rng = np.random.default_rng(0)
    m = _model(tmp_path, S.ernie_tensors(rng, **kw))
    store = ES.ExpertStore(m, 3, layers=[1, 2])
    with pytest.raises(ValueError, match="differ"):
        ES.check_mmvq_layout(store, [1, 2])


def test_dense_quant_cannot_turn_off_silently(tmp_path, monkeypatch):
    rt = SimpleNamespace(model=_model(tmp_path))
    monkeypatch.delenv("PASCAL_GGUF_DENSE_QUANT", raising=False)
    with pytest.raises(ValueError, match="kept any quantized"):
        L._check_dense_quant_applied(rt, frozenset())
    L._check_dense_quant_applied(rt, frozenset({"blk.0.attn_gate.weight"}))
    monkeypatch.setenv("PASCAL_GGUF_DENSE_QUANT", "0")
    L._check_dense_quant_applied(rt, frozenset())


def test_dense_index_names_the_modules_the_loader_fills(tmp_path):
    """Every int8 candidate resolves, through the model's own weight mapper, to the
    module and shard that the loader copies that GGUF tensor into."""
    from vllm.models.ernie5_5.model import Ernie5_5ForCausalLM, ernie5_5_mapper

    model = _model(tmp_path)
    arch = get_arch(model)
    h2g, kinds = arch.dense_index(model)
    packed = {**DEFAULT_PACKED, **Ernie5_5ForCausalLM.packed_modules_mapping}
    merged = {
        child: (leaf, i)
        for leaf, kids in packed.items()
        for i, child in enumerate(kids)
    }
    seen = set()
    for key, (name,) in h2g.items():
        assert kinds[name] == "id"
        checkpoint = arch._plan(model, name)[0][0]  # type: ignore[attr-defined]
        [(target, tensor)] = list(ernie5_5_mapper.apply([(checkpoint, torch.zeros(1))]))
        parent, _, child = key.removesuffix(".weight").rpartition(".")
        leaf, shard = merged.get(child, (child, None))
        assert target == f"{parent}.{leaf}.weight", (name, checkpoint)
        assert getattr(tensor, "shard_id", None) == shard, (name, checkpoint)
        got = resolve_dense_layer(
            f"{parent}.{leaf}", h2g, kinds, model.tensors, packed, "model."
        )
        assert name in got, (name, got)  # type: ignore[operator]
        seen.add(name.split(".", 2)[2])
    # HCA, DSA, the dense feed-forward and the MoE layer are all covered.
    assert {
        "attn_output_b.weight",
        "attn_output.weight",
        "ffn_down.weight",
        "ffn_routed_up.weight",
        "attn_kv.weight",
        "attn_kv_a_mqa.weight",
    } <= seen
    assert not seen & {"attn_output_a.weight", "attn_k_b.weight", "attn_v_b.weight"}


def test_dense_layer_prefix_is_a_parameter():
    tensors = {"g": SimpleNamespace(qtype="Q8_0")}
    h2g = {"model.layers.2.self_attn.o_proj.weight": ["g"]}
    prefix = "model.layers.2.self_attn.o_proj"
    assert resolve_dense_layer(prefix, h2g, {"g": "id"}, tensors, {}, "model.") == ["g"]
    assert resolve_dense_layer(prefix, h2g, {"g": "id"}, tensors, {}) is None


# --------------------------------------------------------------------------- real artifacts
_NEEDS = ("ERNIE_GGUF_FIRST_SHARD", "ERNIE_CKPT_HEADERS", "ERNIE_CKPT_CONFIG")
real = pytest.mark.skipif(
    not all(os.environ.get(k) for k in _NEEDS), reason=f"set {', '.join(_NEEDS)}"
)


@real
def test_real_gguf_covers_the_checkpoint_exactly(monkeypatch):
    m = GgufModel(os.environ["ERNIE_GGUF_FIRST_SHARD"])
    arch = get_arch(m)
    monkeypatch.setattr(
        I,
        "load_tensor",
        lambda t, device, out_dtype=None: torch.empty(t.shape, device="meta"),
    )
    emitted = {}
    mm = torch.tensor

    def tensor(
        *a, **kw
    ):  # MultiMax comes from metadata; give it the meta device like everything else
        kw["device"] = "meta"
        return mm(*a, **kw)

    monkeypatch.setattr(A.torch, "tensor", tensor)
    for name, x in arch.iter_dense(m, {"num_hidden_layers": 43}, torch.device("meta")):
        assert name not in emitted, name
        emitted[name] = tuple(x.shape)
    ckpt = json.loads(Path(os.environ["ERNIE_CKPT_HEADERS"]).read_text())
    want = {
        n: tuple(v[1])
        for n, v in ckpt.items()
        if not (
            n.startswith("model.mtp.")
            or ".experts." in n
            or n.endswith("_scale_inv")
            or n.endswith(("vha_postmix_U", "vha_postmix_V"))
        )
    }
    want.update(
        {f"model.layers.{i}.self_attn.vha_postmix_matrix": (64, 64) for i in range(43)}
    )
    assert sorted(set(want) - set(emitted)) == []
    assert sorted(set(emitted) - set(want)) == []
    assert {n: (emitted[n], want[n]) for n in want if emitted[n] != want[n]} == {}
    # routed experts: every checkpoint expert has a home of the right shape
    store = ES.ExpertStore(
        m, 43, layers=arch.expert_layers(m), activation=arch.activation(m)
    )
    routed = {
        int(re.search(r"layers\.(\d+)\.", n).group(1))
        for n in ckpt
        if ".experts." in n and not n.startswith("model.mtp.")
    }
    assert sorted(store.layers) == sorted(routed)
    ES.check_mmvq_layout(store, sorted(store.layers))
    for le in store.layers.values():
        assert (le.num_experts, le.inter, le.hidden, le.down.n) == (
            512,
            2048,
            2048,
            2048,
        )


@real
def test_real_gguf_config_matches_the_official_config():
    m = GgufModel(os.environ["ERNIE_GGUF_FIRST_SHARD"])
    official = json.loads(Path(os.environ["ERNIE_CKPT_CONFIG"]).read_text())
    arch = get_arch(m)
    got = arch.check_config(m, SimpleNamespace(**official))
    missing = [k for k in got if k not in official]
    assert missing == []
    assert official["rope_scaling"] == got["rope_scaling"]
    rope = official["rope_scaling"]
    # transformers may expose the same values as ``rope_parameters`` with ``rope_type``
    renamed = {
        **{k: v for k, v in rope.items() if k != "type"},
        "rope_type": rope["type"],
    }
    arch.check_config(
        m,
        SimpleNamespace(
            **{**official, "rope_scaling": None, "rope_parameters": renamed}
        ),
    )
    for change in (
        {"sliding_window": 64},
        {"rope_scaling": None},
        {"rope_scaling": {**rope, "type": "linear"}},
        {"rope_scaling": {**rope, "factor": 1.0}},
        {"rope_scaling": {k: v for k, v in rope.items() if k != "beta_fast"}},
    ):
        with pytest.raises(ValueError, match="disagrees"):
            arch.check_config(m, SimpleNamespace(**{**official, **change}))
