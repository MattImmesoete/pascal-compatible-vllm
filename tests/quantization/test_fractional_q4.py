# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration handling of the ``fractional_q4`` quantization method."""

import json

import pytest
import torch

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4EmbeddingMethod,
    FractionalQ4LinearMethod,
)

HF_QUANT_CONFIG = {
    "quant_method": "fractional_q4",
    "format": "packed",
    "bits": 4,
    "group_size": 256,
}
INT8_RECIPE = {
    "activations": {
        "format": "int8",
        "granularity": "dynamic_per_token",
        "symmetry": "symmetric",
    }
}


def test_registered():
    assert "fractional_q4" in QUANTIZATION_METHODS
    assert get_quantization_config("fractional_q4") is FractionalQ4Config


def test_from_config():
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)
    assert config.group_size == 256
    assert config.activation_scheme is None  # resolved from the checkpoint later
    assert config.get_name() == "fractional_q4"
    assert torch.float16 in config.get_supported_act_dtypes()


@pytest.mark.parametrize(
    "override",
    [
        {"bits": 8},
        {"format": "unpacked"},
        {"group_size": 100},
        {"activation_scheme": "x"},
    ],
)
def test_from_config_rejects_unsupported(override):
    with pytest.raises(ValueError):
        FractionalQ4Config.from_config({**HF_QUANT_CONFIG, **override})


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (INT8_RECIPE, "int8_dynamic"),
        ({"activations": {"format": "bf16"}}, "none"),
        ({}, "none"),
        (None, "none"),
    ],
)
def test_activation_scheme_follows_checkpoint_recipe(tmp_path, spec, expected):
    if spec is not None:
        (tmp_path / "qat_quantization_spec.json").write_text(json.dumps(spec))
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)
    config.maybe_update_config(str(tmp_path))
    assert config.activation_scheme == expected


def test_explicit_activation_scheme_wins(tmp_path):
    (tmp_path / "qat_quantization_spec.json").write_text(json.dumps(INT8_RECIPE))
    config = FractionalQ4Config.from_config(
        {**HF_QUANT_CONFIG, "activation_scheme": "none"}
    )
    config.maybe_update_config(str(tmp_path))
    assert config.activation_scheme == "none"


def test_get_quant_method_dispatch():
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    config = FractionalQ4Config(modules_to_not_convert=["skipped"])

    class _Linear(LinearBase):  # bypasses the distributed initialisation
        def __init__(self):
            torch.nn.Module.__init__(self)

    class _Embedding(VocabParallelEmbedding):
        def __init__(self):
            torch.nn.Module.__init__(self)

    class _Head(ParallelLMHead):
        def __init__(self):
            torch.nn.Module.__init__(self)

    assert isinstance(
        config.get_quant_method(_Linear(), "m.q_proj"), FractionalQ4LinearMethod
    )
    assert isinstance(
        config.get_quant_method(_Head(), "lm_head"), FractionalQ4LinearMethod
    )
    assert isinstance(
        config.get_quant_method(_Embedding(), "embed"), FractionalQ4EmbeddingMethod
    )
    skipped = config.get_quant_method(_Linear(), "m.skipped.q_proj")
    assert isinstance(skipped, UnquantizedLinearMethod)
    assert config.get_quant_method(torch.nn.Linear(2, 2), "x") is None


def _write_checkpoint(path, quantized, plain):
    from safetensors.torch import save_file

    tensors = {}
    for name in quantized:
        tensors[f"{name}.weight_packed"] = torch.zeros(4, 8, dtype=torch.uint8)
        tensors[f"{name}.weight_scale"] = torch.zeros(4, 1, dtype=torch.float16)
        tensors[f"{name}.weight_offset"] = torch.zeros(4, 1, dtype=torch.float16)
    for name in plain:
        tensors[f"{name}.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(tensors, str(path / "model.safetensors"))


def test_only_modules_with_packed_weights_are_quantized(tmp_path):
    _write_checkpoint(
        tmp_path,
        quantized=[
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.1.mlp.gate_proj",
            "fc",
        ],
        plain=["layers.0.attention_conv.kernel_projection", "layers.1.mlp.up_proj"],
    )
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)  # default fusions
    config.maybe_update_config(str(tmp_path))

    # The model may prefix the names the checkpoint uses.
    assert config._is_quantized("model.layers.0.self_attn.qkv_proj")
    assert config._is_quantized("model.layers.0.self_attn.q_proj")
    assert config._is_quantized("model.layers.0.mlp.gate_up_proj")
    assert config._is_quantized("model.fc")
    assert not config._is_quantized("model.layers.0.attention_conv.kernel_projection")
    # A fused module is quantized only when every part is.
    assert not config._is_quantized("model.layers.1.mlp.gate_up_proj")
    assert not config._is_quantized("model.layers.7.mlp.down_proj")


def test_checkpoint_renames_are_applied(tmp_path):
    from vllm.model_executor.models.utils import WeightsMapper

    _write_checkpoint(
        tmp_path,
        quantized=["model.language_model.layers.0.self_attn.gate_proj"],
        plain=[],
    )
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)
    config.apply_vllm_mapper(
        WeightsMapper(
            orig_to_new_substr={".self_attn.gate_proj": ".self_attn.output_gate_proj"},
            orig_to_new_prefix={"model.language_model.": "model."},
        )
    )
    config.maybe_update_config(str(tmp_path))
    assert config._is_quantized("model.layers.0.self_attn.output_gate_proj")
    assert not config._is_quantized("model.layers.0.self_attn.gate_proj")


def test_unknown_checkpoint_quantizes_everything():
    assert FractionalQ4Config()._is_quantized("any.module")


def test_missing_embedding_and_head_stay_quantized_placeholders(tmp_path):
    """A draft model without its own embedding/head must not allocate fp16 ones."""
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4EmbeddingMethod,
        FractionalQ4LinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    class _Embedding(VocabParallelEmbedding):
        def __init__(self):
            torch.nn.Module.__init__(self)

    class _Head(ParallelLMHead):
        def __init__(self):
            torch.nn.Module.__init__(self)

    _write_checkpoint(tmp_path, quantized=["layers.0.mlp.down_proj"], plain=[])
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)
    config.maybe_update_config(str(tmp_path))
    assert isinstance(
        config.get_quant_method(_Embedding(), "model.embed_tokens"),
        FractionalQ4EmbeddingMethod,
    )
    assert isinstance(
        config.get_quant_method(_Head(), "lm_head"), FractionalQ4LinearMethod
    )

    # An embedding stored unquantized in the checkpoint stays unquantized.
    _write_checkpoint(tmp_path, quantized=[], plain=["model.embed_tokens"])
    config = FractionalQ4Config.from_config(HF_QUANT_CONFIG)
    config.maybe_update_config(str(tmp_path))
    assert config.get_quant_method(_Embedding(), "model.embed_tokens") is None


def test_dequantize_packed_weights():
    from vllm.model_executor.kernels.linear.affine_w4 import dequantize_affine_w4
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        dequantize_packed_weights,
    )

    torch.manual_seed(0)
    n, k, g = 6, 64, 32
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scale = torch.rand(n, k // g).half() + 0.01
    low = torch.randn(n, k // g).half()
    int8 = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scale8 = torch.rand(n, k // g).half() + 0.01
    dense = torch.randn(3, 3)
    stream = [
        ("tower.a.weight_packed", packed),
        ("tower.a.weight_scale", scale),
        ("tower.b.weight", int8),
        ("tower.a.weight_min", low),
        ("tower.b.weight_scale", scale8),
        ("tower.norm.weight", dense),
        ("language.x.weight_packed", packed),
    ]
    out = dict(dequantize_packed_weights(iter(stream), prefixes=("tower.",)))

    expected_a = (
        codes.float().view(n, k // g, g) * scale.float()[..., None]
        + low.float()[..., None]
    ).view(n, k)
    expected_b = (int8.float().view(n, k // g, g) * scale8.float()[..., None]).view(
        n, k
    )
    assert torch.equal(out["tower.a.weight"], expected_a)
    assert torch.equal(out["tower.b.weight"], expected_b)
    assert torch.equal(out["tower.norm.weight"], dense)
    assert torch.equal(out["language.x.weight_packed"], packed)  # not selected
    assert set(out) == {
        "tower.a.weight",
        "tower.b.weight",
        "tower.norm.weight",
        "language.x.weight_packed",
    }

    # The additive-offset form is the module's own format.
    offset = low
    stream = [
        ("tower.c.weight_packed", packed),
        ("tower.c.weight_scale", scale),
        ("tower.c.weight_offset", offset),
    ]
    ((name, weight),) = dequantize_packed_weights(iter(stream), prefixes=("tower.",))
    assert name == "tower.c.weight"
    assert torch.equal(weight, dequantize_affine_w4(packed, scale, offset))


def test_dequantize_packed_weights_rejects_incomplete_modules():
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        dequantize_packed_weights,
    )

    stream = [("tower.a.weight_packed", torch.zeros(2, 4, dtype=torch.uint8))]
    with pytest.raises(ValueError, match="incomplete"):
        list(dequantize_packed_weights(iter(stream), prefixes=("tower.",)))
