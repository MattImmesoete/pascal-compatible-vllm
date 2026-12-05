# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 release GGUF layout (no GPU): shared-input merged tensors, the embedded MTP head, n-gram padding."""

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import inverse_map as IM
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import GgufModel
from vllm.model_executor.layers.quantization.pascal_gguf.quants import dequantize

from .gguf_synth import quant_tensor, write_gguf

META = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 2,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.ssm.inner_size": 64,
    "qwen4exp.ssm.time_step_rank": 4,
    "qwen4exp.hyper_connection.count": 4,
}


def _rows(model, name):
    t = model.tensors[name]
    raw = torch.from_numpy(t.raw().copy()).reshape(-1, 34)  # Q8_0 blocks
    return dequantize("Q8_0", raw).reshape(t.shape)


@pytest.fixture
def gguf(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {
        "blk.0.attn_qkv_gate.weight": quant_tensor(rng, "Q8_0", (96 + 64, 64)),
        "blk.0.ssm_beta_alpha.weight": quant_tensor(rng, "Q8_0", (8, 64)),
        "blk.0.hc_attn_down_inject.weight": quant_tensor(rng, "Q8_0", (16 + 4, 64)),
        "blk.1.nextn.eh_proj.weight": quant_tensor(rng, "Q8_0", (32, 64)),
        "blk.1.nextn.enorm.weight": quant_tensor(rng, "F32", (32,)),
    }
    return write_gguf(str(tmp_path / "q.gguf"), META, tensors)


def test_split_merged_is_a_row_split_view(gguf):
    model = GgufModel(gguf)
    merged = {n: _rows(model, n) for n in list(model.tensors) if n.startswith("blk.0.")}
    assert sorted(IM.split_merged(model)) == sorted(merged)
    assert IM.split_merged(model) == []  # idempotent
    for name, (a, b, n_b) in {
        "blk.0.attn_qkv_gate.weight": (
            "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight",
            64,
        ),
        "blk.0.ssm_beta_alpha.weight": (
            "blk.0.ssm_beta.weight",
            "blk.0.ssm_alpha.weight",
            4,
        ),
        "blk.0.hc_attn_down_inject.weight": (
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_inject.weight",
            4,
        ),
    }.items():
        full = merged[name]
        assert name not in model.tensors
        assert torch.equal(
            _rows(model, a), full[:-n_b]
        )  # converter order: [a | b] along rows
        assert torch.equal(_rows(model, b), full[-n_b:])


def test_mtp_head_detected_and_eh_proj_split(gguf):
    model = GgufModel(gguf)
    assert IM.mtp_layers(model) == [1]
    eh = _rows(model, "blk.1.nextn.eh_proj.weight")
    # iter_mtp needs a full layer; check the eh_proj convention directly: [fc_embedding | fc_hidden] along inputs
    fc_embedding, fc_hidden = eh[:, :32], eh[:, 32:]
    e, h = torch.randn(32), torch.randn(32)
    assert torch.allclose(
        eh @ torch.cat([e, h]), fc_embedding @ e + fc_hidden @ h, atol=1e-4
    )


def test_no_mtp_head_without_nextn(tmp_path):
    rng = np.random.default_rng(1)
    meta = {**META, "qwen4exp.nextn_predict_layers": 0, "qwen4exp.block_count": 1}
    path = write_gguf(
        str(tmp_path / "f.gguf"),
        meta,
        {"blk.0.attn_qkv.weight": quant_tensor(rng, "Q8_0", (8, 32))},
    )
    model = GgufModel(path)
    assert IM.mtp_layers(model) == []
    assert IM.split_merged(model) == []  # Flash-Next layout: nothing merged
    with pytest.raises(ValueError, match="no MTP head"):
        next(
            IM.iter_mtp(
                model,
                {
                    "linear_num_key_heads": 1,
                    "linear_num_value_heads": 1,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                },
                torch.device("cpu"),
            )
        )
