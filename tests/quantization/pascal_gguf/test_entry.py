# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving a streamed-GGUF file by path: argument resolution, config parser, engine defaults (no GPU)."""

import os
from types import SimpleNamespace

import pytest

from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.quantization.pascal_gguf import entry
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import (
    read_metadata_key,
)

from .gguf_synth import write_gguf

TOKENIZER = "org/base-model"


@pytest.fixture
def ernie_gguf(tmp_path):
    return write_gguf(
        str(tmp_path / "m-00001-of-00001.gguf"),
        {"general.architecture": "ernie5_5", "ernie5_5.block_count": 1},
        {},
    )


def test_read_metadata_key(tmp_path, ernie_gguf):
    assert read_metadata_key(ernie_gguf, "general.architecture") == "ernie5_5"
    assert read_metadata_key(ernie_gguf, "ernie5_5.block_count") == 1
    assert read_metadata_key(ernie_gguf, "missing.key") is None
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + bytes(32))
    with pytest.raises(ValueError):
        read_metadata_key(str(bad), "general.architecture")


def test_gguf_architecture_only_for_local_gguf_files(tmp_path, ernie_gguf):
    assert entry.gguf_architecture(ernie_gguf) == "ernie5_5"
    assert entry.gguf_architecture(str(tmp_path)) is None  # a directory
    assert entry.gguf_architecture("org/repo") is None  # a hub id
    assert entry.gguf_architecture(str(tmp_path / "absent.gguf")) is None
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE")
    assert entry.gguf_architecture(str(bad)) is None  # unreadable: not claimed


def test_resolve_rewrites_args(ernie_gguf):
    args = EngineArgs(model=ernie_gguf, tokenizer=TOKENIZER, hf_overrides={"x": 1})
    assert entry.resolve_gguf_reference(args)
    assert args.model == TOKENIZER and args.tokenizer == TOKENIZER
    assert args.model_weights == os.path.abspath(ernie_gguf)
    assert args.load_format == entry.FORMAT and args.config_format == entry.FORMAT
    assert args.served_model_name == ernie_gguf  # the name the user gave
    assert args.hf_overrides == {"x": 1, entry.PATH_KEY: os.path.abspath(ernie_gguf)}
    assert not entry.resolve_gguf_reference(args)  # idempotent


def test_resolve_prefers_hf_config_path_and_keeps_served_name(ernie_gguf):
    args = EngineArgs(
        model=ernie_gguf,
        tokenizer=TOKENIZER,
        hf_config_path="org/config",
        served_model_name="ernie",
    )
    entry.resolve_gguf_reference(args)
    assert args.model == "org/config" and args.tokenizer == TOKENIZER
    assert args.hf_config_path is None and args.served_model_name == "ernie"


def test_resolve_errors(ernie_gguf):
    with pytest.raises(ValueError, match="--tokenizer"):
        entry.resolve_gguf_reference(EngineArgs(model=ernie_gguf))
    with pytest.raises(
        ValueError, match="--tokenizer"
    ):  # the tokenizer is the GGUF itself
        entry.resolve_gguf_reference(EngineArgs(model=ernie_gguf, tokenizer=ernie_gguf))
    with pytest.raises(ValueError, match="load-format"):
        entry.resolve_gguf_reference(
            EngineArgs(model=ernie_gguf, tokenizer=TOKENIZER, load_format="safetensors")
        )
    with pytest.raises(ValueError, match="dict"):
        entry.resolve_gguf_reference(
            EngineArgs(model=ernie_gguf, tokenizer=TOKENIZER, hf_overrides=lambda c: c)
        )


def test_resolve_leaves_other_architectures_alone(tmp_path):
    path = write_gguf(str(tmp_path / "q.gguf"), {"general.architecture": "qwen35"}, {})
    args = EngineArgs(model=path, tokenizer=TOKENIZER)
    assert not entry.resolve_gguf_reference(args)
    assert args.model == path and args.load_format == "auto"


def test_config_parser(monkeypatch):
    seen = []

    def fake_config(path):
        seen.append(path)
        return {
            "model_type": "ernie5_5_moe",
            "architectures": ["Ernie5_5_MoeForCausalLM"],
            "hidden_size": 64,
        }

    monkeypatch.setattr(entry, "config_dict_from_gguf", fake_config)
    parser = entry.PascalGgufConfigParser()
    config_dict, config = parser.parse(
        TOKENIZER, False, hf_overrides={entry.PATH_KEY: "/m.gguf"}
    )
    assert (
        seen == ["/m.gguf"]
        and config.model_type == "ernie5_5_moe"
        and config.hidden_size == 64
    )
    assert config_dict["hidden_size"] == 64
    # No path: an OSError, so a generation-config lookup treats it as "not here".
    with pytest.raises(OSError):
        parser.parse(TOKENIZER, False)


def test_mtp_draft_config_gets_the_gguf_path(monkeypatch):
    """The speculative draft ModelConfig drops dict overrides; the path must still reach it."""
    import copy

    from vllm.config.speculative import SpeculativeConfig

    seen = []

    def fake_config(path):
        seen.append(path)
        return {
            "model_type": "ernie5_5_moe",
            "architectures": ["Ernie5_5_MoeForCausalLM"],
        }

    monkeypatch.setattr(entry, "config_dict_from_gguf", fake_config)
    draft = SpeculativeConfig.compose_draft_hf_overrides({entry.PATH_KEY: "/m.gguf"})
    assert isinstance(draft, entry.DraftConfigOverride) and callable(draft)
    # sent to the engine processes: a module-level class, reducible like pickle does
    assert getattr(copy.deepcopy(draft), entry.PATH_KEY) == "/m.gguf"
    entry.PascalGgufConfigParser().parse(TOKENIZER, False, hf_overrides=draft)
    assert seen == ["/m.gguf"]
    # other targets keep upstream's behaviour
    assert (
        SpeculativeConfig.compose_draft_hf_overrides({"x": 1})
        is SpeculativeConfig.hf_config_override
    )


def test_parser_is_found_by_format_name():
    from vllm.transformers_utils.config import get_config_parser

    assert isinstance(get_config_parser(entry.FORMAT), entry.PascalGgufConfigParser)


def _model_config(gguf_path="/m.gguf", method=entry.FORMAT):
    quant = {"quant_method": method, "gguf_path": gguf_path}
    return SimpleNamespace(hf_config=SimpleNamespace(quantization_config=quant))


def test_engine_defaults_fill_only_unset(monkeypatch):
    monkeypatch.setattr(entry, "gguf_architecture", lambda p: "ernie5_5")
    monkeypatch.setattr(entry, "_apply_nccl_defaults", lambda a: [])
    args = EngineArgs(model="m")
    applied = entry.apply_engine_defaults(args, _model_config())
    assert args.enable_prefix_caching is False and args.max_num_batched_tokens == 512
    assert args.compilation_config.mode == CompilationMode.NONE
    assert args.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert len(applied) == 4

    args = EngineArgs(
        model="m",
        enable_prefix_caching=True,
        max_num_batched_tokens=2048,
        compilation_config={"mode": 3, "cudagraph_mode": "PIECEWISE"},
    )
    assert entry.apply_engine_defaults(args, _model_config()) == []
    assert args.enable_prefix_caching is True and args.max_num_batched_tokens == 2048
    assert args.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert args.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE


def test_engine_defaults_qwen4exp_chunk_only_with_pipeline(monkeypatch):
    """Qwen4 keeps vLLM's own prefill chunk on one card; 512 pipelines over stages."""
    monkeypatch.setattr(entry, "gguf_architecture", lambda p: "qwen4exp")
    monkeypatch.setattr(entry, "_apply_nccl_defaults", lambda a: [])
    args = EngineArgs(model="m")
    entry.apply_engine_defaults(args, _model_config())
    assert args.max_num_batched_tokens is None and args.enable_prefix_caching is False
    args = EngineArgs(model="m", pipeline_parallel_size=2)
    entry.apply_engine_defaults(args, _model_config())
    assert args.max_num_batched_tokens == 512


def test_engine_defaults_skip_other_models(monkeypatch):
    for arch in ("qwen35", None):
        monkeypatch.setattr(entry, "gguf_architecture", lambda p, a=arch: a)
        args = EngineArgs(model="m")
        assert entry.apply_engine_defaults(args, _model_config()) == []
        assert args.max_num_batched_tokens is None
    args = EngineArgs(model="m")
    assert entry.apply_engine_defaults(args, _model_config(method="fp8")) == []


@pytest.mark.parametrize(
    ("caps", "pp", "preset", "expect"),
    [
        ([(6, 1), (6, 1), (8, 6)], 3, None, "1"),
        ([(6, 1), (6, 1)], 2, None, "1"),
        ([(8, 6), (8, 6)], 2, None, None),  # no Pascal card
        ([(6, 1)], 1, None, None),  # one GPU: no NCCL traffic
        ([(6, 1), (6, 1)], 2, "0", "0"),  # user value kept
    ],
)
def test_nccl_p2p_default(monkeypatch, caps, pp, preset, expect):
    from vllm.platforms import current_platform

    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    if preset is not None:
        monkeypatch.setenv("NCCL_P2P_DISABLE", preset)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "device_count", lambda: len(caps))
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda i=0: SimpleNamespace(major=caps[i][0], minor=caps[i][1]),
    )
    entry._apply_nccl_defaults(EngineArgs(model="m", pipeline_parallel_size=pp))
    assert os.environ.get("NCCL_P2P_DISABLE") == expect


def test_glimmer_uses_base_config_and_gguf_weights(tmp_path):
    path = write_gguf(
        str(tmp_path / "other-name.gguf"), {"general.architecture": "muse-glimmer"}, {}
    )
    args = EngineArgs(model=path, tokenizer=TOKENIZER, tensor_parallel_size=2)
    assert entry.resolve_gguf_reference(args)
    assert args.model == args.tokenizer == TOKENIZER
    assert args.model_weights == path
    assert args.load_format == "pascal_gguf"
    assert args.config_format == "auto"
    assert args.hf_overrides["quantization_config"] == {
        "quant_method": "pascal_gguf",
        "gguf_path": path,
    }
    assert args.tensor_parallel_size == 2
    assert args.language_model_only
    assert not entry.resolve_gguf_reference(args)


def test_glimmer_shard_and_rope_order():
    import numpy as np
    import torch

    from vllm.model_executor.layers.quantization.pascal_gguf.glimmer import _neox, _raw

    # Two heads in the second rank's row shard, two Q4_K blocks per row.
    data = np.arange(16 * 288, dtype=np.uint8).reshape(16, 288)
    t = SimpleNamespace(qtype="Q4_K", name="q", shape=(1, 1, 16, 512), raw=lambda: data)
    rows = _raw(t, "cpu", 8, 8, 0, 512)
    expected = torch.from_numpy(data[[8, 10, 9, 11, 12, 14, 13, 15]])
    assert torch.equal(_neox(rows, 4), expected)
    cols = _raw(t, "cpu", 0, 16, 256, 256)
    assert torch.equal(cols, torch.from_numpy(data[:, 144:]))
    with pytest.raises(ValueError, match="block partition"):
        _raw(t, "cpu", 0, 16, 128, 256)
