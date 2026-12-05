# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""qwen4exp config cross-check accepts every spelling of the sparse-attention layer type (no GPU)."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.quantization.pascal_gguf import arch as A
from vllm.model_executor.layers.quantization.pascal_gguf import config_from_gguf


@pytest.mark.parametrize(
    "name", ["qwen_sparse_attention", "indexed_attention", "full_attention"]
)
def test_layer_type_spellings(monkeypatch, name):
    qa = A.Qwen4ExpArch()
    want = {k: 1 for k in qa._CHECKED_KEYS}
    want["layer_types"] = ["linear_attention", "qwen_sparse_attention"]
    monkeypatch.setattr(qa, "build_text_config", lambda model: want)
    monkeypatch.setattr(config_from_gguf, "verify_ple_layout", lambda model, w: None)
    cfg = SimpleNamespace(**{**want, "layer_types": ["linear_attention", name]})
    assert qa.check_config(None, cfg) is want
    with pytest.raises(ValueError, match="disagrees"):
        qa.check_config(
            None, SimpleNamespace(**{**want, "layer_types": [name, "linear_attention"]})
        )
