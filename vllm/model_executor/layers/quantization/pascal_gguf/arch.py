# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-architecture adapters of the streamed-GGUF path.

Everything the loader, the runtime and dense quantization need to know about one
GGUF architecture is behind :class:`GgufArch`; the container parser, the block
decoders, the expert executor and the kernels are architecture independent. An
architecture is selected by the file's ``general.architecture`` and is never
guessed: an unknown one raises.
"""

from collections.abc import Iterator
from typing import Any

import torch

from .expert_store import SWIGLU, ExpertActivation
from .gguf_file import GgufModel


class GgufArch:
    """Interface of one GGUF architecture.

    Attributes:
        name: ``general.architecture`` value.
        lm_prefix: Prefix of the decoder in the vLLM model's module paths, e.g.
            ``"model."`` so that layer 3 is ``model.layers.3.``.
        virtual_param_suffixes: Model parameters served from the GGUF at run
            time instead of being loaded.

    """

    name: str
    lm_prefix: str
    virtual_param_suffixes: tuple[str, ...] = ()

    def num_layers(self, model: GgufModel) -> int:
        raise NotImplementedError

    def expert_layers(self, model: GgufModel) -> list[int]:
        raise NotImplementedError

    def activation(self, model: GgufModel) -> ExpertActivation:
        raise NotImplementedError

    def build_text_config(self, model: GgufModel) -> dict[str, Any]:
        raise NotImplementedError

    def check_config(self, model: GgufModel, hf_text_config: Any) -> dict[str, Any]:
        """Returns the GGUF-derived text config, raising if ``hf_text_config`` disagrees."""
        raise NotImplementedError

    def classify(self, model: GgufModel, num_layers: int):
        raise NotImplementedError

    def iter_dense(
        self,
        model: GgufModel,
        text_cfg: dict,
        device: torch.device,
        ledger=None,
        keep_quantized: frozenset[str] = frozenset(),
    ) -> Iterator[tuple[str, torch.Tensor]]:
        raise NotImplementedError

    def dense_index(self, model: GgufModel) -> tuple[dict, dict]:
        """(hf name -> [gguf names], gguf name -> transform kind) for dense quantization."""
        raise NotImplementedError


class Qwen4ExpArch(GgufArch):
    """Qwen3.8-Flash-Next (``qwen4exp``): delegates to the existing modules unchanged."""

    name = "qwen4exp"
    lm_prefix = "model.language_model."
    virtual_param_suffixes = ("ple_embedding.ngram_embedding.weight",)
    _CHECKED_KEYS = (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "vocab_size", "num_experts", "num_experts_per_tok",
        "moe_intermediate_size", "shared_expert_intermediate_size", "hc_count",
        "hc_lowrank", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "indexer_n_heads",
        "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
        "ple_layer_ids", "ngram_size", "heads_per_ngram", "ple_embed_dim",
        "ngram_vocab_size_base", "layer_types",
    )  # fmt: skip

    def build_outer_config(
        self, model: GgufModel, gguf_path: str, extra_quant: dict | None = None
    ) -> dict:
        """``config.json`` of a model directory that serves this GGUF (from its metadata alone)."""
        from .config_from_gguf import build_outer_config

        return build_outer_config(model, gguf_path, extra_quant)

    def num_layers(self, model: GgufModel) -> int:
        return int(model.meta["qwen4exp.block_count"]) - int(
            model.meta.get("qwen4exp.nextn_predict_layers", 0)
        )

    def expert_layers(self, model: GgufModel) -> list[int]:
        """Trunk layers plus the MTP head's block (its routed experts serve the speculative draft)."""
        from .inverse_map import mtp_layers

        return list(range(self.num_layers(model))) + mtp_layers(model)

    def iter_mtp(
        self, model: GgufModel, text_cfg: dict, device, keep_quantized=frozenset()
    ):
        from .inverse_map import iter_mtp

        return iter_mtp(model, text_cfg, device, keep_quantized=keep_quantized)

    def activation(self, model: GgufModel) -> ExpertActivation:
        return SWIGLU

    def build_text_config(self, model: GgufModel) -> dict[str, Any]:
        from .config_from_gguf import build_text_config

        return build_text_config(model)

    def check_config(self, model: GgufModel, hf_text_config: Any) -> dict[str, Any]:
        from .config_from_gguf import verify_ple_layout

        want = self.build_text_config(model)
        bad = {}
        for k in self._CHECKED_KEYS:
            got = getattr(hf_text_config, k, None)
            if k == "layer_types":
                # one sparse-attention layer, three names: the GGUF's "full_attention" slots, and transformers'
                # Qwen4ExpConfig spelling ("qwen_sparse_attention", renamed "indexed_attention" in v5.18)
                got = [
                    "qwen_sparse_attention"
                    if t in ("full_attention", "indexed_attention")
                    else t
                    for t in (got or [])
                ]
            if got != want[k]:
                bad[k] = (got, want[k])
        if bad:
            raise ValueError(f"config.json disagrees with the GGUF: {bad}")
        verify_ple_layout(model, want)
        return want

    def classify(self, model: GgufModel, num_layers: int):
        from .inverse_map import classify

        return classify(model, num_layers)

    def iter_dense(
        self, model, text_cfg, device, ledger=None, keep_quantized=frozenset()
    ):
        from .inverse_map import iter_dense

        return iter_dense(
            model, text_cfg, device, ledger, keep_quantized=keep_quantized
        )

    def dense_index(self, model: GgufModel) -> tuple[dict, dict]:
        from .inverse_map import _LAYER_MAP, _LAYER_RE, _TOP_MAP

        led = self.classify(model, self.build_text_config(model)["num_hidden_layers"])
        hf_to_gguf: dict[str, list[str]] = {}
        kinds: dict[str, str | None] = {}
        for g, hf in led.dense.items():
            hf_to_gguf.setdefault(hf, []).append(g)
            mm = _LAYER_RE.match(g)
            kinds[g] = (
                _LAYER_MAP[mm.group(2)][1]
                if mm and mm.group(2) in _LAYER_MAP
                else _TOP_MAP.get(g, (None, None))[1]
            )
        return hf_to_gguf, kinds


def arch_names() -> tuple[str, ...]:
    return ("qwen4exp", "ernie5_5")


def get_arch(model: GgufModel) -> GgufArch:
    """Returns the adapter for the file's ``general.architecture``.

    A file without that key is accepted only if it carries ``qwen4exp.*`` metadata
    (the historical behaviour of this path).

    Raises:
        ValueError: If the architecture is not supported.

    """
    name = model.meta.get("general.architecture")
    if name is None and "qwen4exp.block_count" in model.meta:
        name = "qwen4exp"
    if name == "qwen4exp":
        return Qwen4ExpArch()
    if name == "ernie5_5":
        from .arch_ernie5_5 import Ernie55Arch

        return Ernie55Arch()
    raise ValueError(
        f"pascal_gguf supports GGUF architectures {arch_names()}, got {name!r}"
    )
