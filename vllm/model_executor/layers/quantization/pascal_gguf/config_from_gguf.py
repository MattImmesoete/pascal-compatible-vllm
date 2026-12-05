# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthesizes a Qwen4Exp HF ``config.json`` from GGUF metadata.

The full Qwen3.8-Flash-Next checkpoint exists locally only as GGUF, so the
architecture is rebuilt from the ``qwen4exp.*`` keys plus tensor shapes. Values
the GGUF cannot express are fixed to the Qwen3.8-Flash-Next reference values and
named in :data:`ASSUMED`; the loader cross-checks every derivable one (PLE hash
constants, layer pattern, expert counts) against the file.
"""

from typing import Any

from .gguf_file import GgufModel

ARCH = "qwen4exp"
ASSUMED = {
    "norm_topk_prob": True,  # llama.cpp qwen4exp build_moe_ffn(normalize=true)
    "seed": 1234,
    "output_gate_type": "sigmoid",
    "mamba_ssm_dtype": "float32",
}


def _k(meta: dict, name: str, default: Any = None) -> Any:
    return meta.get(f"{ARCH}.{name}", default)


def _ngram_cls():
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding

    return Qwen4ExpNGramEmbedding


def derive_ngram_vocab_base(first_head_size: int) -> int:
    """Largest round base whose first prime above ``base - 1`` is ``first_head_size``."""
    cls = _ngram_cls()
    for b in range(first_head_size, first_head_size - 4096, -1):
        if (b % 1000 == 0 or b % 1024 == 0) and cls._nth_prime_after(
            b - 1, 1
        ) == first_head_size:
            return b
    raise ValueError(f"no round ngram_vocab_size_base for head size {first_head_size}")


def verify_ple_layout(model: GgufModel, text_cfg: dict) -> dict[str, Any]:
    """Checks vLLM's recomputed PLE hash layout against the GGUF constants.

    Raises:
        ValueError: If any multiplier, head size or offset differs.

    """
    cls = _ngram_cls()
    if not text_cfg["ple_layer_ids"]:
        return {}
    ple_idx = 0
    heads = (text_cfg["ngram_size"] - 1) * text_cfg["heads_per_ngram"]
    sizes, offsets, total = cls._make_vocab_layout(
        ngram_vocab_size_base=text_cfg["ngram_vocab_size_base"],
        ngram_heads=heads,
        ple_dense_layer_id=ple_idx,
    )
    mult = cls._make_layer_multipliers(
        ngram_size=text_cfg["ngram_size"],
        unigram_vocab_size=text_cfg["vocab_size"],
        seed=text_cfg["seed"],
        ple_dense_layer_id=ple_idx,
    )
    want = {
        "head_vocab_sizes": sizes,
        "head_offsets": offsets,
        "layer_multipliers": mult,
    }
    for key, val in want.items():
        got = list(_k(model.meta, f"ple.{key}"))
        if got != list(val):
            raise ValueError(
                f"PLE {key} mismatch: GGUF {got[:4]}.. vs vLLM {val[:4]}.."
            )
    div = text_cfg["make_ngram_vocab_size_divisible_by"]
    padded = (total + div - 1) // div * div
    rows = model.tensors["per_layer_token_embd.weight"].shape[0]
    if padded != rows:
        raise ValueError(f"PLE table rows {rows} != padded vocab {padded}")
    return {"ple_rows": rows, "head_sizes": sizes[:3]}


def derive_ngram_padding(
    model: GgufModel, base: int, ngram_size: int, heads_per_ngram: int
) -> int:
    """``make_ngram_vocab_size_divisible_by``: the smallest power of two >= 128 that pads the n-gram vocab to the
    stored table's row count (128 for Qwen3.8-Flash-Next, 512 for the Qwen4 release).

    Raises:
        ValueError: If no such multiple reproduces the table.

    """
    rows = model.tensors["per_layer_token_embd.weight"].shape[0]
    _, _, total = _ngram_cls()._make_vocab_layout(
        ngram_vocab_size_base=base,
        ngram_heads=(ngram_size - 1) * heads_per_ngram,
        ple_dense_layer_id=0,
    )
    div = 128
    while div <= rows:
        if (total + div - 1) // div * div == rows:
            return div
        div *= 2
    raise ValueError(
        f"no power-of-two padding of n-gram vocab {total} gives the table's {rows} rows"
    )


def layer_types_from_gguf(model: GgufModel) -> list[str]:
    """Returns per-layer types, derived from which layers own ``attn_q``."""
    n = int(_k(model.meta, "block_count")) - int(
        _k(model.meta, "nextn_predict_layers", 0)
    )
    return [
        "qwen_sparse_attention"
        if f"blk.{i}.attn_q.weight" in model.tensors
        else "linear_attention"
        for i in range(n)
    ]


def build_text_config(model: GgufModel) -> dict[str, Any]:
    """Builds the ``text_config`` dict for :class:`Qwen4ExpTextConfig`.

    Args:
        model: Opened GGUF checkpoint.

    Returns:
        HF-style text config.

    Raises:
        ValueError: If the file is not a qwen4exp GGUF or is inconsistent.

    """
    meta = model.meta
    if meta.get("general.architecture") != ARCH:
        raise ValueError(
            f"expected arch {ARCH}, got {meta.get('general.architecture')}"
        )
    n_layer = int(_k(meta, "block_count")) - int(_k(meta, "nextn_predict_layers", 0))
    layer_types = layer_types_from_gguf(model)
    interval = int(_k(meta, "full_attention_interval"))
    expected = [
        "qwen_sparse_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(n_layer)
    ]
    if layer_types != expected:
        raise ValueError("layer pattern disagrees with full_attention_interval")
    ratios = _k(meta, "attention.compress_ratios")
    if (
        ratios is not None
        and any(ratios[:n_layer])
        and [r != 0 for r in ratios[:n_layer]]
        != [t != "linear_attention" for t in layer_types]
    ):
        raise ValueError("compress_ratios disagree with the layer pattern")
    hidden = int(_k(meta, "embedding_length"))
    vocab = model.tensors["token_embd.weight"].shape[0]
    n_heads = int(_k(meta, "attention.head_count"))
    ple_layers = [int(i) + 1 for i in (_k(meta, "ple.layers") or [])]
    row_dim = int(_k(meta, "embedding_length_per_layer_input", 0))
    ngram_size = int(_k(meta, "ple.ngram_size", 3))
    heads = int(_k(meta, "ple.heads_per_ngram", 8))
    cfg: dict[str, Any] = dict(
        model_type="qwen4_exp_text",
        hidden_size=hidden,
        num_hidden_layers=n_layer,
        num_attention_heads=n_heads,
        num_key_value_heads=int(_k(meta, "attention.head_count_kv")),
        head_dim=int(_k(meta, "attention.key_length")),
        vocab_size=int(vocab),
        rms_norm_eps=float(_k(meta, "attention.layer_norm_rms_epsilon")),
        max_position_embeddings=int(_k(meta, "context_length")),
        full_attention_interval=interval,
        layer_types=layer_types,
        linear_conv_kernel_dim=int(_k(meta, "ssm.conv_kernel")),
        linear_key_head_dim=int(_k(meta, "ssm.state_size")),
        linear_num_key_heads=int(_k(meta, "ssm.group_count")),
        linear_num_value_heads=int(_k(meta, "ssm.time_step_rank")),
        linear_value_head_dim=int(_k(meta, "ssm.inner_size"))
        // int(_k(meta, "ssm.time_step_rank")),
        num_experts=int(_k(meta, "expert_count")),
        num_experts_per_tok=int(_k(meta, "expert_used_count")),
        moe_intermediate_size=int(_k(meta, "expert_feed_forward_length")),
        shared_expert_intermediate_size=int(
            _k(meta, "expert_shared_feed_forward_length")
        ),
        norm_topk_prob=ASSUMED["norm_topk_prob"],
        hc_count=int(_k(meta, "hyper_connection.count")),
        hc_lowrank=int(_k(meta, "hyper_connection.low_rank")),
        indexer_n_heads=int(_k(meta, "attention.indexer.head_count")),
        indexer_head_dim=int(_k(meta, "attention.indexer.key_length")),
        indexer_budget=int(_k(meta, "attention.indexer.top_k")),
        indexer_compress_ratio=int(max(ratios)) if ratios else 4,
        indexer_kv_heads=1,
        ple_layer_ids=ple_layers,
        ngram_size=ngram_size,
        heads_per_ngram=heads,
        ple_conv_kernel_size=int(_k(meta, "ple.conv_kernel", 4)),
        ple_embed_dim=row_dim * (ngram_size - 1) * heads if row_dim else hidden,
        ngram_vocab_size_base=(
            derive_ngram_vocab_base(int(_k(meta, "ple.head_vocab_sizes")[0]))
            if ple_layers
            else 2048
        ),
        make_ngram_vocab_size_divisible_by=128,  # replaced below from the table when the file has PLE
        split_ngram_parts=128,
        seed=ASSUMED["seed"],
        output_gate_type=ASSUMED["output_gate_type"],
        mamba_ssm_dtype=ASSUMED["mamba_ssm_dtype"],
        attention_bias=False,
        attention_dropout=0.0,
        hidden_act="silu",
        initializer_range=0.02,
        partial_rotary_factor=int(_k(meta, "rope.dimension_count"))
        / int(_k(meta, "attention.key_length")),
        rope_parameters=dict(
            rope_type="default",
            rope_theta=float(_k(meta, "rope.freq_base")),
            partial_rotary_factor=int(_k(meta, "rope.dimension_count"))
            / int(_k(meta, "attention.key_length")),
            mrope_interleaved=True,
            mrope_section=list(_k(meta, "rope.dimension_sections"))[:3],
        ),
        eos_token_id=int(_k(meta, "ple.eos_token_id", 248044)),
        bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 248044)),
        pad_token_id=None,
        tie_word_embeddings=False,
        use_cache=True,
        number_of_conv_states=3,
        dtype="float16",
    )
    from .inverse_map import mtp_layers

    n_mtp = len(mtp_layers(model))
    if n_mtp:  # MTP head stored in the GGUF (Qwen4 release files): enables --speculative-config method=mtp
        cfg["mtp_num_hidden_layers"] = n_mtp
        cfg["mtp_use_dedicated_embeddings"] = False
    if ple_layers:
        cfg["make_ngram_vocab_size_divisible_by"] = derive_ngram_padding(
            model, cfg["ngram_vocab_size_base"], ngram_size, heads
        )
    return cfg


def build_outer_config(
    model: GgufModel, gguf_path: str, extra_quant: dict | None = None
) -> dict[str, Any]:
    """Builds the top-level ``config.json`` that selects the streaming path.

    Args:
        model: Opened GGUF checkpoint.
        gguf_path: Path of the first shard (recorded in ``quantization_config``).
        extra_quant: Extra keys for ``quantization_config`` (e.g. budgets).

    Returns:
        Config dict ready to ``json.dump``.

    """
    quant = {"quant_method": "pascal_gguf", "gguf_path": gguf_path}
    quant.update(extra_quant or {})
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "dtype": "float16",
        "language_model_only": True,
        "tie_word_embeddings": False,
        "image_token_id": int(_k(model.meta, "ple.image_token_id", 248056)),
        "text_config": build_text_config(model),
        "quantization_config": quant,
    }
