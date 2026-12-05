# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 (``ernie5_5``) adapter: GGUF -> checkpoint tensor names.

The GGUF layout is the one of llama.cpp pull request #31925
(``conversion/ernie5.py``, commit 7d9d5c35); every transform below inverts a
step of that converter and yields the tensor under its name in the
``baidu/ERNIE-5.5-Flash-Preview`` checkpoint. The one exception is the VHA head
mix: the converter stores ``I + V U^T`` (not invertible to ``U`` and ``V``), so it
is emitted as ``...self_attn.vha_postmix_matrix`` for the model to consume.

The vLLM model for this architecture is not part of this tree yet, so dense
quantization is not wired (module paths are the model's choice).
"""

from collections.abc import Iterator
from typing import Any

import regex as re
import torch

from .arch import GgufArch
from .expert_store import ExpertActivation
from .gguf_file import GgufModel

ARCH = "ernie5_5"
LAYERS = "model.layers."
_EXPERT_RE = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
_LAYER_RE = re.compile(r"blk\.(\d+)\.(.+)$")

# gguf suffix after "blk.N." -> (checkpoint suffix after "model.layers.N.", transform)
_COMMON = {
    "attn_norm.weight": ("input_layernorm.weight", "id"),
    "ffn_norm.weight": ("post_attention_layernorm.weight", "id"),
    "attn_gate.weight": ("self_attn.gate_proj.weight", "id"),
    "attn_vha.weight": ("self_attn.vha_postmix_matrix", "id"),
    **{
        f"hc_{g}_{part}": (f"{h}_hyper_connection.{leaf}", op)
        for g, h in (("attn", "self_attention"), ("ffn", "mlp"))
        for part, leaf, op in (
            ("fn.weight", "mapping_proj.weight", "t"),
            ("base.weight", "bias", "id"),
            ("scale.weight", "alpha", "scale3"),
        )
    },
}
_HCA = {
    "attn_q_a.weight": ("self_attn.linear_q_down_proj.weight", "id"),
    "attn_q_a_norm.weight": ("self_attn.q_layernorm.weight", "id"),
    "attn_q_b.weight": ("self_attn.linear_q_up_proj.weight", "id"),
    "attn_kv.weight": ("self_attn.linear_kv_proj.weight", "id"),
    "attn_kv_a_norm.weight": ("self_attn.kv_layernorm.weight", "id"),
    "attn_output_a.weight": ("self_attn.linear_o_group_proj", "id"),
    "attn_output_b.weight": ("self_attn.o_proj.weight", "id"),
    "attn_sinks.weight": ("self_attn.core_attention.attn_sink", "id"),
    "attn_compressor_ape.weight": ("self_attn.core_attention.compressor.ape", "id"),
    "attn_compressor_kv.weight": (
        "self_attn.core_attention.compressor.linear_wkv.weight",
        "id",
    ),
    "attn_compressor_gate.weight": (
        "self_attn.core_attention.compressor.linear_wgate.weight",
        "id",
    ),
    "attn_compressor_norm.weight": (
        "self_attn.core_attention.compressor.norm.weight",
        "id",
    ),
}
_DSA = {
    "attn_q_a.weight": ("self_attn.q_a_proj.weight", "id"),
    "attn_q_a_norm.weight": ("self_attn.q_a_layernorm.weight", "id"),
    "attn_q_b.weight": ("self_attn.q_b_proj.weight", "id"),
    "attn_kv_a_mqa.weight": ("self_attn.kv_a_proj_with_mqa.weight", "id"),
    "attn_kv_a_norm.weight": ("self_attn.kv_a_layernorm.weight", "id"),
    "attn_k_b.weight": ("self_attn.kv_b_proj.weight", "kv_b_k"),
    "attn_v_b.weight": ("self_attn.kv_b_proj.weight", "kv_b_v"),
    "attn_output.weight": ("self_attn.o_proj.weight", "id"),
    "attn_sinks.weight": ("self_attn.core_attention.softmax_offset", "id"),
    "indexer.attn_q_b.weight": ("self_attn.core_attention.indexer.wq_b.weight", "id"),
    "indexer.attn_k.weight": ("self_attn.core_attention.indexer.wk.weight", "id"),
    "indexer.k_norm.weight": ("self_attn.core_attention.indexer.k_norm.weight", "id"),
    "indexer.k_norm.bias": ("self_attn.core_attention.indexer.k_norm.bias", "id"),
    "indexer.proj.weight": (
        "self_attn.core_attention.indexer.weights_proj.weight",
        "id",
    ),
}
_DENSE_FFN = {
    f"ffn_{p}.weight": (f"mlp.{p}_proj.weight", "id") for p in ("gate", "up", "down")
}
_MOE = {
    "ffn_gate_inp.weight": ("block_sparse_moe.gate.weight", "routers"),
    "exp_probs_b.bias": ("block_sparse_moe.e_score_correction_bias", "id"),
    "exp_scale.weight": ("block_sparse_moe.gate.routed_scaling_factor_param", "id"),
    "ffn_routed_down.weight": ("block_sparse_moe.fc1_latent_proj.weight", "id"),
    "ffn_routed_up.weight": ("block_sparse_moe.fc2_latent_proj.weight", "id"),
    "ffn_routed_norm.weight": ("block_sparse_moe.latent_norm.weight", "id"),
    # llama.cpp w1/w2/w3 = gate/down/up
    "ffn_gate_shexp.weight": ("block_sparse_moe.shared_experts.w1.weight", "id"),
    "ffn_down_shexp.weight": ("block_sparse_moe.shared_experts.w2.weight", "id"),
    "ffn_up_shexp.weight": ("block_sparse_moe.shared_experts.w3.weight", "id"),
}
_TOP = {
    "token_embd.weight": ("model.embed_tokens.weight", "id"),
    "output_norm.weight": ("model.norm.weight", "id"),
    "output.weight": ("lm_head.weight", "id"),
    "output_hc_fn.weight": ("model.mhc_contract.hc_head_fn", "t"),
    "output_hc_base.weight": ("model.mhc_contract.hc_head_base", "id"),
    "output_hc_scale.weight": ("model.mhc_contract.hc_head_scale", "id"),
}
_ALPHAS = ("alpha_pre", "alpha_post", "alpha_res")

# Q8_0 tensors that the model applies only through the linear layer's forward, so
# they may stay int8 (dense_quant): gguf suffix -> module path under
# "model.layers.N." (for a merged layer, the child name of the model's
# packed_modules_mapping). Left out because the layers read the weight itself:
# attn_output_a (grouped projection), the compressor matrices, DSA's attn_k_b and
# attn_v_b; and the BF16 / F32 tensors.
_INT8_HCA = {
    "attn_gate.weight": "attn.o_gate",
    "attn_q_a.weight": "attn.linear_q_down_proj",
    "attn_kv.weight": "attn.linear_kv_proj",
    "attn_q_b.weight": "attn.wq_b",
    "attn_output_b.weight": "attn.wo_b",
}
_INT8_DSA = {
    "attn_gate.weight": "attn.o_gate",
    "attn_q_a.weight": "attn.q_a_proj",
    "attn_kv_a_mqa.weight": "attn.kv_a_proj_with_mqa",
    "attn_q_b.weight": "attn.q_b_proj",
    "attn_output.weight": "attn.wo_b",
}
_INT8_DENSE_FFN = {f"ffn_{p}.weight": f"ffn.{p}_proj" for p in ("gate", "up", "down")}
_INT8_MOE = {
    "ffn_routed_down.weight": "ffn.fc1_latent_proj",
    "ffn_routed_up.weight": "ffn.fc2_latent_proj",
    **{
        f"ffn_{p}_shexp.weight": f"ffn.shared_experts.{p}_proj"
        for p in ("gate", "up", "down")
    },
}


def _k(meta: dict, name: str) -> Any:
    key = f"{ARCH}.{name}"
    if key not in meta:
        raise ValueError(f"GGUF metadata {key!r} is missing")
    return meta[key]


def _k_general(meta: dict, name: str, default: int) -> int:
    return meta.get(f"tokenizer.ggml.{name}", default)


def _same_rope(field: str, got: Any, want: Any) -> bool:
    if field == "type":
        return got == want
    return isinstance(got, (int, float)) and abs(got - want) <= 1e-6 * abs(want)


def output_names(hf: str, op: str) -> list[str]:
    """Checkpoint names produced by a tensor mapped to ``hf`` with transform ``op``."""
    if op == "scale3":
        return [f"{hf.rsplit('.', 1)[0]}.{a}" for a in _ALPHAS]
    if op == "routers":
        return [hf, hf + "_1"]
    return [hf]


class Ernie55Arch(GgufArch):
    """ERNIE 5.5 Flash: hybrid HCA / MLA-DSA attention, one dense layer, then latent MoE."""

    name = ARCH
    lm_prefix = "model."

    def num_layers(self, model: GgufModel) -> int:
        return int(_k(model.meta, "block_count")) - int(
            model.meta.get(f"{ARCH}.nextn_predict_layers", 0)
        )

    def layer_kinds(self, model: GgufModel) -> list[str]:
        """``"hca"`` (compress ratio > 0) or ``"dsa"`` (stored as ratio 0) per layer."""
        n = self.num_layers(model)
        ratios = list(_k(model.meta, "attention.compress_ratios"))
        if len(ratios) < n or any(int(r) < 0 for r in ratios[:n]):
            raise ValueError(f"unexpected compress_ratios {ratios[:n]}")
        return ["hca" if int(r) > 0 else "dsa" for r in ratios[:n]]

    def expert_layers(self, model: GgufModel) -> list[int]:
        n = self.num_layers(model)
        first = int(_k(model.meta, "leading_dense_block_count"))
        if not 0 <= first < n:
            raise ValueError(
                f"leading_dense_block_count {first} out of range for {n} layers"
            )
        for layer in range(n):
            have = [
                p
                for p in ("gate", "up", "down")
                if f"blk.{layer}.ffn_{p}_exps.weight" in model.tensors
            ]
            if len(have) != (0 if layer < first else 3):
                raise ValueError(
                    f"layer {layer}: unexpected routed expert tensors {have}"
                )
        return list(range(first, n))

    def activation(self, model: GgufModel) -> ExpertActivation:
        return ExpertActivation(
            "situ",
            float(_k(model.meta, "activation.situ_beta")),
            float(_k(model.meta, "activation.situ_linear_beta")),
        )

    def build_text_config(self, model: GgufModel) -> dict[str, Any]:
        """Checkpoint ``config.json`` keys that the GGUF determines."""
        m = model.meta
        n = self.num_layers(model)
        rope_dim = int(_k(m, "rope.dimension_count"))
        ratios = [int(r) for r in _k(m, "attention.compress_ratios")[:n]]
        return dict(
            hidden_size=int(_k(m, "embedding_length")),
            num_hidden_layers=n,
            num_attention_heads=int(_k(m, "attention.head_count")),
            num_key_value_heads=int(_k(m, "attention.head_count_kv")),
            head_dim=int(_k(m, "attention.key_length_swa")),
            v_head_dim=int(_k(m, "attention.value_length_swa")),
            vocab_size=int(model.tensors["token_embd.weight"].shape[0]),
            intermediate_size=int(_k(m, "feed_forward_length")),
            max_position_embeddings=int(_k(m, "context_length")),
            rms_norm_eps=float(_k(m, "attention.layer_norm_rms_epsilon")),
            rope_theta=float(_k(m, "rope.freq_base")),
            compress_rope_theta=float(_k(m, "attention.compress_rope_freq_base")),
            # the converter writes max(ratio, 0); the checkpoint marks MLA-DSA layers with -2
            compress_ratios=[r if r > 0 else -2 for r in ratios],
            sliding_window=int(_k(m, "attention.sliding_window")),
            o_groups=int(_k(m, "attention.output_group_count")),
            o_lora_rank=int(_k(m, "attention.output_lora_rank")),
            q_lora_rank=int(_k(m, "attention.q_lora_rank")),
            kv_lora_rank=int(_k(m, "attention.kv_lora_rank")),
            qk_rope_head_dim=rope_dim,
            hybrid_mla_qk_nope_head_dim=int(_k(m, "attention.key_length_mla"))
            - rope_dim,
            hybrid_mla_v_head_dim=int(_k(m, "attention.value_length_mla")),
            index_n_heads=int(_k(m, "attention.indexer.head_count")),
            index_head_dim=int(_k(m, "attention.indexer.key_length")),
            index_topk=int(_k(m, "attention.indexer.top_k")),
            hc_mult=int(_k(m, "hyper_connection.count")),
            hc_sinkhorn_iters=int(_k(m, "hyper_connection.sinkhorn_iterations")),
            hc_eps=float(_k(m, "hyper_connection.epsilon")),
            n_routed_experts=int(_k(m, "expert_count")),
            num_experts_per_tok=int(_k(m, "expert_used_count")),
            n_shared_experts=int(_k(m, "expert_shared_count")),
            moe_intermediate_size=int(_k(m, "expert_feed_forward_length")),
            moe_latent_size=int(_k(m, "expert_latent_length")),
            first_k_dense_replace=int(_k(m, "leading_dense_block_count")),
            norm_topk_prob=bool(_k(m, "expert_weights_norm")),
            activation_situ_beta=float(_k(m, "activation.situ_beta")),
            activation_situ_linear_beta=float(_k(m, "activation.situ_linear_beta")),
            hidden_act="situ",
            rope_scaling=dict(
                type=_k(m, "rope.scaling.type"),
                factor=float(_k(m, "rope.scaling.factor")),
                original_max_position_embeddings=int(
                    _k(m, "rope.scaling.original_context_length")
                ),
                beta_fast=float(_k(m, "rope.scaling.yarn_beta_fast")),
                beta_slow=float(_k(m, "rope.scaling.yarn_beta_slow")),
            ),
        )

    def build_outer_config(
        self, model: GgufModel, gguf_path: str, extra_quant: dict | None = None
    ) -> dict[str, Any]:
        """``config.json`` of a model directory that serves this GGUF."""
        quant = {"quant_method": "pascal_gguf", "gguf_path": gguf_path}
        quant.update(extra_quant or {})
        return {
            "architectures": ["Ernie5_5_MoeForCausalLM"],
            "model_type": "ernie5_5_moe",
            "dtype": "float16",
            "tie_word_embeddings": False,
            "bos_token_id": int(_k_general(model.meta, "bos_token_id", 1)),
            "eos_token_id": int(_k_general(model.meta, "eos_token_id", 2)),
            "pad_token_id": int(_k_general(model.meta, "padding_token_id", 0)),
            **self.build_text_config(model),
            "quantization_config": quant,
        }

    def check_config(self, model: GgufModel, hf_text_config: Any) -> dict[str, Any]:
        want = self.build_text_config(model)
        bad = {}
        for key, val in want.items():
            got = getattr(hf_text_config, key, None)
            if isinstance(val, float) and isinstance(got, (int, float)):
                same = abs(got - val) <= 1e-6 * max(abs(val), 1e-12)  # GGUF stores fp32
            else:
                same = got == val
            if key == "rope_scaling":
                have = getattr(hf_text_config, "rope_parameters", None) or got
                same = isinstance(have, dict) and all(
                    _same_rope(
                        field,
                        have.get(
                            field, have.get("rope_type") if field == "type" else None
                        ),
                        v,
                    )
                    for field, v in val.items()
                )
                got = have
            if not same:
                bad[key] = (got, val)
        if bad:
            raise ValueError(f"config.json disagrees with the GGUF: {bad}")
        return want

    def _layer_map(self, kind: str, is_moe: bool) -> dict:
        return {
            **_COMMON,
            **(_HCA if kind == "hca" else _DSA),
            **(_MOE if is_moe else _DENSE_FFN),
        }

    def _plan(self, model: GgufModel, name: str) -> tuple[list[str], str]:
        """(checkpoint names, transform) of a dense tensor already known to be valid."""
        if name in _TOP:
            hf, op = _TOP[name]
            return output_names(hf, op), op
        m = _LAYER_RE.match(name)
        layer = int(m.group(1))
        kinds = self.layer_kinds(model)
        first = int(_k(model.meta, "leading_dense_block_count"))
        hf, op = self._layer_map(kinds[layer], layer >= first)[m.group(2)]
        return output_names(f"{LAYERS}{layer}.{hf}", op), op

    def classify(self, model: GgufModel, num_layers: int):
        """Classifies every tensor; raises on an unknown or a missing one."""
        from .inverse_map import Ledger

        led = Ledger({}, [], [], {})
        kinds = self.layer_kinds(model)
        moe = set(self.expert_layers(model))
        seen: dict[int, set[str]] = {i: set() for i in range(num_layers)}
        for name in model.tensors:
            m = _LAYER_RE.match(name)
            if name in _TOP:
                led.dense[name] = _TOP[name][0]
            elif m and int(m.group(1)) >= num_layers:
                led.ignored[name] = (
                    f"layer {m.group(1)} >= num_layers (MTP/extra block)"
                )
            elif _EXPERT_RE.match(name):
                led.expert.append(name)
            elif m and m.group(2) in self._layer_map(
                kinds[int(m.group(1))], int(m.group(1)) in moe
            ):
                seen[int(m.group(1))].add(m.group(2))
                led.dense[name] = "+".join(self._plan(model, name)[0])
            else:
                raise ValueError(f"unaccounted GGUF tensor {name}")
        for layer, have in seen.items():
            missing = set(self._layer_map(kinds[layer], layer in moe)) - have
            if missing:
                raise ValueError(
                    f"layer {layer} ({kinds[layer]}): missing tensors {sorted(missing)}"
                )
        missing = set(_TOP) - set(led.dense)
        if missing:
            raise ValueError(f"missing tensors {sorted(missing)}")
        return led

    def iter_dense(
        self,
        model,
        text_cfg,
        device,
        ledger=None,
        keep_quantized=frozenset(),
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yields ``(checkpoint name, tensor)`` for every dense tensor, plus the MultiMax pair from metadata."""
        from . import inverse_map as I

        led = ledger or self.classify(model, text_cfg["num_hidden_layers"])
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for gname in led.dense:
            names, op = self._plan(model, gname)
            t = model.tensors[gname]
            if gname in keep_quantized:
                if op != "id":
                    raise ValueError(f"{gname}: transform {op!r} has no quantized form")
                from .dense_quant import load_packed

                yield names[0], load_packed(t, "id", None, device)
                continue
            x = I.load_tensor(t, device)
            if op == "id":
                yield names[0], x
            elif op == "t":
                yield names[0], x.t().contiguous()
            elif op == "scale3":
                if x.numel() != 3:
                    raise ValueError(
                        f"{gname}: expected 3 scales, got {tuple(x.shape)}"
                    )
                for i, n in enumerate(names):
                    yield n, x[i : i + 1].clone()
            elif op == "routers":
                e = x.shape[0] // 2
                if x.shape[0] != 2 * int(_k(model.meta, "expert_count")):
                    raise ValueError(
                        f"{gname}: expected two routers, got {tuple(x.shape)}"
                    )
                yield names[0], x[:e].contiguous()
                yield names[1], x[e:].contiguous()
            else:  # kv_b_k / kv_b_v: converter split kv_b [h * (k + v), in] into k_b^T [h, in, k] and v_b [h, v, in]
                slot = pending.setdefault(names[0], {})
                slot[op] = x.transpose(1, 2) if op == "kv_b_k" else x
                if len(slot) == 2:
                    k, v = slot["kv_b_k"], slot["kv_b_v"]
                    yield (
                        names[0],
                        torch.cat([k, v], dim=1).reshape(-1, k.shape[-1]).contiguous(),
                    )
                    del pending[names[0]]
        if pending:
            raise ValueError(f"unpaired kv_b halves: {sorted(pending)}")
        mm = torch.tensor(
            list(_k(model.meta, "logit_multimax")), dtype=torch.float32, device=device
        )
        if mm.numel() != 8:
            raise ValueError(f"logit_multimax: expected 8 values, got {mm.numel()}")
        yield "model.lm_head.multimax_ranges", mm[:4].clone()
        yield "model.lm_head.multimax_ts", mm[4:].clone()

    def dense_index(self, model: GgufModel) -> tuple[dict, dict]:
        """The Q8_0 matrices that may stay int8, keyed by the model's module names.

        Returns:
            ``("model.layers.N.<module>.weight" -> [gguf name], gguf name -> "id")``.

        """
        n_layers = self.num_layers(model)
        kinds = self.layer_kinds(model)
        moe = set(self.expert_layers(model))
        hf_to_gguf: dict[str, list[str]] = {}
        transforms: dict[str, str] = {}
        for layer in range(n_layers):
            table = {
                **(_INT8_HCA if kinds[layer] == "hca" else _INT8_DSA),
                **(_INT8_MOE if layer in moe else _INT8_DENSE_FFN),
            }
            for suffix, module in table.items():
                name = f"blk.{layer}.{suffix}"
                if name in model.tensors:
                    hf_to_gguf[f"{LAYERS}{layer}.{module}.weight"] = [name]
                    transforms[name] = "id"
        return hf_to_gguf, transforms
