# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE (Apache-2.0), commit ba322a5;
# modified for this fork.
"""ERNIE 5.5 decoder: four hyper-connection streams around hybrid attention."""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.pascal_gguf import prefetch_hint
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton

from . import kernels, ops
from .attention import Ernie5_5DSAAttention, Ernie5_5HCAAttention
from .moe import Ernie5_5MLP, Ernie5_5MoE


def fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


@triton.jit
def _relu(x):
    # torch.relu: NaN stays NaN, -0.0 becomes +0.0.
    return tl.where(x <= 0, 0.0, x)


@triton.jit
def _multimax_kernel(logits_ptr, ranges_ptr, ts_ptr, stride, V, BLOCK: tl.constexpr):
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    ptrs = logits_ptr + tl.program_id(0).to(tl.int64) * stride + offs
    x = tl.load(ptrs, mask=mask)
    a = _relu(tl.load(ranges_ptr) - x)
    b = _relu(x - tl.load(ranges_ptr + 1))
    c = _relu(tl.load(ranges_ptr + 2) - x)
    d = _relu(x - tl.load(ranges_ptr + 3))
    # Same op order as the torch expression in multimax.
    y = x + tl.load(ts_ptr) * a
    y = y + tl.load(ts_ptr + 1) * b
    y = y + tl.load(ts_ptr + 2) * (c * c)
    y = y + tl.load(ts_ptr + 3) * (d * d)
    tl.store(ptrs, y, mask=mask)


class Ernie5_5ParallelLMHead(ParallelLMHead):
    """lm_head that also owns the learned multimax applied to its logits."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("multimax_ranges", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("multimax_ts", torch.zeros(4, dtype=torch.float32))

    def multimax(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply multimax; fp32 CUDA logits are updated in place."""
        r, t = self.multimax_ranges, self.multimax_ts
        if (
            logits.is_cuda
            and logits.dtype == torch.float32
            and logits.dim() == 2
            and logits.stride(1) == 1
        ):
            num_tokens, vocab = logits.shape
            if num_tokens and vocab:
                block = 2048
                _multimax_kernel[(num_tokens, triton.cdiv(vocab, block))](
                    logits,
                    r,
                    t,
                    logits.stride(0),
                    vocab,
                    BLOCK=block,
                    num_warps=4,
                    # No FMA contraction, so each op rounds like torch's.
                    enable_fp_fusion=False,
                )
            return logits
        return (
            logits
            + t[0] * (r[0] - logits).relu()
            + t[1] * (logits - r[1]).relu()
            + t[2] * (r[2] - logits).relu().square()
            + t[3] * (logits - r[3]).relu().square()
        )


class Ernie5_5DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        layer_id = extract_layer_index(prefix)
        if config.is_dsa_layer(layer_id):
            self.attn = Ernie5_5DSAAttention(vllm_config, prefix=f"{prefix}.attn")
        else:
            self.attn = Ernie5_5HCAAttention(vllm_config, prefix=f"{prefix}.attn")
        self.ffn: Ernie5_5MLP | Ernie5_5MoE
        if layer_id < config.first_k_dense_replace:
            self.ffn = Ernie5_5MLP(
                config,
                config.intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.ffn",
            )
        else:
            self.ffn = Ernie5_5MoE(
                config, quant_config=quant_config, prefix=f"{prefix}.ffn"
            )
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        mix_hc = (2 + config.hc_mult) * config.hc_mult
        hc_dim = config.hc_mult * config.hidden_size
        self.hc_attn_fn = fp32_param(mix_hc, hc_dim)
        self.hc_ffn_fn = fp32_param(mix_hc, hc_dim)
        self.hc_attn_base = fp32_param(mix_hc)
        self.hc_ffn_base = fp32_param(mix_hc)
        self.hc_attn_scale = fp32_param(3)
        self.hc_ffn_scale = fp32_param(3)
        self.hc_eps = config.hc_eps
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters

    def _mhc_pre(
        self, streams: torch.Tensor, kind: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return kernels.mhc_pre(
            streams,
            getattr(self, f"hc_{kind}_fn"),
            getattr(self, f"hc_{kind}_scale"),
            getattr(self, f"hc_{kind}_base"),
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )

    def forward(self, streams: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x, post, comb = self._mhc_pre(streams, "attn")
        x = self.attn(positions, self.attn_norm(x))
        streams = kernels.mhc_post(x, streams, post, comb)
        x, post, comb = self._mhc_pre(streams, "ffn")
        x = self.ffn(self.ffn_norm(x))
        return kernels.mhc_post(x, streams, post, comb)


class Ernie5_5Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Ernie5_5DecoderLayer(vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        if prefetch_hint.budget():
            moes = [
                layer.ffn
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if isinstance(layer.ffn, Ernie5_5MoE)
            ]
            for a, b in zip(moes, moes[1:]):
                if b.layer_id == a.layer_id + 1:
                    a.next_moe = (b,)
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        hc_dim = config.hc_mult * config.hidden_size
        self.hc_head_fn = fp32_param(config.hc_mult, hc_dim)
        self.hc_head_base = fp32_param(config.hc_mult)
        self.hc_head_scale = fp32_param(1)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            # Every stream starts as the token embedding.
            streams = inputs_embeds[:, None, :].repeat(1, self.config.hc_mult, 1)
        else:
            assert intermediate_tensors is not None
            streams = intermediate_tensors["hidden_states"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            streams = layer(streams, positions)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": streams})
        hidden_states = ops.mhc_head(
            streams,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.config.rms_norm_eps,
            self.config.hc_eps,
        )
        return self.norm(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The trailing layers belong to the MTP draft model, `mtp.*` to a
        # bundled draft model.
        num_layers = self.config.num_hidden_layers

        def is_target(name: str) -> bool:
            if name.startswith("mtp."):
                return False
            return not name.startswith("layers.") or (
                int(name.split(".")[1]) < num_layers
            )

        return load_ernie5_5_weights(
            self, ((name, w) for name, w in weights if is_target(name))
        )


def load_ernie5_5_weights(
    model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> set[str]:
    """Load mapper-renamed, dequantized weights whose names are relative to `model`.

    Stacked shards arrive with the ``shard_id`` attribute set by the mapper.
    Routed experts are not loaded here: they are served from the GGUF.
    """
    params_dict = dict(model.named_parameters())
    loaded_params: set[str] = set()
    for name, loaded_weight in weights:
        if is_pp_missing_parameter(name, model):
            continue
        shard_id = getattr(loaded_weight, "shard_id", None)
        param = params_dict[name]
        leaf = name.rpartition(".")[2]
        if leaf.startswith("hc_") and leaf.endswith("_fn"):
            # mHC mixers are stored as [in, out].
            param.data.copy_(loaded_weight.t())
        elif leaf in ("hc_attn_scale", "hc_ffn_scale"):
            param.data[shard_id : shard_id + 1].copy_(loaded_weight)  # type: ignore[operator]
        elif name.endswith(".ffn.gate.weight"):
            # The two split-feature routers share one [2E, H] GEMM.
            rows = loaded_weight.shape[0]
            start = (shard_id or 0) * rows
            param.data[start : start + rows].copy_(loaded_weight)
        elif shard_id is not None:
            param.weight_loader(param, loaded_weight, shard_id)
        else:
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
        loaded_params.add(name)
    return loaded_params


def _hc_rules(ckpt: str, kind: str) -> dict[str, tuple[str, int]]:
    return {
        f".{ckpt}_hyper_connection.alpha_{alpha}": (f".hc_{kind}_scale", i)
        for i, alpha in enumerate(("pre", "post", "res"))
    }


# Every pattern spans whole dotted segments so that e.g. `.wk.` cannot match
# inside `linear_wkv`. Substring rules apply in order, first match only.
ernie5_5_mapper = WeightsMapper(
    orig_to_new_substr={
        ".transformer_layer.": ".",
        ".self_attn.core_attention.softmax_offset": ".attn.attn_sink",
        ".self_attn.core_attention.": ".attn.",
        ".self_attn.gate_proj.": ".attn.o_gate.",
        ".self_attn.vha_postmix_": ".attn.vha.",
        ".self_attn.q_layernorm.": ".attn.q_norm.",
        ".self_attn.kv_layernorm.": ".attn.kv_norm.",
        ".self_attn.linear_q_up_proj.": ".attn.wq_b.",
        ".self_attn.linear_o_group_proj": ".attn.wo_a",
        ".self_attn.o_proj.": ".attn.wo_b.",
        ".self_attn.": ".attn.",
        ".block_sparse_moe.": ".ffn.",
        ".mlp.": ".ffn.",
        ".shared_experts.w2.": ".shared_experts.down_proj.",
        ".input_layernorm.": ".attn_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
        ".self_attention_hyper_connection.mapping_proj.weight": ".hc_attn_fn",
        ".self_attention_hyper_connection.bias": ".hc_attn_base",
        ".mlp_hyper_connection.mapping_proj.weight": ".hc_ffn_fn",
        ".mlp_hyper_connection.bias": ".hc_ffn_base",
    },
    orig_to_new_stacked={
        ".attn.linear_q_down_proj.": (".attn.fused_wqa_wkv.", 0),
        ".attn.linear_kv_proj.": (".attn.fused_wqa_wkv.", 1),
        ".attn.q_a_proj.": (".attn.fused_qkv_a_proj.", 0),
        ".attn.kv_a_proj_with_mqa.": (".attn.fused_qkv_a_proj.", 1),
        ".compressor.linear_wkv.": (".compressor.fused_wkv_wgate.", 0),
        ".compressor.linear_wgate.": (".compressor.fused_wkv_wgate.", 1),
        ".indexer.wk.": (".indexer.wk_weights_proj.", 0),
        ".indexer.weights_proj.": (".indexer.wk_weights_proj.", 1),
        ".shared_experts.w1.": (".shared_experts.gate_up_proj.", 0),
        ".shared_experts.w3.": (".shared_experts.gate_up_proj.", 1),
        ".ffn.gate_proj.": (".ffn.gate_up_proj.", 0),
        ".ffn.up_proj.": (".ffn.gate_up_proj.", 1),
        ".ffn.gate.weight_1": (".ffn.gate.weight", 1),
        **_hc_rules("self_attention", "attn"),
        **_hc_rules("mlp", "ffn"),
    },
    orig_to_new_prefix={
        "model.mhc_contract.": "model.",
        "model.lm_head.": "lm_head.",
    },
    orig_to_new_suffix={
        ".attn.wo_a": ".attn.wo_a.weight",
        ".attn.wo_a_scale_inv": ".attn.wo_a.weight_scale_inv",
    },
)


class Ernie5_5ForCausalLM(nn.Module, SupportsPP):
    hf_to_vllm_mapper = ernie5_5_mapper

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_wqa_wkv": ["linear_q_down_proj", "linear_kv_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "fused_wkv_wgate": ["linear_wkv", "linear_wgate"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = Ernie5_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = Ernie5_5ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return self.lm_head.multimax(logits)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
        if get_pp_group().is_last_rank:
            # Buffers: the loader's missing-parameter check does not see them.
            missing = {"lm_head.multimax_ranges", "lm_head.multimax_ts"} - loaded
            if missing:
                raise ValueError(f"MultiMax weights were not loaded: {sorted(missing)}")
        return loaded
