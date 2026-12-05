# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE (Apache-2.0), commit ba322a5;
# modified for this fork.
"""HCA and MLA-DSA attention layers of ERNIE 5.5.

HCA is DeepSeek-V4 attention plus a head mix (VHA) and a low-rank output gate.
DSA is absorbed MLA over the sliding window plus the top-k older tokens picked
by an indexer. Both are plain torch (correct first) and run eagerly.
"""

import math
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.pascal_gguf.graph_break import (
    eager_break,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.deepseek_v4.pascal import ops as dsv4_ops
from vllm.models.deepseek_v4.pascal.attention import (
    PascalDeepseekV4Attention,
    rows_at,
)
from vllm.models.deepseek_v4.pascal.kernels import write_rows
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from . import ops
from .backends import ErnieDSABackend

# DSA tokens whose rows are scored, gathered and attended to at once.
DSA_CHUNK_TOKENS = 32


def _require_single_attention_rank() -> None:
    if get_tensor_model_parallel_world_size() != 1:
        raise NotImplementedError("ERNIE 5.5 supports tensor_parallel_size=1 only")


class VHAMix(nn.Module):
    """Head mix ``o[h] <- sum_g matrix[h, g] * o[g]``.

    ``matrix`` is ``I + V @ U^T``; the GGUF stores the product, not ``U``/``V``.
    """

    def __init__(self, num_heads: int) -> None:
        super().__init__()
        self.matrix = nn.Parameter(
            torch.empty(num_heads, num_heads, dtype=torch.float32), requires_grad=False
        )

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [num_tokens, num_heads, head_dim]
        return torch.matmul(self.matrix, o.float()).to(o.dtype)


class Ernie5_5HCAAttention(PascalDeepseekV4Attention):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ) -> None:
        _require_single_attention_rank()
        super().__init__(vllm_config, prefix, topk_indices_buffer, aux_stream_list)
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAMix(self.n_heads)

    def _mix_heads(self, o: torch.Tensor) -> torch.Tensor:
        return self.vha(o)

    def _gate_output(self, grouped: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
        gate = self.o_gate(qr)
        gate = gate[0] if isinstance(gate, tuple) else gate
        return grouped * torch.sigmoid(gate)


class Ernie5_5Indexer(nn.Module):
    """Parameters of the indexer that picks the DSA layer's top-k tokens."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.wq_b = ReplicatedLinear(
            config.mla_q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.head_dim, self.n_head],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6)
        # NeoX-style rotation of the leading values of each head.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters={
                **config.mla_rope_parameters,
                "partial_rotary_factor": config.mla_qk_rope_head_dim / self.head_dim,
            },
        )
        # Keys are normalized to unit scale by the weights.
        self.weight_scale = 1.0 / math.sqrt(self.head_dim * self.n_head)

    def forward(
        self, hidden_states: torch.Tensor, q_c: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query heads ``[T, H, D]``, keys ``[T, D]`` and head weights ``[T, H]``."""
        q, _ = self.wq_b(q_c)
        q = q.view(-1, self.n_head, self.head_dim)
        projected, _ = self.wk_weights_proj(hidden_states)
        keys, weights = projected.split([self.head_dim, self.n_head], dim=-1)
        keys = self.k_norm(keys)
        # Gather the rows first: converting the whole table (millions of positions) to fp32 on every call cost more
        # than the rest of the layer's decode step. The gathered rows are the same values, so the result is identical.
        rows = self.rotary_emb.cos_sin_cache[positions].float()
        q, keys = self.rotary_emb.forward_static(
            torch.arange(rows.shape[0], device=rows.device),
            q.float(),
            keys.float(),
            self.head_dim,
            self.rotary_emb.rotary_dim,
            rows,
            True,
        )
        return q, keys.to(hidden_states.dtype), weights.float() * self.weight_scale  # type: ignore[union-attr]


class Ernie5_5DSAAttention(nn.Module, AttentionLayerBase):
    """MLA layer with a DSA indexer, attention sink, VHA and an output gate."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        _require_single_attention_rank()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.num_heads = config.mla_num_heads
        self.q_lora_rank = config.mla_q_lora_rank
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        self.window = config.sliding_window
        self.top_k = config.index_topk
        self.eps = config.rms_norm_eps
        self.key_dim = self.kv_lora_rank + self.qk_rope_head_dim
        # One cache row: [kv latent | rotary part | indexer key].
        self.row_dim = self.key_dim + config.index_head_dim
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )
        self.prefix = prefix
        self.kv_cache = torch.tensor([])
        static_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        # Named like the HCA output projection so one mapper rule covers both.
        self.wo_b = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAMix(self.num_heads)
        self.attn_sink = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        self.indexer = Ernie5_5Indexer(vllm_config, prefix=f"{prefix}.indexer")

    def get_attn_backend(self) -> type[ErnieDSABackend]:
        return ErnieDSABackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MLAAttentionSpec:
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.row_dim,
            dtype=vllm_config.model_config.dtype,
            cache_dtype_str="auto",
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C]
        self.kv_cache = kv_cache.squeeze(1)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q_c, kv_pe = self.fused_qkv_a_proj(hidden_states)[0].split(
            [self.q_lora_rank, self.key_dim], dim=-1
        )
        q_c = dsv4_ops.rms_norm(q_c, self.q_a_layernorm.weight, self.eps)
        q = self.q_b_proj(q_c)[0].view(num_tokens, self.num_heads, self.qk_head_dim)
        kv_c, k_pe = kv_pe.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c = dsv4_ops.rms_norm(kv_c, self.kv_a_layernorm.weight, self.eps)
        cos_sin = self.rotary_emb.cos_sin_cache
        q_pe = dsv4_ops.apply_tail_rope(
            q[..., self.qk_nope_head_dim :], positions, cos_sin
        )
        k_pe = dsv4_ops.apply_tail_rope(k_pe, positions, cos_sin)

        # kv_b holds, per head, the key rows then the value rows. The key part is
        # absorbed into the query, the value part applied to the attention output.
        kv_b = self.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        k_b, v_b = kv_b.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        k_b32 = dsv4_ops.f32_cached(self, "k_b", lambda: k_b.float())
        q_abs = torch.einsum(
            "thd,hdk->thk", q[..., : self.qk_nope_head_dim].float(), k_b32
        )
        query = torch.cat((q_abs, q_pe.float()), dim=-1)
        index_q, index_keys, index_weights = self.indexer(hidden_states, q_c, positions)

        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            # Model profiling: no caches yet. Keep the output shape.
            latent = query.new_zeros((num_tokens, self.num_heads, self.kv_lora_rank))
        else:
            layer_metadata: Any = metadata[self.prefix]
            actual = layer_metadata.slot_mapping.shape[0]
            write_rows(
                self.kv_cache,
                layer_metadata.slot_mapping,
                torch.cat((kv_c[:actual], k_pe[:actual], index_keys[:actual]), dim=-1),
            )
            latent = query.new_empty((num_tokens, self.num_heads, self.kv_lora_rank))
            _attend_into(
                latent,
                query,
                index_q,
                index_weights,
                positions,
                layer_metadata.slot_mapping,
                layer_metadata.token_to_req_indices,
                layer_metadata.block_table,
                layer_metadata.block_size,
                self,
            )
        o = torch.einsum(
            "thk,hvk->thv",
            latent,
            dsv4_ops.f32_cached(self, "v_b", lambda: v_b.float()),
        )
        o = self.vha(o.to(hidden_states.dtype))
        gate = torch.sigmoid(self.o_gate(q_c))
        return self.wo_b(o.flatten(1) * gate)

    def attend_into(
        self,
        out: torch.Tensor,
        query: torch.Tensor,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        token_to_req_indices: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
    ) -> None:
        """Attention in the latent space over each token's selected rows.

        Fills ``out`` ``[T, H, kv latent]``; padding tokens get zeros. The work
        depends on the data (how many rows each request holds).
        """
        out.zero_()
        num_tokens = slot_mapping.shape[0]
        positions = positions[:num_tokens].long()
        requests = token_to_req_indices[:num_tokens]
        valid_token = slot_mapping >= 0
        scale = self.qk_head_dim**-0.5
        # A step's tokens are grouped by request.
        _, counts = torch.unique_consecutive(requests, return_counts=True)
        start = 0
        for count in counts.tolist():
            end = start + count
            real = valid_token[start:end].nonzero(as_tuple=True)[0] + start
            start = end
            if real.numel() == 0:
                continue
            request = requests[real[:1]]
            seen = int(positions[real].max()) + 1
            history = torch.arange(seen, device=query.device)[None, :]
            # The indexer keys of this request, gathered once per step.
            keys = rows_at(
                self.kv_cache[..., self.key_dim :],
                block_table,
                block_size,
                request,
                history,
            )[0]
            for chunk in real.split(DSA_CHUNK_TOKENS):
                scores = ops.indexer_scores(index_q[chunk], keys, index_weights[chunk])
                index, valid = ops.dsa_selection(
                    scores, positions[chunk], self.window, self.top_k
                )
                rows = rows_at(
                    self.kv_cache,
                    block_table,
                    block_size,
                    request.expand(chunk.shape[0]),
                    index,
                )[..., : self.key_dim]
                out[chunk] = dsv4_ops.attend(
                    query[chunk],
                    rows,
                    rows[..., : self.kv_lora_rank],
                    valid,
                    self.attn_sink,
                    scale,
                ).to(out.dtype)


def _attend_stub(out: torch.Tensor, *args) -> None:
    out.zero_()


@eager_break(_attend_stub)
def _attend_into(
    out: torch.Tensor,
    query: torch.Tensor,
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    layer: Ernie5_5DSAAttention,
) -> None:
    """:meth:`Ernie5_5DSAAttention.attend_into` as a CUDA graph break point."""
    layer.attend_into(
        out,
        query,
        index_q,
        index_weights,
        positions,
        slot_mapping,
        token_to_req_indices,
        block_table,
        block_size,
    )
