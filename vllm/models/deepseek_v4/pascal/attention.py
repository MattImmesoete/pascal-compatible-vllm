# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressed + sliding-window attention for pre-Hopper GPUs.

Parameters, projections and KV caches are those of
:class:`~vllm.models.deepseek_v4.attention.DeepseekV4Attention`; the compute is
plain torch (:mod:`.ops`) plus the row writer of :mod:`.kernels`. While a CUDA
graph is being captured the layer takes the paths whose shapes do not depend on
the data; eager calls (prefill) take the ones that skip unused rows.
Compressed ratios above 4 only (no overlapped compression, no indexer).
"""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.compressor import DeepseekCompressor

from . import ops
from .backends import PascalSparseSWABackend, PascalV4SparseBackend
from .kernels import write_rows

# Tokens whose rows are gathered and attended to at once.
CHUNK_TOKENS = 64


def rows_at(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    request: torch.Tensor,
    index: torch.Tensor,
) -> torch.Tensor:
    """Cache rows at per-request indices.

    Args:
        cache: ``[num_blocks, rows_per_block, D]`` (any strides).
        block_table: ``[num_requests, blocks]``.
        block_size: Rows per block.
        request: ``[T]`` row of ``block_table`` per token.
        index: ``[T, M]`` in-request row indices; negative entries return an
            arbitrary row and must be masked by the caller.

    Returns:
        ``[T, M, D]``.

    """
    assert cache.shape[1] == block_size, (cache.shape, block_size)
    index = index.clamp(min=0).long()
    request = request.long()[:, None].expand_as(index)
    blocks = block_table[request, index // block_size].long().clamp(min=0)
    return cache[blocks, index % block_size]


def capturing_graph() -> bool:
    """Whether the current stream is recording a CUDA graph."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class PascalDeepseekCompressor(DeepseekCompressor):
    """Torch version of the compressor for ratios without overlap."""

    register_jit_warmups = False

    def forward(
        self, kv_score: torch.Tensor, positions: torch.Tensor, rotary_emb
    ) -> None:
        """Store each token's state; write one cache row per completed group.

        Args:
            kv_score: ``[T, 2 * D]`` FP32 values and scores.
            positions: ``[T]`` token positions.
            rotary_emb: Rotary embedding applied to each completed row.

        """
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return
        state: Any = metadata[self.state_cache.prefix]
        num_tokens = state.slot_mapping.shape[0]
        positions = positions[:num_tokens].long()
        ratio, dim = self.compress_ratio, self.head_dim
        values, scores = kv_score[:num_tokens].split([dim, dim], dim=-1)
        scores = scores + self.ape[positions % ratio]
        state_cache = self.state_cache.kv_cache
        write_rows(state_cache, state.slot_mapping, torch.cat((values, scores), -1))

        compressed: Any = metadata[self.k_cache_prefix]
        slots = compressed.slot_mapping[:num_tokens]
        completes = (
            ((positions + 1) % ratio == 0) & (state.slot_mapping >= 0) & (slots >= 0)
        )
        requests = state.token_to_req_indices[:num_tokens]
        if capturing_graph():
            # Every token computes an entry; only completed groups store it.
            starts = torch.where(completes, positions - ratio + 1, 0)
            slots = torch.where(completes, slots, -1)
        else:
            ends = completes.nonzero(as_tuple=True)[0]
            if ends.numel() == 0:
                return
            starts = positions[ends] - ratio + 1
            requests, slots = requests[ends], slots[ends]
        rows = rows_at(
            state_cache,
            state.block_table,
            state.block_size,
            requests,
            starts[:, None] + torch.arange(ratio, device=positions.device),
        )
        entry = ops.compress_groups(
            rows[..., :dim], rows[..., dim:], self.norm.weight, self.rms_norm_eps
        )
        entry = ops.apply_tail_rope(entry, starts, rotary_emb.cos_sin_cache)
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        write_rows(kv_cache, slots, entry)


class PascalDeepseekV4Attention(DeepseekV4Attention):
    """DeepSeek-V4 layer with a plain-row FP16 cache and torch attention.

    Subclasses may change the head outputs (:meth:`_mix_heads`) and the grouped
    low-rank output (:meth:`_gate_output`).
    """

    backend_cls = PascalV4SparseBackend
    swa_backend_cls = PascalSparseSWABackend
    compressor_cls = PascalDeepseekCompressor
    use_fp8_ds_mla_layout = False
    plain_row_dtype = torch.float16
    register_jit_warmups = False

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ) -> None:
        super().__init__(vllm_config, prefix, topk_indices_buffer, aux_stream_list)
        if self.compressor is not None:
            # Compressed rows of the longest sequence: the width of captured calls.
            self.max_compressed_rows = max(
                vllm_config.model_config.max_model_len // self.compress_ratio, 1
            )
        if self.indexer is not None:
            raise NotImplementedError(
                "Pascal DeepSeek-V4 attention has no indexer (compress ratio 4)"
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        metadata = get_forward_context().attn_metadata
        num_tokens = hidden_states.shape[0]
        qr, kv = self._fused_wqa_wkv_gemm(hidden_states).split(
            [self.q_lora_rank, self.head_dim], dim=-1
        )
        qr = ops.rms_norm(qr, self.q_norm.weight, self.eps)
        kv = ops.rms_norm(kv, self.kv_norm.weight, self.eps)
        q = self._wq_b_proj(qr)
        q = (q[0] if isinstance(q, tuple) else q).view(
            num_tokens, self.n_local_heads, self.head_dim
        )
        cos_sin = self.rotary_emb.cos_sin_cache
        q = ops.apply_tail_rope(ops.rms_norm(q, None, self.eps), positions, cos_sin)
        kv_score = None
        if self.compressor is not None:
            weight = self.compressor.fused_wkv_wgate.weight
            w32 = ops.f32_cached(self.compressor, "wkv_wgate", lambda: weight.float())
            kv_score = hidden_states.float() @ w32.T

        if not isinstance(metadata, dict):
            # Model profiling: no caches yet. Keep the output shape.
            o = q.new_zeros(q.shape)
        else:
            slots = metadata[self.swa_cache_layer.prefix].slot_mapping  # type: ignore[attr-defined]
            actual = slots.shape[0]
            write_rows(
                self.swa_cache_layer.kv_cache,
                slots,
                ops.apply_tail_rope(kv[:actual], positions[:actual], cos_sin),
            )
            if self.compressor is not None:
                self.compressor(kv_score, positions, self.rotary_emb)
            o = self._attend(q, positions, metadata)
        return self._o_proj(o, positions, qr)

    def _attend(
        self, q: torch.Tensor, positions: torch.Tensor, metadata: dict
    ) -> torch.Tensor:
        swa = metadata[self.swa_cache_layer.prefix]
        compressed = metadata[self.prefix] if self.compressor is not None else None
        num_tokens = swa.slot_mapping.shape[0]
        requests = swa.token_to_req_indices[:num_tokens]
        positions = positions[:num_tokens].long()
        device = q.device
        window = torch.arange(self.window_size, device=device)
        # Padding rows (no slot) produce nothing.
        out = q.new_zeros(q.shape)
        widths = None
        if compressed is not None and not capturing_graph():
            # One read-back for every chunk's visible-row count instead of a device sync per chunk.
            seen_all = (positions + 1) // self.compress_ratio
            widths = torch.stack(
                [c.max() for c in seen_all.split(CHUNK_TOKENS)]
            ).tolist()
        for start in range(0, num_tokens, CHUNK_TOKENS):
            chunk = slice(start, min(start + CHUNK_TOKENS, num_tokens))
            pos, req = positions[chunk], requests[chunk]
            index = pos[:, None] - self.window_size + 1 + window[None, :]
            rows = rows_at(
                self.swa_cache_layer.kv_cache,
                swa.block_table,
                swa.block_size,
                req,
                index,
            )
            valid = index >= 0
            if compressed is not None:
                seen = (pos + 1) // self.compress_ratio
                # Capture cannot read the data: take every possible row then.
                width = (
                    self.max_compressed_rows
                    if widths is None
                    else widths[start // CHUNK_TOKENS]
                )
                if width:
                    cols = torch.arange(width, device=device)
                    cols = cols[None, :].expand(pos.shape[0], width)
                    visible = cols < seen[:, None]
                    old = rows_at(
                        self.kv_cache,
                        compressed.block_table,
                        compressed.block_size // self.compress_ratio,
                        req,
                        torch.where(visible, cols, 0),
                    )
                    rows = torch.cat((rows, old), dim=1)
                    valid = torch.cat((valid, visible), dim=1)
            out[chunk] = ops.attend(
                q[chunk], rows, rows, valid, self.attn_sink, self.scale
            ).to(out.dtype)
        out[:num_tokens].masked_fill_(swa.slot_mapping[:, None, None] < 0, 0)
        return out

    def _mix_heads(self, o: torch.Tensor) -> torch.Tensor:
        return o

    def _gate_output(self, grouped: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
        return grouped

    def _o_proj(
        self, o: torch.Tensor, positions: torch.Tensor, qr: torch.Tensor | None = None
    ) -> torch.Tensor:
        o = ops.apply_tail_rope(
            o, positions, self.rotary_emb.cos_sin_cache, inverse=True
        )
        grouped = ops.group_proj(
            self._mix_heads(o), self.wo_a.weight, self.n_local_groups
        )
        out = self.wo_b(self._gate_output(grouped, qr))
        return out[0] if isinstance(out, tuple) else out

    def forward_mqa(self, q, kv, positions, output) -> None:
        raise NotImplementedError("PascalDeepseekV4Attention runs through forward()")
