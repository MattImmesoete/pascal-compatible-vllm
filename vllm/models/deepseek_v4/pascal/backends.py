# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention backends of the pre-Hopper DeepSeek-V4 layers.

They reuse the core cache layouts and metadata builders and drop the parts that
only feed FlashMLA: its tile scheduler and the pre-built compressed top-k.
"""

import torch

from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.v1.attention.backend import (
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWABackend,
    DeepseekSparseSWAMetadataBuilder,
)

# Pascal, Volta, Turing, Ampere and Ada: the generations without FlashMLA.
PRE_HOPPER = (6, 7, 8)


class PascalSparseSWAMetadataBuilder(DeepseekSparseSWAMetadataBuilder):
    def build_tile_scheduler(self, num_decode_tokens: int) -> dict:
        # Zero decode tokens: every layer type maps to "no FlashMLA plan".
        return super().build_tile_scheduler(0)


class PascalSparseSWABackend(DeepseekSparseSWABackend):
    """Raw sliding-window cache."""

    @staticmethod
    def get_name() -> str:
        return "PASCAL_SPARSE_SWA"

    @staticmethod
    def get_builder_cls() -> type[PascalSparseSWAMetadataBuilder]:
        return PascalSparseSWAMetadataBuilder


class PascalV4SparseMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    def _build_c128a_metadata(
        self, cm: CommonAttentionMetadata, req_id_per_token: torch.Tensor
    ) -> dict[str, torch.Tensor | None]:
        # The layer derives the visible compressed rows from the positions.
        return {}


class PascalV4SparseBackend(DeepseekV4SparseMLABackend):
    """Compressed cache of a DeepSeek-V4 layer."""

    supported_dtypes = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes = ["auto"]

    @staticmethod
    def get_name() -> str:
        return "PASCAL_V4_SPARSE"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(128)]

    @staticmethod
    def get_builder_cls() -> type[PascalV4SparseMetadataBuilder]:
        return PascalV4SparseMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return capability.major in PRE_HOPPER

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER
