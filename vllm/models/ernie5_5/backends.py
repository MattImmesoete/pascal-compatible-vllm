# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache backend of the ERNIE 5.5 DSA layers.

One full-context paged cache per layer; each token's row is
``[kv latent | rotary part | indexer key]``. The layer scores and selects rows
itself, so the metadata is only the block table and the slots.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.models.deepseek_v4.pascal.backends import PRE_HOPPER
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


@dataclass
class ErnieDSAMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_requests, blocks]
    slot_mapping: torch.Tensor  # [num_tokens], -1 for padding
    block_size: int
    token_to_req_indices: torch.Tensor  # [num_tokens]


class ErnieDSAMetadataBuilder(AttentionMetadataBuilder[ErnieDSAMetadata]):
    # The layer's data-dependent part is a break point of the graph; the metadata
    # is the runner's own block table and slot buffers.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.token_to_req_indices = torch.zeros(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=self.device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> ErnieDSAMetadata:
        return ErnieDSAMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            block_size=self.kv_cache_spec.block_size,
            token_to_req_indices=common_attn_metadata.token_to_req_indices(
                self.token_to_req_indices
            ),
        )


class ErnieDSABackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto"]  # type: ignore[assignment]

    @staticmethod
    def get_name() -> str:
        return "ERNIE_DSA"

    @staticmethod
    def get_builder_cls() -> type[ErnieDSAMetadataBuilder]:
        return ErnieDSAMetadataBuilder

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("ERNIE DSA attention runs in the layer itself")

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # This row differs in size from the other layers' rows; block-outermost
        # packing lets every cache keep its own page size.
        return (KVCacheLayout.BLHNC,)

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return capability.major in PRE_HOPPER
