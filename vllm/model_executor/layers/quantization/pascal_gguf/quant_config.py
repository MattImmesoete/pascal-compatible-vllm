# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config selecting the Pascal GGUF streamed-expert path.

Routed experts allocate **no** device parameters: the router's selection is
executed from the compact GGUF backing store (:mod:`.expert_store`). Dense linear
layers are plain fp16 parameters filled by :mod:`.loader`; the PLE n-gram table
is host-resident (:class:`.runtime.PleTable`). The path is opt-in
(``quantization_config.quant_method == "pascal_gguf"``). Any CUDA GPU of compute
capability 6.1 or newer (the expert kernels build for the device they run on and
need ``__dp4a``); Pascal-only kernels elsewhere stay gated to sm_61.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

import regex as re
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.utils.torch_utils import direct_register_custom_op

from .expert_store import AUTO_SLOTS, SWIGLU
from .graph_break import eager_break, mark_streamed_gguf_in_use, segmented_graph_opt_in
from .runtime import PascalGgufRuntime, PleTable, get_runtime

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

_LAYER_RE = re.compile(r"layers\.(\d+)\.")
_PLE_TABLES: dict[str, PleTable] = {}

logger = logging.getLogger(__name__)


def _ple_lookup(ids: torch.Tensor, out: torch.Tensor, key: str) -> None:
    out.copy_(_PLE_TABLES[key].lookup(ids, out.dtype))


@eager_break(lambda out, *_: out.zero_())
def _moe_into(
    out: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cfg: "PascalGgufConfig",
    layer_idx: int,
) -> None:
    ex = cfg.runtime().executor(x.device)
    out.copy_(ex.run(layer_idx, x, topk_ids, topk_weights))


def _ple_lookup_fake(ids: torch.Tensor, out: torch.Tensor, key: str) -> None:
    return


_PLE_OP_REGISTERED = False


def _register_ple_lookup_op() -> None:
    """Registers the PLE custom op on first use (finding F6).

    ``direct_register_custom_op`` populates the ``torch.ops.vllm`` namespace --
    a process-global effect every quantized-model user paid for when this
    module was imported eagerly. Registering here, on the first PLE embedding
    call instead, keeps the import side-effect free. Idempotent: torch raises
    on double registration, hence the flag.
    """
    global _PLE_OP_REGISTERED
    if _PLE_OP_REGISTERED:
        return
    direct_register_custom_op(
        op_name="pascal_gguf_ple_lookup",
        op_func=eager_break(lambda ids, out, key: out.zero_())(_ple_lookup),
        mutates_args=["out"],
        fake_impl=_ple_lookup_fake,
    )
    _PLE_OP_REGISTERED = True


def layer_index(prefix: str) -> int:
    """Extracts the decoder layer index from a module prefix."""
    m = _LAYER_RE.search(prefix if prefix.endswith(".") else prefix + ".")
    if not m:
        raise ValueError(f"cannot find a layer index in prefix {prefix!r}")
    return int(m.group(1))


def parse_cache_slots(value: int | str) -> int | tuple[int, ...]:
    """Expert cache slots per layer: one count, or ``"a,b,..."`` with one count per
    CUDA device index (cards with different free memory or host links).

    Raises:
        ValueError: On an empty entry or a negative count.

    """
    if str(value).strip().lower() == "auto":
        return (
            AUTO_SLOTS  # sized per card from its free memory when the executor is built
        )
    counts = tuple(int(v) for v in str(value).split(","))
    if min(counts) < 0:
        raise ValueError(f"expert cache slots must be >= 0, got {value!r}")
    return counts[0] if len(counts) == 1 else counts


class PascalGgufConfig(QuantizationConfig):
    """Config for the streamed-expert GGUF path.

    Args:
        gguf_path: First shard of the GGUF checkpoint.
        workspace_experts: Experts expanded at once on the device.
        compute_dtype: ``float32`` (default, exact reference) or ``float16``.

    """

    def __init__(
        self,
        gguf_path: str,
        workspace_experts: int = 8,
        compute_dtype: str = "float32",
        expand_backend: str = "torch",
        expert_cache_slots: int = 0,
    ) -> None:
        super().__init__()
        self._refuse_unsafe_padding()
        from .defaults import apply as apply_architecture_defaults

        apply_architecture_defaults(
            gguf_path
        )  # best measured settings of the checkpoint's architecture; never overrides
        self.expand_backend = os.environ.get("PASCAL_GGUF_EXPAND") or expand_backend
        self.expert_cache_slots = parse_cache_slots(
            os.environ.get("PASCAL_GGUF_CACHE_SLOTS") or expert_cache_slots
        )
        from .entry import gguf_architecture

        self.is_glimmer = gguf_architecture(gguf_path) == "muse-glimmer"
        self.gguf_path = gguf_path
        self.workspace_experts = workspace_experts
        self.compute_dtype = compute_dtype

    @classmethod
    def _refuse_unsafe_padding(cls) -> None:
        """Refuses the unmarked-padding mode unless it is explicitly opted into.

        The expert cache and the streamed-executor contract are only safe for
        CUDA-graph padding because ``VLLM_MOE_SKIP_PADDING`` (default ``"1"``)
        marks padding rows so their ids are skipped (``model_runner.py`` marks
        them, ``expert_store.run`` skips ``-1``). With it off, a padded row
        routes on stale hidden states: up to 10 spurious experts per layer,
        expert-cache LRU pollution, and a non-finite stale row trips the
        finite-weights check, killing the step for every co-batched request.
        """
        if envs.VLLM_MOE_SKIP_PADDING:
            return
        if os.environ.get("PASCAL_GGUF_ALLOW_UNSAFE_PADDING") != "1":
            raise ValueError(
                "pascal_gguf requires VLLM_MOE_SKIP_PADDING=1: with it off, a "
                "CUDA-graph padding row routes on stale hidden states (spurious "
                "experts pollute the expert-cache LRU, and a non-finite stale "
                "row trips the finite-weights check, killing the step for every "
                "co-batched request). Set VLLM_MOE_SKIP_PADDING=1, or set "
                "PASCAL_GGUF_ALLOW_UNSAFE_PADDING=1 to opt into the unsafe "
                "padding mode for debugging."
            )
        logger.warning(
            "pascal_gguf runs with VLLM_MOE_SKIP_PADDING=0 "
            "(PASCAL_GGUF_ALLOW_UNSAFE_PADDING=1): padding rows route on stale "
            "hidden states; expect expert-cache pollution and finite-weights "
            "failures under CUDA-graph padding."
        )

    @classmethod
    def get_name(cls) -> str:  # type: ignore[override]
        return "pascal_gguf"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 61

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PascalGgufConfig":
        if config.get("quant_method") != "pascal_gguf" or "gguf_path" not in config:
            raise ValueError("pascal_gguf requires quantization_config.gguf_path")
        return cls(
            config["gguf_path"],
            int(config.get("workspace_experts", 8)),
            str(config.get("compute_dtype", "float32")),
            str(config.get("expand_backend", "torch")),
            int(config.get("expert_cache_slots", 0)),
        )

    def runtime(self) -> PascalGgufRuntime:
        return get_runtime(
            self.gguf_path,
            self.workspace_experts,
            self.compute_dtype,
            self.expand_backend,
            self.expert_cache_slots,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        if self.is_glimmer:
            from .glimmer import CompactLinear

            if isinstance(layer, (LinearBase, ParallelLMHead)):
                return CompactLinear()
            return None
        mark_streamed_gguf_in_use()

        if isinstance(layer, ParallelLMHead):
            return self._lm_head_method(layer)
        if isinstance(layer, LinearBase):
            from .dense_quant import (
                DEFAULT_PACKED,
                PascalGgufDenseLinearMethod,
                dense_quant_enabled,
                gguf_dense_index,
                resolve_dense_layer,
            )

            if dense_quant_enabled():
                rt = self.runtime()
                if getattr(self, "_dense_index", None) is None:
                    try:
                        self._dense_index = gguf_dense_index(rt.model)
                    except ValueError as exc:
                        # Not an indexable Qwen4Exp checkpoint (e.g. a metadata-free test fixture): keep every dense
                        # layer fp16, exactly as with PASCAL_GGUF_DENSE_QUANT=0. The loader validates real checkpoints.
                        logger.warning(
                            "pascal_gguf dense quant disabled: cannot index the GGUF dense tensors (%s)",
                            exc,
                        )
                        self._dense_index = ({}, {})
                hf_to_gguf, kinds = self._dense_index
                packed = {**DEFAULT_PACKED, **(self.packed_modules_mapping or {})}
                lm_prefix = rt.arch.lm_prefix if hf_to_gguf else "model.language_model."
                names = resolve_dense_layer(
                    prefix, hf_to_gguf, kinds, rt.model.tensors, packed, lm_prefix
                )
                if names is not None:
                    return PascalGgufDenseLinearMethod("Q8_0", names)
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            return PascalGgufStreamedMoEMethod(
                layer.moe_config, layer_index(prefix), self
            )
        return None

    def _lm_head_method(self, layer) -> QuantizeMethodBase | None:
        """The output head kept quantized (exact codes + scales, small-M kernel) when the GGUF stores it in a
        repackable format and this rank holds the whole, unpadded vocabulary; else None (fp16 embedding method).

        Decode reads 1.25 (Q6_K) or 1.06 (Q8_0) bytes per weight instead of 2, and verify / batched calls with
        2 <= M <= small_m_max() avoid cuBLAS fp16's skinny-M tile kernel (P40, 248320 x 2048: 2.05 vs 7.7 ms at
        M=4; 2.02 vs 3.46 ms at M=1). ``PASCAL_GGUF_DENSE_QUANT=0`` keeps the fp16 head, as for every dense layer.
        """
        from .dense_quant import (
            QTYPE_GROUP,
            PascalGgufDenseLinearMethod,
            dense_quant_enabled,
        )

        if not dense_quant_enabled() or getattr(layer, "tp_size", 1) != 1:
            return None
        t = self.runtime().model.tensors.get("output.weight")
        if t is None or t.qtype not in QTYPE_GROUP or t.shape[-1] % 32:
            return None
        if layer.num_embeddings_padded != t.shape[0]:
            return None
        return PascalGgufDenseLinearMethod(t.qtype, ["output.weight"])

    def get_ple_embedding_method(self, prefix: str) -> QuantizeMethodBase:
        mark_streamed_gguf_in_use()
        return PascalGgufPLEEmbeddingMethod(self)


def _check_activation(layer_idx: int, moe: FusedMoEConfig, stored) -> None:
    """The kernels apply the checkpoint's activation, so the model must ask for exactly that one.

    ``is_act_and_mul`` is true for every gated activation (SwiGLU, SiTU, ...) and
    therefore cannot tell them apart.

    Raises:
        ValueError: If the model's activation or its parameters differ from the GGUF's.

    """
    wanted = getattr(moe.activation, "value", moe.activation)
    if wanted != stored.name:
        raise ValueError(
            f"layer {layer_idx}: the model's expert activation is {wanted!r}, the GGUF's is {stored.name!r}"
        )
    if stored.name == "situ":
        beta, linear = moe.activation_situ_beta, moe.activation_situ_linear_beta
        linear = -1.0 if linear is None else linear
        if (
            beta is None
            or abs(beta - stored.beta) > 1e-6
            or abs(linear - stored.linear_beta) > 1e-6
        ):
            raise ValueError(
                f"layer {layer_idx}: SiTU betas of the model ({beta}, {linear}) differ from the GGUF's "
                f"({stored.beta}, {stored.linear_beta})"
            )


class PascalGgufStreamedMoEMethod(FusedMoEMethodBase):
    """Routed experts executed from compact storage; no expert parameters."""

    def __init__(self, moe: FusedMoEConfig, layer_idx: int, cfg: PascalGgufConfig):
        super().__init__(moe)
        self.layer_idx = layer_idx
        self.cfg = cfg

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if (
            self.moe.moe_parallel_config.tp_size != 1
            or self.moe.moe_parallel_config.ep_size != 1
        ):
            raise NotImplementedError(
                "pascal_gguf streamed experts support tp=1, ep=1 only"
            )
        le = self.cfg.runtime().store.layers[self.layer_idx]
        if (
            le.num_experts != num_experts
            or le.hidden != hidden_size
            or le.inter != intermediate_size_per_partition
            or not self.moe.is_act_and_mul
        ):
            raise ValueError(
                f"layer {self.layer_idx}: GGUF experts "
                f"[{le.num_experts},{le.inter},{le.hidden}] do not match the model "
                f"[{num_experts},{intermediate_size_per_partition},{hidden_size}]"
            )
        _check_activation(self.layer_idx, self.moe, getattr(le, "act", SWIGLU))
        self.cfg.runtime().layers_used.add(self.layer_idx)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def get_fused_moe_quant_config(
        self, layer: "RoutedExperts"
    ) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make()

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # The executor (cached per device) decides full/static residency once, at construction: full residency is
        # automatic when every expert has a slot. A device-mode executor never reaches an eager break, so the
        # segmented capture side (F5, re-read at call time) only matters for the host-dispatched path below.
        ex_full = self.cfg.runtime().executor(x.device)
        if ex_full.full_resident or ex_full.static_resident:
            # D3-5 / D3-9: device-only MoE (no host reads): no eager break, recorded inside the decode graph segment
            return ex_full.run_device(self.layer_idx, x, topk_ids, topk_weights)
        if segmented_graph_opt_in():
            out = torch.empty_like(x)
            _moe_into(out, x, topk_ids, topk_weights, self.cfg, self.layer_idx)
            return out
        ex = self.cfg.runtime().executor(x.device)
        return ex.run(self.layer_idx, x, topk_ids, topk_weights)


class PascalGgufPLEEmbeddingMethod(QuantizeMethodBase):
    """Host-resident PLE embedding: gathers 16 rows per token from the mmap."""

    # The table stays in the GGUF mmap: no device or pinned-host copy is allocated.
    owns_ple_table = True

    def __init__(self, cfg: PascalGgufConfig):
        self.cfg = cfg

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if getattr(layer, "tp_size", 1) != 1:
            raise NotImplementedError("pascal_gguf PLE supports tp=1 only")
        # Registered before the layer is used so compilation/trace cannot meet
        # an unregistered op (finding F6: lazy custom-op registration).
        _register_ple_lookup_op()
        ple = self.cfg.runtime().ple
        if ple is None or ple.dim != input_size_per_partition:
            raise ValueError("GGUF PLE table missing or row dim mismatch")
        if ple.rows < output_partition_sizes[0]:
            raise ValueError(
                f"GGUF PLE table has {ple.rows} rows, model needs "
                f"{output_partition_sizes[0]}"
            )
        self.key = self.cfg.gguf_path
        _PLE_TABLES[self.key] = ple
        layer.register_parameter(
            "weight",
            torch.nn.Parameter(
                torch.empty(0, input_size_per_partition, dtype=params_dtype),
                requires_grad=False,
            ),
        )

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("PLE host embedding only supports lookup")

    def dequantize(
        self,
        layer: torch.nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The host gather already returns rows in the activation dtype."""
        return embeddings

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        _register_ple_lookup_op()
        out = torch.empty(
            *input_.shape,
            _PLE_TABLES[self.key].dim,
            dtype=layer.params_dtype,
            device=input_.device,
        )
        torch.ops.vllm.pascal_gguf_ple_lookup(input_, out, self.key)
        return out
