# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``fractional_q4``: QAT 4-bit weights with fractional zero points.

The checkpoint stores, per linear layer (and for the embedding table and the
output head), three tensors::

    <name>.weight_packed   uint8   [N, K / 2]        two 4-bit codes per byte
    <name>.weight_scale    float16 [N, K / G]
    <name>.weight_offset   float16 [N, K / G]        fractional zero point

with ``w = (q + offset) * scale`` (see
:mod:`vllm.model_executor.kernels.linear.affine_w4`).
Models trained for this scheme may also quantize the inputs of every quantized
linear layer to dynamic per-token symmetric int8 ("W4A8"); their
``qat_quantization_spec.json`` declares it.  ``activation_scheme`` selects between
that recipe (``"int8_dynamic"``) and plain weight-only quantization (``"none"``).
Left unset it follows the checkpoint's own spec file and is weight-only when the
checkpoint ships none (the draft models, for instance, are trained W4A16).  When
no W4A8 kernel exists for the device, layers fall back to weight-only with a
warning.

A layer is quantized exactly when the checkpoint holds ``<layer>.weight_packed``
for it (the draft models, for example, keep some projections in bf16).
Embeddings are dequantized per looked-up row; the output head runs as an ordinary
quantized linear layer.
"""

import re
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.affine_w4 import (
    SUPPORTED_GROUP_SIZES,
    AffineW4LayerConfig,
    AffineW4LinearKernel,
    choose_affine_w4_kernel,
    unpack_codes,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.transformers_utils.config import get_safetensors_params_metadata
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_ACTIVATION_SCHEMES = ("int8_dynamic", "none")
_RECIPE_FILE = "qat_quantization_spec.json"
_LAYER_INDEX = re.compile(r"layers\.(\d+)")
# vLLM's standard fused projections, for models that do not declare their own.
_DEFAULT_FUSIONS = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


class _NameIndex:
    """Matches vLLM module names against checkpoint module names.

    Checkpoint names go through the model's rename mapper first.  Two names match
    when one is a dotted suffix of the other (a model may add or drop a leading
    ``model.`` relative to the checkpoint).
    """

    def __init__(
        self,
        names: set[str],
        mapper: WeightsMapper | None,
        layer_offset: tuple[int, int] | None,
    ) -> None:
        self.names = {(mapper.map_name(n) if mapper else n) or n for n in names}
        # Draft models number their layers after the target's.
        if layer_offset is not None:
            start, count = layer_offset
            self.names |= {
                _LAYER_INDEX.sub(
                    lambda m: f"layers.{int(m.group(1)) + start}"
                    if int(m.group(1)) < count
                    else m.group(0),
                    n,
                )
                for n in self.names
            }
        self.suffixes = {
            ".".join(parts[i:])
            for parts in (n.split(".") for n in self.names)
            for i in range(len(parts))
        }

    def has(self, module: str) -> bool:
        parts = module.split(".")
        return module in self.suffixes or any(
            ".".join(parts[i:]) in self.names for i in range(len(parts))
        )

    def has_module(self, prefix: str, fused: dict[str, list[str]]) -> bool:
        """Whether ``prefix`` (or, for a fused module, every part) is present."""
        last = prefix.rsplit(".", 1)[-1]
        shards = fused.get(last) or _DEFAULT_FUSIONS.get(last)
        if shards:
            head = prefix[: len(prefix) - len(last)]
            return all(self.has(head + shard) for shard in shards)
        return self.has(prefix)


class FractionalQ4Config(QuantizationConfig):
    """Configuration of a ``fractional_q4`` checkpoint."""

    def __init__(
        self,
        group_size: int = 256,
        activation_scheme: str | None = None,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        super().__init__()
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"fractional_q4 group_size must be one of {SUPPORTED_GROUP_SIZES}, "
                f"got {group_size}"
            )
        if (
            activation_scheme is not None
            and activation_scheme not in _ACTIVATION_SCHEMES
        ):
            raise ValueError(
                f"fractional_q4 activation_scheme must be one of "
                f"{_ACTIVATION_SCHEMES}, got {activation_scheme!r}"
            )
        self.group_size = group_size
        self.activation_scheme = activation_scheme
        self.modules_to_not_convert = modules_to_not_convert or []
        # Names of the checkpoint's quantized modules (see maybe_update_config),
        # the model's checkpoint-to-vLLM renames, and the lookup derived from both.
        self._checkpoint_quantized: set[str] | None = None
        self._checkpoint_modules: set[str] | None = None
        self._rename_mapper: WeightsMapper | None = None
        self._layer_offset: tuple[int, int] | None = None
        self._quantized_index: _NameIndex | None = None
        self._present_index: _NameIndex | None = None

    def __repr__(self) -> str:
        return (
            f"FractionalQ4Config(group_size={self.group_size}, "
            f"activation_scheme={self.activation_scheme!r})"
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        bits = cls.get_from_keys_or(config, ["bits"], 4)
        if bits != 4:
            raise ValueError(f"fractional_q4 supports 4-bit weights only, got {bits}")
        fmt = cls.get_from_keys_or(config, ["format"], "packed")
        if fmt != "packed":
            raise ValueError(f"fractional_q4 supports the 'packed' format, got {fmt!r}")
        return cls(
            group_size=cls.get_from_keys_or(config, ["group_size"], 256),
            activation_scheme=cls.get_from_keys_or(config, ["activation_scheme"], None),
            modules_to_not_convert=cls.get_from_keys_or(
                config, ["modules_to_not_convert"], None
            ),
        )

    def add_global_layer_offset(self, start_layer_id: int, num_layers: int) -> None:
        """Declares that this (draft) model numbers its layers from ``start_layer_id``
        while its checkpoint numbers them from 0."""
        self._layer_offset = (start_layer_id, num_layers)
        self._quantized_index = self._present_index = None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        self._rename_mapper = hf_to_vllm_mapper
        self._quantized_index = self._present_index = None

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: PretrainedConfig | None = None,
        revision: str | None = None,
    ) -> None:
        """Reads the checkpoint: which modules are quantized, and the recipe."""
        suffix = ".weight_packed"
        metadata = get_safetensors_params_metadata(model_name, revision=revision)
        self._checkpoint_quantized = {
            name.removesuffix(suffix) for name in metadata if name.endswith(suffix)
        }
        self._checkpoint_modules = {name.rsplit(".", 1)[0] for name in metadata}
        self._quantized_index = self._present_index = None
        if self.activation_scheme is not None:
            return
        spec = get_hf_file_to_dict(_RECIPE_FILE, model_name, revision)
        acts = (spec or {}).get("activations") or {}
        is_int8 = (
            acts.get("format") == "int8"
            and acts.get("granularity") == "dynamic_per_token"
            and acts.get("symmetry") == "symmetric"
        )
        self.activation_scheme = "int8_dynamic" if is_int8 else "none"
        logger.info(
            "fractional_q4 activation scheme %r (%s).",
            self.activation_scheme,
            f"from {_RECIPE_FILE}" if spec else f"no {_RECIPE_FILE} in the checkpoint",
        )

    def _index(self, names: set[str]) -> _NameIndex:
        return _NameIndex(names, self._rename_mapper, self._layer_offset)

    def _is_quantized(self, prefix: str) -> bool:
        """Whether the checkpoint stores packed weights for module ``prefix``."""
        if self._checkpoint_quantized is None:
            return True  # no checkpoint information: assume everything is
        if self._quantized_index is None:
            self._quantized_index = self._index(self._checkpoint_quantized)
        return self._quantized_index.has_module(prefix, self.packed_modules_mapping)

    def _is_in_checkpoint(self, prefix: str) -> bool:
        """Whether the checkpoint holds any tensor of module ``prefix``."""
        if self._checkpoint_modules is None:
            return True
        if self._present_index is None:
            self._present_index = self._index(self._checkpoint_modules)
        return self._present_index.has_module(prefix, self.packed_modules_mapping)

    def _is_placeholder(self, layer: torch.nn.Module, prefix: str) -> bool:
        """An embedding or head the checkpoint lacks: a draft model borrowing the
        target's.  It is replaced after loading, so it stays in the small packed
        form instead of becoming a vocab x hidden fp16 matrix."""
        return isinstance(layer, VocabParallelEmbedding) and not (
            self._is_in_checkpoint(prefix)
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase | VocabParallelEmbedding):
            return None
        if any(m in prefix for m in self.modules_to_not_convert):
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if not self._is_quantized(prefix) and not self._is_placeholder(layer, prefix):
            # Linear layers must be given a method; embeddings default to one.
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        # The output head is an ordinary quantized linear layer; only the input
        # embedding table is gathered row by row.
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        ):
            return FractionalQ4EmbeddingMethod(self)
        return FractionalQ4LinearMethod(self)


@triton.jit
def _dequant_gather_kernel(
    ids_ptr,
    packed_ptr,
    scale_ptr,
    offset_ptr,
    out_ptr,
    hidden,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < hidden
    token = tl.load(ids_ptr + row).to(tl.int64)
    byte = tl.load(packed_ptr + token * (hidden // 2) + col // 2, mask=mask, other=0)
    code = ((byte >> ((col % 2) * 4)) & 0x0F).to(tl.float32)
    group = token * num_groups + col // GROUP_SIZE
    scale = tl.load(scale_ptr + group, mask=mask, other=0.0).to(tl.float32)
    offset = tl.load(offset_ptr + group, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row * hidden + col,
        ((code + offset) * scale).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _create_packed_weights(
    layer: torch.nn.Module,
    quant_config: FractionalQ4Config,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    params_dtype: torch.dtype,
    weight_loader,
) -> None:
    """Registers ``weight_packed``, ``weight_scale`` and ``weight_offset``."""
    group = quant_config.group_size
    if input_size_per_partition % group != 0:
        raise ValueError(
            f"fractional_q4: the input size of each partition "
            f"({input_size_per_partition}) must be a multiple of the group "
            f"size {group}; lower the tensor-parallel degree."
        )
    n = sum(output_partition_sizes)
    k = input_size_per_partition
    layer.weight_packed = PackedvLLMParameter(
        data=torch.empty(n, k // 2, dtype=torch.uint8),
        input_dim=1,
        output_dim=0,
        packed_dim=1,
        packed_factor=2,
        weight_loader=weight_loader,
    )
    for name in ("weight_scale", "weight_offset"):
        setattr(
            layer,
            name,
            GroupQuantScaleParameter(
                data=torch.empty(n, k // group, dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
    layer.fractional_q4_hidden = k
    layer.fractional_q4_dtype = params_dtype


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Input embedding table: dequantizes only the rows that are looked up."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config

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
        _create_packed_weights(
            layer,
            self.quant_config,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            extra_weight_attrs["weight_loader"],
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("FractionalQ4EmbeddingMethod only looks up rows")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1).contiguous()
        hidden = layer.fractional_q4_hidden
        out = torch.empty(
            ids.numel(), hidden, dtype=layer.fractional_q4_dtype, device=ids.device
        )
        if ids.numel() > 0:
            block = min(triton.next_power_of_2(hidden), 1024)
            _dequant_gather_kernel[(ids.numel(), triton.cdiv(hidden, block))](
                ids,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                out,
                hidden,
                layer.weight_scale.shape[1],
                GROUP_SIZE=self.quant_config.group_size,
                BLOCK=block,
            )
        return out.reshape(*input_.shape, hidden)


class FractionalQ4LinearMethod(LinearMethodBase):
    """Linear layers (and the output head) over the affine W4 kernels."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.kernel: AffineW4LinearKernel | None = None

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
        _create_packed_weights(
            layer,
            self.quant_config,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            extra_weight_attrs["weight_loader"],
        )
        group = self.quant_config.group_size
        k = input_size_per_partition
        n = sum(output_partition_sizes)
        wants_int8 = self.quant_config.activation_scheme == "int8_dynamic"  # unset: off
        config = AffineW4LayerConfig(k, n, group, params_dtype, wants_int8)
        kernel_cls = choose_affine_w4_kernel(config)
        if wants_int8 and not kernel_cls.quantizes_activations:
            logger.warning_once(
                "No W4A8 kernel is available for this device (or it is "
                "disabled); fractional_q4 layers run with %s activations "
                "instead of dynamic int8.",
                params_dtype,
            )
        self.kernel = kernel_cls(config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert self.kernel is not None
        self.kernel.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.kernel is not None
        return self.kernel.apply_weights(layer, x, bias)


def dequantize_packed_weights(
    weights: Iterable[tuple[str, torch.Tensor]], prefixes: tuple[str, ...]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Expands packed checkpoint tensors of selected modules into dense weights.

    Models keep some modules dense (a vision tower, say) even when the checkpoint
    stores them in a compact form.  For every module whose name starts with one of
    ``prefixes`` this turns

    * ``<m>.weight_packed`` + ``<m>.weight_scale`` + ``<m>.weight_min``
      (4-bit codes, ``w = q * scale + min`` per group, GGUF ``Q4_1``) or
      ``<m>.weight_offset`` (``w = (q + offset) * scale``, this module's format),
    * ``<m>.weight`` (int8) + ``<m>.weight_scale`` (``w = q * scale`` per group,
      GGUF ``Q8_0``)

    into one ``<m>.weight`` in float32; all other tensors pass through.  The
    group size is read off the shapes.
    """
    pending: dict[str, dict[str, torch.Tensor]] = {}

    def complete(parts: dict[str, torch.Tensor]) -> bool:
        if "scale" not in parts:
            return False
        if "packed" in parts:
            return "min" in parts or "offset" in parts
        return "int8" in parts

    for name, tensor in weights:
        if not name.startswith(prefixes):
            yield name, tensor
            continue
        module, _, leaf = name.rpartition(".")
        if leaf == "weight" and tensor.dtype == torch.int8:
            key = "int8"
        elif leaf in ("weight_packed", "weight_scale", "weight_min", "weight_offset"):
            key = {"weight_packed": "packed", "weight_scale": "scale"}.get(
                leaf, leaf.removeprefix("weight_")
            )
        else:
            yield name, tensor
            continue
        parts = pending.setdefault(module, {})
        parts[key] = tensor
        if not complete(parts):
            continue
        del pending[module]
        scale = parts["scale"].float()
        if "int8" in parts:
            n, k = parts["int8"].shape
            q = parts["int8"].float().view(n, scale.shape[1], -1)
            yield f"{module}.weight", (q * scale[..., None]).view(n, k)
            continue
        packed = parts["packed"]
        n, k = packed.shape[0], packed.shape[1] * 2
        q = unpack_codes(packed).float().view(n, scale.shape[1], -1)
        if "min" in parts:
            w = q * scale[..., None] + parts["min"].float()[..., None]
        else:
            w = (q + parts["offset"].float()[..., None]) * scale[..., None]
        yield f"{module}.weight", w.view(n, k)
    if pending:
        raise ValueError(
            f"incomplete packed tensors for modules: {sorted(pending)[:5]}..."
        )
