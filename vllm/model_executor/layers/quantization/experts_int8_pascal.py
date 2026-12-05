# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capability-scoped int8 quantization for MoE experts (sm_61/Pascal).

Additive sibling of :class:`~vllm.model_executor.layers.quantization.experts_int8.
ExpertsInt8Config`: same online per-channel int8 contract and the same
``Int8OnlineMoEMethod`` wiring (post-I1.5, genuine W8A8), but with
``get_min_capability() == 61`` so the startup gate
(``vllm/config/vllm.py``: capability < quant_config.get_min_capability())
admits sm_61 **only for this Pascal path**.  The existing 80 gate on
``experts_int8`` is deliberately untouched.

I4.5 adds the serialized-checkpoint contract: a converted checkpoint ships
pre-quantized int8 expert weights plus fp32 per-output-channel scales and the
sidecar JSON (written by the port's W8A8 checkpoint converter)
embedded in ``config.json`` under ``quantization_config``.  When that sidecar
is present, :class:`PascalExpertsInt8OfflineMethod` binds the checkpoint
tensors directly -- no online quantization runs -- producing exactly the
tensor contract the PASCAL_DP4A kernel consumes (int8 ``[E, 2I, K]`` /
``[E, K, I]`` K-contiguous, fp32 ``[E, N, 1]`` scales).  Unconverted FP16
checkpoints keep the online path unchanged; the sidecar selects.
"""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (
    FusedMoeWeightScaleSupported,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.online.int8 import (
    Int8OnlineMoEMethod,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

# Serialized W8A8 contract (I4.5).  The sidecar file is authored next to the
# converted weights; vLLM itself selects the offline branch through the same
# JSON embedded in config.json's quantization_config (the fp8 pattern of this
# fork: fp8.get_config_filenames() == [] with hf-embedded detection).
# get_config_filenames() deliberately stays []: model_loader/weight_utils.py
# raises when a declared config filename is missing -- which would break the
# proven online FP16 path -- and its endswith matching cannot distinguish
# "config.json" from "generation_config.json" in the reference directory.
SIDECAR_FILENAME = "experts_int8_pascal_quant.json"
W8A8_FORMAT_VERSION = "1.0.0"
W8A8_ALGORITHM = "symmetric per-output-channel RTN, clamp +-127, reciprocal form"
MODE_ONLINE = "online"
MODE_OFFLINE = "offline_w8a8_serialized"

_REQUIRED_MANIFEST_KEYS = ("tensor", "kind", "shape", "scale_shape")
_REQUIRED_GEOMETRY_KEYS = ("num_experts", "hidden_size", "intermediate_size")


def validate_w8a8_sidecar(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed serialized-W8A8 quantization config.

    Args:
        config: Parsed sidecar (or embedded ``quantization_config``) dict.

    Returns:
        The validated dict, unchanged.

    Raises:
        ValueError: On any malformed entry: wrong quant_method, mode, format
            version or algorithm string, wrong dtypes, missing geometry, or
            missing/incomplete per-tensor manifest rows.

    """
    if config.get("quant_method") != "experts_int8_pascal":
        raise ValueError(
            "quant_method must be 'experts_int8_pascal', got "
            f"{config.get('quant_method')!r}"
        )
    if config.get("mode") != MODE_OFFLINE:
        raise ValueError(f"mode must be {MODE_OFFLINE!r}, got {config.get('mode')!r}")
    if config.get("format_version") != W8A8_FORMAT_VERSION:
        raise ValueError(
            f"format_version must be {W8A8_FORMAT_VERSION!r}, got "
            f"{config.get('format_version')!r}"
        )
    if config.get("algorithm") != W8A8_ALGORITHM:
        raise ValueError(
            f"algorithm mismatch: expected {W8A8_ALGORITHM!r}, got "
            f"{config.get('algorithm')!r}"
        )
    if config.get("weight_dtype") != "int8" or config.get("scale_dtype") != "float32":
        raise ValueError(
            "serialized W8A8 requires weight_dtype=int8 and "
            f"scale_dtype=float32, got {config.get('weight_dtype')!r} / "
            f"{config.get('scale_dtype')!r}"
        )
    geometry = config.get("geometry")
    if not isinstance(geometry, dict) or any(
        geometry.get(k) is None for k in _REQUIRED_GEOMETRY_KEYS
    ):
        raise ValueError(f"missing or incomplete geometry block: {geometry!r}")
    manifest = config.get("manifest")
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("missing or empty per-tensor manifest")
    for row in manifest:
        if not isinstance(row, dict) or any(
            k not in row for k in _REQUIRED_MANIFEST_KEYS
        ):
            raise ValueError(f"incomplete manifest row: {row!r}")
        if not isinstance(row["shape"], list) or not isinstance(
            row["scale_shape"], list
        ):
            raise ValueError(f"manifest row shapes must be lists: {row!r}")
    return config


class PascalExpertsInt8Config(QuantizationConfig):
    """Per-channel int8 for MoE experts, scoped to sm_61 (Pascal).

    Linear layers are left unquantized; only the routed experts quantize.
    Selects the experimental PASCAL_DP4A backend (M18-C dp4a family) through
    the shared ``Int8OnlineMoEMethod`` for FP16 checkpoints, or
    :class:`PascalExpertsInt8OfflineMethod` when the checkpoint ships the
    serialized W8A8 contract (sidecar).
    """

    def __init__(
        self,
        mode: str = MODE_ONLINE,
        manifest: list[dict[str, Any]] | None = None,
        source_checkpoint_sha256: str | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.manifest = manifest
        self.source_checkpoint_sha256 = source_checkpoint_sha256

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "experts_int8_pascal"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        # The whole point of this class: admit sm_61 for the Pascal dp4a path
        # and nothing else.  This gate is only a lower bound (61 admits cc
        # 70..74 numerically); the Pascal kernels' own device gates
        # (pascal_dp4a.is_supported / pascal_dp4a_moe._device_reason) reject
        # everything outside EXACTLY cc (6, 1) explicitly, and
        # `_require_pascal_device` refuses the config itself there.
        return 61

    @classmethod
    def _require_pascal_device(cls) -> None:
        """Refuses selection on a CUDA device that is not exactly sm_61.

        ``get_min_capability() == 61`` is only a lower bound: on cc 6.2+ it
        would let a checkpoint select this path and then silently serve it
        with the generic int8 kernels. A platform that is not CUDA-alike (CPU
        tests, XPU) cannot report a device and is not refused here.
        """
        from vllm.platforms import current_platform
        from vllm.utils.pascal_capability import is_pascal_sm61

        if current_platform.is_cuda_alike() and not is_pascal_sm61():
            raise ValueError(
                f"{cls.get_name()} selects the Pascal dp4a path, which "
                "requires a device of compute capability exactly (6, 1); this "
                "device is not one. Use `experts_int8` instead."
            )

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        # No file-based sidecar search: see the comment on SIDECAR_FILENAME.
        # The serialized contract rides config.json's quantization_config.
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PascalExpertsInt8Config":
        if not isinstance(config, dict) or (
            config.get("quant_method") != "experts_int8_pascal"
        ):
            # Unconverted FP16 checkpoint (or a full config.json reached
            # without the embedded entry): keep the online default that
            # get_quant_config's no-file fallback would have produced.
            return cls()
        validate_w8a8_sidecar(config)
        return cls(
            mode=MODE_OFFLINE,
            manifest=config["manifest"],
            source_checkpoint_sha256=config.get("source_checkpoint_sha256"),
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        self._require_pascal_device()
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        elif isinstance(layer, RoutedExperts):
            if self.mode == MODE_OFFLINE:
                return PascalExpertsInt8OfflineMethod(moe=layer.moe_config)
            return Int8OnlineMoEMethod(moe=layer.moe_config)
        return None


class PascalExpertsInt8OfflineMethod(Int8OnlineMoEMethod):
    """Serialized W8A8 experts: int8 weights + fp32 scales ship in the file.

    The checkpoint carries the exact kernel contract (int8 ``[E, 2I, K]`` /
    ``[E, K, I]`` K-contiguous weights, fp32 ``[E, N, 1]`` per-output-channel
    scales), so ``create_weights`` allocates int8/scale parameters that the
    ``RoutedExperts`` loader binds directly and
    ``process_weights_after_loading`` skips the online quantization entirely.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                self.moe.w13_num_shards * intermediate_size_per_partition,
                hidden_size,
                device="meta",
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                device="meta",
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Scales bind by checkpoint name through the loader's per-expert
        # mapping ("experts.<i>.<gate|up|down>scale" -> "w13|w2_scale") with
        # the CHANNEL scale dispatch; [E, N, 1] stays until the kernel-facing
        # reshape in process_weights_after_loading.
        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value

        w13_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                self.moe.w13_num_shards * intermediate_size_per_partition,
                1,
                device="meta",
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_scale", w13_scale)
        set_weight_attrs(w13_scale, scale_attrs)

        w2_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                1,
                device="meta",
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_scale", w2_scale)
        set_weight_attrs(w2_scale, scale_attrs)

        if self.moe.has_bias:
            w13_bias = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    self.moe.w13_num_shards * intermediate_size_per_partition,
                    device="meta",
                    dtype=layer.orig_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, extra_weight_attrs)

            w2_bias = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    device="meta",
                    dtype=layer.orig_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, extra_weight_attrs)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

        from vllm.model_executor.model_loader.reload.layerwise import (
            initialize_online_processing,
        )

        initialize_online_processing(layer)

    def _assert_serialized_tensors(self, layer: torch.nn.Module) -> None:
        """Fail loudly if the tensors on the layer are not the contract's.

        An FP16 checkpoint that somehow reached the offline branch would
        otherwise cast through ``copy_`` silently -- the classic silent
        wrongness this contract exists to prevent.
        """
        for name, dtype in (
            ("w13_weight", torch.int8),
            ("w2_weight", torch.int8),
            ("w13_scale", torch.float32),
            ("w2_scale", torch.float32),
        ):
            tensor = getattr(layer, name, None)
            if (
                tensor is None
                or tensor.dtype != dtype
                or tensor.device.type
                in (
                    "meta",
                    "fake",
                )
            ):
                raise ValueError(
                    f"serialized W8A8 checkpoint did not deliver {name} as "
                    f"{dtype} on a real device (got {tensor!r}); the sidecar "
                    "selected the offline branch but the tensors do not "
                    "carry the contract"
                )
        if layer.w13_scale.shape[1] != layer.w13_weight.shape[1]:
            raise ValueError(
                "w13 scale channels do not match the int8 weight: "
                f"{tuple(layer.w13_scale.shape)} vs "
                f"{tuple(layer.w13_weight.shape)}"
            )
        if layer.w2_scale.shape[1] != layer.w2_weight.shape[1]:
            raise ValueError(
                "w2 scale channels do not match the int8 weight: "
                f"{tuple(layer.w2_scale.shape)} vs "
                f"{tuple(layer.w2_weight.shape)}"
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        self._assert_serialized_tensors(layer)

        # Kernel-facing shapes: exactly the online path's post-quantization
        # params (fp32 [E, N]).
        w13_scale = layer.w13_scale.data.reshape(layer.w13_weight.shape[0], -1)
        w2_scale = layer.w2_scale.data.reshape(layer.w2_weight.shape[0], -1)
        replace_parameter(layer, "w13_scale", w13_scale)
        replace_parameter(layer, "w2_scale", w2_scale)

        self._setup_kernel(layer)

        layer._already_called_process_weights_after_loading = True
