# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group-quantized affine 4-bit weights, K-packed ("affine W4").

One storage format, many checkpoints.  For an output row ``n``, input column
``k`` and group ``g = k // group_size``::

    w[n, k] = (q[n, k] + offset[n, g]) * scale[n, g]        q in [0, 15]

* ``weight_packed``: ``uint8 [N, K // 2]``, two codes per byte, the even
  column in the low nibble (the layout of GGUF ``Q4_0``/``Q4_1`` blocks and of
  most 4-bit safetensors checkpoints that pack along the input dimension).
* ``weight_scale`` / ``weight_offset``: ``float16 [N, K // group_size]``.  The
  offset is *fractional* and *additive* before the scale; an integer zero point
  ``z`` is ``offset = -z`` and a GGUF ``Q4_1`` minimum ``m`` is
  ``offset = m / scale``.

The kernels in this package consume the checkpoint layout as is (no repack of
the codes) and differ in how they treat activations:

* W4A16 (:mod:`.triton_w4a16`): dequantize in the GEMM, fp16/bf16 activations.
* W4A8 (:mod:`.pascal_dp4a`): dynamic per-token int8 activations and DP4A int8
  dot products, accumulated exactly per group (sm_61 and newer).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch

SUPPORTED_GROUP_SIZES = (32, 64, 128, 256)


@dataclass(frozen=True)
class AffineW4LayerConfig:
    """Description of one affine W4 linear layer partition.

    Attributes:
        in_features: Input size ``K`` of this partition.
        out_features: Output size ``N`` of this partition.
        group_size: Columns per scale/offset group.
        act_dtype: Dtype of the activations that reach the layer.
        int8_activations: Quantize activations to dynamic per-token int8 (W4A8)
            instead of keeping them in ``act_dtype`` (W4A16).

    """

    in_features: int
    out_features: int
    group_size: int
    act_dtype: torch.dtype
    int8_activations: bool


class AffineW4LinearKernel(ABC):
    """A GEMM backend for the affine W4 format.

    The layer owns ``weight_packed``, ``weight_scale`` and ``weight_offset``
    (checkpoint layout).  A kernel may rearrange them in
    :meth:`process_weights_after_loading` but must keep ``weight_packed`` usable
    as-is when it does not need to change it.

    Attributes:
        quantizes_activations: True for W4A8 kernels, which quantize the
            activations to int8 themselves; False when they stay fp16/bf16.

    """

    quantizes_activations: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        """Minimum compute capability as ``major * 10 + minor``."""

    @classmethod
    @abstractmethod
    def can_implement(cls, c: AffineW4LayerConfig) -> tuple[bool, str | None]:
        """Whether this kernel handles ``c``; the string explains a refusal."""

    def __init__(self, c: AffineW4LayerConfig) -> None:
        ok, reason = self.can_implement(c)
        if not ok:
            raise ValueError(f"{type(self).__name__} cannot implement {c}: {reason}")
        self.config = c

    @abstractmethod
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Rearranges the loaded parameters into the kernel's working layout."""

    @abstractmethod
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes ``x @ W.T (+ bias)`` for ``x`` of shape ``[..., K]``."""


def unpack_codes(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpacks ``uint8 [N, K / 2]`` into the codes ``uint8 [N, K]``."""
    low = weight_packed & 0x0F
    high = weight_packed >> 4
    return torch.stack([low, high], dim=-1).reshape(weight_packed.shape[0], -1)


def dequantize_affine_w4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference dequantization ``(q + offset) * scale`` computed in fp32.

    Args:
        weight_packed: ``uint8 [N, K / 2]``.
        weight_scale: ``float16 [N, K / group_size]``.
        weight_offset: ``float16 [N, K / group_size]``.
        dtype: Result dtype (the fp32 value is rounded once).

    Returns:
        The dequantized weight ``[N, K]``.

    """
    n, k = weight_packed.shape[0], weight_packed.shape[1] * 2
    ngroups = weight_scale.shape[1]
    q = unpack_codes(weight_packed).to(torch.float32).view(n, ngroups, k // ngroups)
    w = (q + weight_offset.float()[..., None]) * weight_scale.float()[..., None]
    return w.view(n, k).to(dtype)
