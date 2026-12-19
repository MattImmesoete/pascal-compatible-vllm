# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A8 DP4A linear kernel for affine 4-bit weights (Pascal and Turing-era GPUs).

For ``w = (q + offset) * scale`` the int8-activation product splits into an exact
integer part and a per-group correction::

    y[m, n] = sa[m] * sum_g scale[n, g] * (
        dot(qa[m, g], q[n, g]) + offset[n, g] * sum(qa[m, g])
    )

``dot`` is a DP4A int32 dot product of the int8 activations with the 4-bit codes
(taken straight from the packed bytes, interleaved in tiles of 32 rows at load
time; the activation quantizer pre-permutes its columns so that even/odd nibbles
pair with whole 32-bit words), ``sum`` is the
group sum of the int8 activations that the quantizer emits next to them.  The
combine is fp32 and happens once per group; there is no intermediate rounding.

Selected only for ``AffineW4LayerConfig.int8_activations`` layers on devices with
DP4A and without a better int8 path (compute capability 6.1 up to, excluding,
8.0).  Kernels live in ``pascal_w4a8_gemm.cu`` and are built just in time.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import SUPPORTED_GROUP_SIZES, AffineW4LayerConfig, AffineW4LinearKernel

logger = init_logger(__name__)

_CUDA_SRC = os.path.join(os.path.dirname(__file__), "pascal_w4a8_gemm.cu")
_ext = None

_MIN_CC = 61
_MAX_CC_EXCLUSIVE = 80


def _load_ext():
    """Builds (or reuses) the extension for the current device's architecture."""
    global _ext
    if _ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _ext = load_pascal_cuda_extension(
            "affine_w4a8_dp4a", [_CUDA_SRC], for_device=True
        )
    return _ext


def pack_scale_offset(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Interleaves fp16 scale and offset into one ``int32 [N, G]`` word per group."""
    both = torch.stack([scale.to(torch.float16), offset.to(torch.float16)], dim=-1)
    return both.contiguous().view(torch.int32).reshape(scale.shape)


def pack_weights(
    weight_packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaves checkpoint-layout weights into the kernels' 32-row tiles.

    Args:
        weight_packed: ``uint8 [N, K / 2]`` codes, two per byte.
        scale: ``float16 [N, K / group_size]``.
        offset: ``float16 [N, K / group_size]``.

    Returns:
        The tiled codes ``uint8 [ceil(N / 32), K / 32, 32, 16]`` and the tiled
        (scale, offset) words ``int32 [ceil(N / 32), K / group_size, 32]``.

    """
    wt, sot = _load_ext().w4a8_pack(
        weight_packed.contiguous(), pack_scale_offset(scale, offset)
    )
    return wt, sot


def _w4a8_linear(
    x: torch.Tensor,
    weight_tiled: torch.Tensor,
    scale_offset_tiled: torch.Tensor,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    ext = _load_ext()
    k = x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    q, sa, sums = ext.quant_act(x2, group_size)
    out = ext.w4a8_gemm(
        q, sa, sums, weight_tiled, scale_offset_tiled, out_features, group_size
    )
    return out.to(x.dtype).reshape(*x.shape[:-1], out_features)


def _w4a8_linear_fake(
    x: torch.Tensor,
    weight_tiled: torch.Tensor,
    scale_offset_tiled: torch.Tensor,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features))


direct_register_custom_op(
    op_name="affine_w4a8_dp4a_linear",
    op_func=_w4a8_linear,
    fake_impl=_w4a8_linear_fake,
)


class PascalDP4AW4A8LinearKernel(AffineW4LinearKernel):
    """Dynamic per-token int8 activations times 4-bit affine weights over DP4A."""

    quantizes_activations = True

    @classmethod
    def get_min_capability(cls) -> int:
        return _MIN_CC

    @classmethod
    def can_implement(cls, c: AffineW4LayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA"
        capability = current_platform.get_device_capability()
        if capability is not None:
            cc = capability.to_int()
            if not _MIN_CC <= cc < _MAX_CC_EXCLUSIVE:
                return False, (
                    f"DP4A W4A8 targets compute capability {_MIN_CC / 10:.1f} up to "
                    f"{_MAX_CC_EXCLUSIVE / 10:.1f}; device has {cc / 10:.1f}"
                )
        if not c.int8_activations:
            return False, "needs int8 activations"
        if c.group_size not in SUPPORTED_GROUP_SIZES:
            return False, f"group size {c.group_size} not in {SUPPORTED_GROUP_SIZES}"
        if c.in_features % max(64, c.group_size) != 0:
            return False, (
                f"in_features {c.in_features} must be a multiple of "
                f"{max(64, c.group_size)}"
            )
        if c.act_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False, f"activation dtype {c.act_dtype} is not floating point"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Interleave the codes (and the fp16 scale/offset pair of each group)
        # into tiles of 32 rows; the checkpoint tensors are released.
        wt, sot = pack_weights(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
        )
        del layer.weight_packed, layer.weight_scale, layer.weight_offset
        layer.weight_tiled = torch.nn.Parameter(wt, requires_grad=False)
        layer.scale_offset_tiled = torch.nn.Parameter(sot, requires_grad=False)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.ops.vllm.affine_w4a8_dp4a_linear(
            x,
            layer.weight_tiled,
            layer.scale_offset_tiled,
            self.config.out_features,
            self.config.group_size,
        )
        if bias is not None:
            out = out + bias
        return out
