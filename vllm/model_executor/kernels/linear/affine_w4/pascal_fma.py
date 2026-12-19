# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 linear kernel for affine 4-bit weights on GPUs with slow fp16 (Pascal).

Weight-only quantization keeps the activations in fp16 / bf16, which rules out
DP4A.  Pascal parts (GP102 / GP104) run fp16 arithmetic at a fraction of the fp32
rate and have no tensor cores, so this kernel multiplies in fp32 FMA: the codes
are expanded to floats in registers, the activations sit in shared memory as
floats, and per group ``y += scale * (sum(a * q) + offset * sum(a))``.  It uses
the same 32-row interleaved tiles as :mod:`.pascal_dp4a` and is meant for the
small batches of decoding (up to 32 tokens); larger batches dequantize one slab of
rows at a time and use a regular fp32 matrix product.
"""

import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import (
    SUPPORTED_GROUP_SIZES,
    AffineW4LayerConfig,
    AffineW4LinearKernel,
    dequantize_affine_w4,
)
from .pascal_dp4a import _load_ext, pack_weights

_MIN_CC = 61
_MAX_CC_EXCLUSIVE = 70
_GEMV_MAX_TOKENS = 32
_ROWS_PER_SLAB = 4096


def dequantize_tiled(
    weight_tiled: torch.Tensor,
    scale_offset_tiled: torch.Tensor,
    out_features: int,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Dequantizes rows ``[row_start, row_end)`` of interleaved weights to fp32.

    ``row_start`` and ``row_end`` must be multiples of 32 (or ``row_end`` the
    last row).
    """
    t0, t1 = row_start // 32, (row_end + 31) // 32
    tiles = weight_tiled[t0:t1]  # [r, K / 32, 32, 16]
    r, kc = tiles.shape[0], tiles.shape[1]
    packed = tiles.permute(0, 2, 1, 3).reshape(r * 32, kc * 16)
    pairs = scale_offset_tiled[t0:t1].contiguous().view(torch.float16)
    pairs = pairs.view(r, -1, 32, 2)  # [r, groups, 32 rows, (scale, offset)]
    scale = pairs[..., 0].permute(0, 2, 1).reshape(r * 32, -1)
    offset = pairs[..., 1].permute(0, 2, 1).reshape(r * 32, -1)
    weight = dequantize_affine_w4(packed, scale, offset, torch.float32)
    return weight[: min(row_end, out_features) - row_start]


def _w4a16_fma_linear(
    x: torch.Tensor,
    weight_tiled: torch.Tensor,
    scale_offset_tiled: torch.Tensor,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    k = x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    if x2.shape[0] <= _GEMV_MAX_TOKENS:
        out = _load_ext().w4a16_gemv(
            x2, weight_tiled, scale_offset_tiled, out_features, group_size
        )
    else:
        xf = x2.float()
        out = torch.empty((x2.shape[0], out_features), dtype=x.dtype, device=x.device)
        for start in range(0, out_features, _ROWS_PER_SLAB):
            end = min(start + _ROWS_PER_SLAB, out_features)
            w = dequantize_tiled(
                weight_tiled, scale_offset_tiled, out_features, start, end
            )
            out[:, start:end] = (xf @ w.T).to(x.dtype)
    return out.reshape(*x.shape[:-1], out_features)


def _w4a16_fma_linear_fake(
    x: torch.Tensor,
    weight_tiled: torch.Tensor,
    scale_offset_tiled: torch.Tensor,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features))


direct_register_custom_op(
    op_name="affine_w4a16_fma_linear",
    op_func=_w4a16_fma_linear,
    fake_impl=_w4a16_fma_linear_fake,
)


class PascalFmaW4A16LinearKernel(AffineW4LinearKernel):
    """fp32-FMA weight-only GEMV over interleaved 4-bit tiles (Pascal)."""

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
                    "fp32 FMA W4A16 targets compute capability "
                    f"{_MIN_CC / 10:.1f} up to {_MAX_CC_EXCLUSIVE / 10:.1f}; "
                    f"device has {cc / 10:.1f}"
                )
        if c.group_size not in SUPPORTED_GROUP_SIZES:
            return False, f"group size {c.group_size} not in {SUPPORTED_GROUP_SIZES}"
        if c.in_features % c.group_size != 0:
            return False, f"in_features {c.in_features} not a multiple of group size"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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
        out = torch.ops.vllm.affine_w4a16_fma_linear(
            x,
            layer.weight_tiled,
            layer.scale_offset_tiled,
            self.config.out_features,
            self.config.group_size,
        )
        if bias is not None:
            out = out + bias
        return out
