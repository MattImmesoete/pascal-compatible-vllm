# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton W4A16 GEMM for affine 4-bit weights: the portable kernel of the family.

``C[M, N] = A[M, K] @ dequant(W)[N, K].T`` with the dequantization
``(q + offset) * scale`` fused into the K loop (fp32 arithmetic, one rounding to
the activation dtype).  The packed codes are used as stored, so the kernel needs
no repack and works on every architecture Triton supports.  Devices below
compute capability 7.0 multiply in fp32, because their fp16 rate is a fraction
of it.
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .base import SUPPORTED_GROUP_SIZES, AffineW4LayerConfig, AffineW4LinearKernel


@triton.jit
def _affine_w4a16_kernel(
    a_ptr,
    w_ptr,
    scale_ptr,
    offset_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_cm,
    GROUP_SIZE: tl.constexpr,
    COMPUTE_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kh = tl.arange(0, BLOCK_K // 2)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    ngroups = K // GROUP_SIZE

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        packed = tl.load(
            w_ptr + offs_n[:, None] * (K // 2) + (k0 // 2 + offs_kh)[None, :],
            mask=mask_n[:, None],
            other=0,
        )
        # Even columns sit in the low nibble: join(lo, hi) restores K order.
        codes = tl.reshape(
            tl.join((packed & 0x0F).to(tl.float32), (packed >> 4).to(tl.float32)),
            (BLOCK_N, BLOCK_K),
        )
        grp = k0 // GROUP_SIZE
        scale = tl.load(scale_ptr + offs_n * ngroups + grp, mask=mask_n, other=0.0)
        offset = tl.load(offset_ptr + offs_n * ngroups + grp, mask=mask_n, other=0.0)
        w = (codes + offset.to(tl.float32)[:, None]) * scale.to(tl.float32)[:, None]
        if COMPUTE_FP32:
            acc += tl.dot(
                a.to(tl.float32),
                tl.trans(w),
                input_precision="ieee",
                out_dtype=tl.float32,
            )
        else:
            acc += tl.dot(a, tl.trans(w.to(a.dtype)), out_dtype=tl.float32)

    c = acc.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        c,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _fp16_math_is_slow() -> bool:
    """True on GPUs without full-rate fp16 (Pascal GP102/GP104: 1/64 of fp32)."""
    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() < 70


def _affine_w4a16_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    k = x.shape[-1]
    n = weight_packed.shape[0]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m > 0:
        block_m = 16 if m <= 16 else 32 if m <= 32 else 64
        block_k = min(group_size, 64)
        grid = (triton.cdiv(n, 64), triton.cdiv(m, block_m))
        _affine_w4a16_kernel[grid](
            x2,
            weight_packed,
            weight_scale,
            weight_offset,
            out,
            m,
            n,
            k,
            x2.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
            COMPUTE_FP32=_fp16_math_is_slow(),
            BLOCK_M=block_m,
            BLOCK_N=64,
            BLOCK_K=block_k,
        )
    return out.reshape(*x.shape[:-1], n)


def _affine_w4a16_linear_fake(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_packed.shape[0]))


direct_register_custom_op(
    op_name="affine_w4a16_linear",
    op_func=_affine_w4a16_linear,
    fake_impl=_affine_w4a16_linear_fake,
)


class TritonW4A16AffineLinearKernel(AffineW4LinearKernel):
    """Fused dequantize-and-multiply with fp16/bf16 activations."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def can_implement(cls, c: AffineW4LayerConfig) -> tuple[bool, str | None]:
        if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
            return False, "requires a Triton-capable GPU"
        if c.group_size not in SUPPORTED_GROUP_SIZES:
            return False, f"group size {c.group_size} not in {SUPPORTED_GROUP_SIZES}"
        if c.in_features % max(32, c.group_size) != 0:
            return False, f"in_features {c.in_features} not a multiple of group size"
        if c.act_dtype not in (torch.float16, torch.bfloat16):
            return False, f"activation dtype {c.act_dtype} not fp16/bf16"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("weight_packed", "weight_scale", "weight_offset"):
            setattr(
                layer,
                name,
                torch.nn.Parameter(getattr(layer, name).data.contiguous(), False),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.ops.vllm.affine_w4a16_linear(
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            self.config.group_size,
        )
        if bias is not None:
            out = out + bias
        return out
