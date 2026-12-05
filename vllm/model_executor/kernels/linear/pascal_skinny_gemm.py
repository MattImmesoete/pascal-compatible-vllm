# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pascal (sm_61) skinny fp16 GEMM for unquantized linear layers at small M.

On sm_61, cuBLAS serves ``F.linear`` with a GEMV only at M == 1; for every M in 2..32
it picks a 64x64-tile fp32-compute kernel that pads the rows and is compute bound
(dense Qwen3.8-27B LM-head shard [M, 5120] x [5120, 124160]: 4.4 ms at M = 1, 17.6 ms
for any M >= 2). Batched decode (M = concurrent requests) and speculative verify /
draft batches (M = requests x (1 + k)) hit that cliff on the LM head and on every
unquantized linear. This kernel reads the weights once with fp32 accumulation and a
single fp16 rounding: 0.23x cuBLAS time at M = 2..8 and 0.29x at M = 9..16 on a P40,
with the same max error vs an fp64 reference as cuBLAS (D4-3 L2; gate K2 in
the port's lever study). It is the sm_61 counterpart of ROCm's ``wvSplitK``
skinny path in ``dispatch_unquantized_gemm``.

On by default on a device with compute capability exactly 6.1 (2026-12-04);
``PASCAL_SKINNY_GEMM=0`` restores ``F.linear``. Other GPUs never use it.
M == 1 and every shape the kernel does not cover go to ``F.linear`` unchanged.
Results are not bit-identical to cuBLAS (different fp32 summation order).
"""

import os

import torch

SKINNY_GEMM_ENV = "PASCAL_SKINNY_GEMM"
MIN_M, MAX_M = 2, 16
_CUDA_SRC = os.path.join(os.path.dirname(__file__), "pascal_skinny_gemm.cu")
_ext = None


def _load_ext():
    global _ext
    if _ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _ext = load_pascal_cuda_extension("pascal_skinny_gemm", [_CUDA_SRC])
    return _ext


def skinny_applicable(
    x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Whether the kernel covers this call (x2 is the 2-D [M, K] view of the input)."""
    m, k = x2.shape
    return (
        MIN_M <= m <= MAX_M
        and x2.is_cuda
        and x2.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.shape[1] == k
        and k % 8 == 0
        and weight.data_ptr() % 16 == 0
        and (bias is None or (bias.dtype == torch.float16 and bias.is_contiguous()))
    )


def pascal_unquantized_gemm(
    layer: torch.nn.Module | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``F.linear(x, weight, bias)`` with the skinny kernel where it applies."""
    x2 = x.reshape(-1, x.shape[-1])
    if skinny_applicable(x2, weight, bias):
        x2 = x2.contiguous()
        if x2.data_ptr() % 16 == 0:
            y = _load_ext().skinny_gemm(x2, weight, bias)
            return y.reshape(*x.shape[:-1], weight.shape[0])
    return torch.nn.functional.linear(x, weight, bias)
