# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in fused CUDA expansion of compact GGUF experts into the executor workspace.

JIT-builds ``pascal_gguf_expand.cu`` for the current device's architecture (sm_61+; never falls back: a failed build raises).
Select with ``quantization_config.expand_backend = "cuda"`` or ``PASCAL_GGUF_EXPAND=cuda``.
The PyTorch decoder (:mod:`.quants`) stays the reference and default.
"""

import os

import numpy as np
import torch

from .quants import _IQ3S_GRID_NP

# kernel ids shared by the MMVQ kernels; the expansion kernel implements the subset EXPAND_QTYPES
QTYPE_IDS = {
    "Q8_0": 0, "IQ4_NL": 1, "IQ4_XS": 2, "IQ3_S": 3, "IQ3_XXS": 4,
    "Q4_0": 5, "Q5_0": 6, "Q4_1": 7, "Q5_1": 8, "Q4_K": 9, "Q5_K": 10, "Q6_K": 11,
}  # fmt: skip
# formats with an int8-activation (DP4A) MMVQ kernel (PASCAL_GGUF_A2_PREC=q8); the fp32 kernels take every QTYPE_IDS
INT8_ACT_QTYPES = frozenset({"Q8_0", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_XXS"})
EXPAND_QTYPES = frozenset({"Q8_0", "IQ4_NL", "IQ4_XS", "IQ3_S"})
_SRC = os.path.join(os.path.dirname(__file__), "pascal_gguf_expand.cu")
_ext = None
_GRID: dict[str, torch.Tensor] = {}


def _load():
    global _ext
    if _ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _ext = load_pascal_cuda_extension(
            "pascal_gguf_expand", [_SRC], for_device=True
        )  # arch-neutral kernel
    return _ext


def _grid(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _GRID:
        packed = _IQ3S_GRID_NP.astype(np.uint8).view(np.uint32).reshape(512)
        _GRID[key] = torch.from_numpy(packed.view(np.int32).copy()).to(device)
    return _GRID[key]


def supported(qtype: str) -> bool:
    return qtype in EXPAND_QTYPES


def expand(
    qtype: str,
    raw: torch.Tensor,
    expert_stride: int,
    mat_offset: int,
    out: torch.Tensor,
    out_off: int,
    out_expert_stride: int,
    n_experts: int,
    n: int,
    k: int,
    slots: torch.Tensor | None = None,
) -> None:
    """Expands one matrix of ``n_experts`` staged experts into ``out``.

    Args:
        qtype: One of Q8_0, IQ4_NL, IQ4_XS, IQ3_S.
        raw: Contiguous uint8 device buffer holding the staged experts.
        expert_stride: Bytes between consecutive experts in ``raw``.
        mat_offset: Byte offset of this matrix inside one expert.
        out: Contiguous fp32/fp16 destination tensor.
        out_off: Element offset of expert 0's matrix in ``out``.
        out_expert_stride: Elements between consecutive experts' matrices.
        n_experts: Number of staged experts.
        n: Rows of the matrix.
        k: Columns (reduction dim).
        slots: Optional int32 ``[n_experts]`` cache-slot index per expert (cache mode: expert e is
            read from ``raw`` at ``slots[e] * expert_stride``; caller guarantees it fits).

    Raises:
        NotImplementedError: For formats without a CUDA kernel (never substituted).

    """
    if qtype not in EXPAND_QTYPES:
        raise NotImplementedError(f"expand_backend=cuda does not support {qtype}")
    _load().expand(
        raw,
        QTYPE_IDS[qtype],
        expert_stride,
        mat_offset,
        out,
        out_off,
        out_expert_stride,
        n_experts,
        n,
        k,
        _grid(raw.device),
        slots,
    )
