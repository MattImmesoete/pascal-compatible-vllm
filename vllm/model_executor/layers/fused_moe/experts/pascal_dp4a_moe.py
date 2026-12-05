# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental sm_61 (Pascal) dp4a int8-W8A8 MoE experts (M19/I2).

Ports the M18-C corrected kernel family (the port's M18-B window study,
"v4-amortised" iteration 2/3) into the vLLM expert-kernel interface:

  * one k-loop stepped by VW words, no row loop, a 2D [BLOCK_M, BLOCK_N]
    accumulator (vLLM's fused_moe.py:219/519 pattern with the tl.dot replaced
    by the like-for-like MAC);
  * per step the B tile is loaded once as a wide block and the A tile as
    per-row contiguous VW-word runs -- both lower to ld.global.v4 (the
    2026-10-25 scalar-load ~10x pathology is the thing this structure fixes);
  * the wide words are extracted by binary ``tl.split`` (``_unfan_rows`` /
    ``_unfan_cols`` -- register permutes, no memory traffic) and the MAC is a
    chain of ``_dp4a`` word-ops (int8) or ``_acc_pair_fma`` fp32 FMAs (fp16
    pair-words);
  * masked stores, element strides, per-channel weight scales, and the naive
    AND aligned block-assignment paths. Decode stays naive per E21.

Honest limits (M19 roadmap I2): the device path is re-earned at I4.  This
module proves compile-correctness offline (ASTSource + GPUTarget("cuda", 61,
32), the t41 pattern) and fp16 equivalence under TRITON_INTERPRET=1; int8
exactness is backed by the integer-associativity argument (the dp4a word set
is unchanged, so the f32 dequant rounding is bit-identical) plus the on-device
battery in the M18 window harness.  Nothing here launches a kernel at import
or selection time.

The fp16 pair-word kernels are the M18 interpreter-equivalence instruments;
``apply`` runs the int8 family only (the backend is int8-W8A8 by contract,
C2/C3).
"""

import torch

# Raw triton import, NOT vllm.triton_utils: the offline sm_61 compile gate
# (the port's PTX verifier) needs the real @triton.jit objects,
# and vllm's shim disables Triton on driver-less hosts (0 active drivers),
# which would leave plain functions that cannot be compiled offline.
try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton installed (e.g. CPU wheels): keep the module importable
    from vllm.triton_utils import tl, triton

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops

# Lazily resolved so the capability gate (C1) is patchable from CPU-only tests.
from vllm import platforms as _platforms
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    moe_kernel_quantize_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.utils.pascal_capability import is_pascal_sm61


def _current_platform():
    return _platforms.current_platform


# The one dp4a primitive in this fork: the M6 Route-A inline-asm word op whose
# int32 exactness was measured against an int64 reference on this part
# (the original W8A8 DP4A study kernel).  One copy, defined once, imported nowhere
# else -- M17's hand-typed copy got the operand order wrong and voided windows.
@triton.jit
def _dp4a_word(acc, a, b):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a, b, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _unpack_rows(w):
    """A [M, 1] int32 PAIR-WORD (2 fp16 lanes, little-endian) -> (lo, hi), both
    [M, 1] fp16.  Single shape, single helper: one helper whose return shape
    varies by call site fails make_ir's return-type unification."""
    u = w.to(tl.uint32, bitcast=True)
    lo = (u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (u >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo, hi


@triton.jit
def _unpack_cols(w):
    """A [1, M] int32 pair-word -> (lo, hi), both [1, M] fp16: the B-side twin.
    Same body, different shape -- which is exactly why there are two."""
    u = w.to(tl.uint32, bitcast=True)
    lo = (u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (u >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo, hi


@triton.jit
def _acc_pair_fma(acc, apw, bpw):
    """Acc += lo(apw)*lo(bpw) + hi(apw)*hi(bpw): one pair-word MAC on the
    [BM, BN] fp32 accumulator.  apw is [BM, 1] and bpw is [1, BN] at every call
    site -- one helper, one return shape."""
    a_lo, a_hi = _unpack_rows(apw)
    b_lo, b_hi = _unpack_cols(bpw)
    acc += a_lo.to(tl.float32) * b_lo.to(tl.float32)
    return acc + a_hi.to(tl.float32) * b_hi.to(tl.float32)


@triton.jit
def _unfan_rows(t, m: tl.constexpr):
    """A [M, 16] tile -> sixteen [M, 1] slices, by binary tl.split: the A-side
    helper.  ONE SHAPE, ONE HELPER and NO shared core (the iteration-2 lesson:
    a helper whose return shape depends on a flag or call site fails make_ir's
    return-type unification).  Every split halves the TRAILING dimension, so
    both load tiles keep the k words on axis 1.  Splits are register permutes,
    not memory traffic.  M is passed explicitly: the interpreter cannot take a
    shape element from t.shape."""
    e, o = tl.split(tl.reshape(t, (m, 8, 2)))  # words 0,2,..,14 | 1,3,..,15
    e0, e1 = tl.split(tl.reshape(e, (m, 4, 2)))  # 0,4,8,12 | 2,6,10,14
    o0, o1 = tl.split(tl.reshape(o, (m, 4, 2)))  # 1,5,9,13 | 3,7,11,15
    e00, e01 = tl.split(tl.reshape(e0, (m, 2, 2)))  # 0,8 | 4,12
    e10, e11 = tl.split(tl.reshape(e1, (m, 2, 2)))  # 2,10 | 6,14
    o00, o01 = tl.split(tl.reshape(o0, (m, 2, 2)))  # 1,9 | 5,13
    o10, o11 = tl.split(tl.reshape(o1, (m, 2, 2)))  # 3,11 | 7,15
    w0, w8 = tl.split(tl.reshape(e00, (m, 1, 2)))
    w4, w12 = tl.split(tl.reshape(e01, (m, 1, 2)))
    w2, w10 = tl.split(tl.reshape(e10, (m, 1, 2)))
    w6, w14 = tl.split(tl.reshape(e11, (m, 1, 2)))
    w1, w9 = tl.split(tl.reshape(o00, (m, 1, 2)))
    w5, w13 = tl.split(tl.reshape(o01, (m, 1, 2)))
    w3, w11 = tl.split(tl.reshape(o10, (m, 1, 2)))
    w7, w15 = tl.split(tl.reshape(o11, (m, 1, 2)))
    return (w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15)


@triton.jit
def _unfan_cols(t, m: tl.constexpr):
    """A [M, 16] tile -> sixteen [1, M] slices: the B-side single-shape helper
    (see _unfan_rows for the one-shape-per-helper rule)."""
    e, o = tl.split(tl.reshape(t, (m, 8, 2)))
    e0, e1 = tl.split(tl.reshape(e, (m, 4, 2)))
    o0, o1 = tl.split(tl.reshape(o, (m, 4, 2)))
    e00, e01 = tl.split(tl.reshape(e0, (m, 2, 2)))
    e10, e11 = tl.split(tl.reshape(e1, (m, 2, 2)))
    o00, o01 = tl.split(tl.reshape(o0, (m, 2, 2)))
    o10, o11 = tl.split(tl.reshape(o1, (m, 2, 2)))
    w0, w8 = tl.split(tl.reshape(e00, (m, 1, 2)))
    w4, w12 = tl.split(tl.reshape(e01, (m, 1, 2)))
    w2, w10 = tl.split(tl.reshape(e10, (m, 1, 2)))
    w6, w14 = tl.split(tl.reshape(e11, (m, 1, 2)))
    w1, w9 = tl.split(tl.reshape(o00, (m, 1, 2)))
    w5, w13 = tl.split(tl.reshape(o01, (m, 1, 2)))
    w3, w11 = tl.split(tl.reshape(o10, (m, 1, 2)))
    w7, w15 = tl.split(tl.reshape(o11, (m, 1, 2)))
    # B-side slices must broadcast against [BM, 1]: [BN, 1] -> [1, BN]
    return (
        tl.reshape(w0, (1, m)),
        tl.reshape(w1, (1, m)),
        tl.reshape(w2, (1, m)),
        tl.reshape(w3, (1, m)),
        tl.reshape(w4, (1, m)),
        tl.reshape(w5, (1, m)),
        tl.reshape(w6, (1, m)),
        tl.reshape(w7, (1, m)),
        tl.reshape(w8, (1, m)),
        tl.reshape(w9, (1, m)),
        tl.reshape(w10, (1, m)),
        tl.reshape(w11, (1, m)),
        tl.reshape(w12, (1, m)),
        tl.reshape(w13, (1, m)),
        tl.reshape(w14, (1, m)),
        tl.reshape(w15, (1, m)),
    )


# ---------------------------------------------------------------------------
# The int8 W8A8 family -- what apply() runs.
# ---------------------------------------------------------------------------


@triton.jit
def pascal_g1_int8(
    a_ptr,
    b_ptr,
    c_ptr,
    a_s_ptr,
    b_s_ptr,
    expert_ids_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    N1: tl.constexpr,
    TOP_K: tl.constexpr,
    ROW: tl.constexpr,
    STRIDE_E: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    VW: tl.constexpr,
    NSTEPS: tl.constexpr,
    naive_block_assignment: tl.constexpr,
):
    """w13 GEMM over int32 words (M18-C corrected family, verbatim port):
    2D [BM, BN] int32 accumulator, no row loop, VW-stepped v4 loads via
    _unfan_rows/_unfan_cols, masked store, per-channel weight scales and
    per-token activation scales, dequantised to fp32 in the epilogue."""
    pid = tl.program_id(0)
    nb_total = tl.cdiv(N1, BLOCK_SIZE_N)
    pid_m = pid // nb_total
    pid_n = pid % nb_total
    ntp = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= ntp:
        return
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    if naive_block_assignment:
        toks = tl.where(offs_m == 0, pid_m, num_valid_tokens)
    else:
        toks = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m)
    toks = toks.to(tl.int64)
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    valid = toks < num_valid_tokens  # [BM]
    rows_a = tl.where(valid, toks // TOP_K, 0)  # A row = token//k, clamped
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_v = tl.arange(0, VW)  # W contiguous words per row
    offs_v = tl.max_contiguous(tl.multiple_of(offs_v, VW), VW)
    a_base = a_ptr + rows_a * KW  # [BM] gathered A-row bases
    b_base = b_ptr + eid * STRIDE_E + offs_n * ROW  # [BN] row-invariant
    s_w = tl.load(b_s_ptr + eid * N1 + offs_n)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
    for it in range(NSTEPS):  # ONE wide B load per step
        k0 = it * VW
        av = tl.load(a_base[:, None] + (k0 + offs_v)[None, :])  # [BM, VW] v4/row
        bv = tl.load(b_base[:, None] + (k0 + offs_v)[None, :])  # [BN, VW] once
        aw = _unfan_rows(av, BLOCK_SIZE_M)  # 16 x [BM, 1] word-vectors
        bw = _unfan_cols(bv, BLOCK_SIZE_N)  # 16 x [1, BN] word-vectors
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[0], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[0], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[1], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[1], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[2], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[2], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[3], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[3], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[4], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[4], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[5], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[5], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[6], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[6], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[7], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[7], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[8], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[8], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[9], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[9], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[10], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[10], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[11], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[11], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[12], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[12], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[13], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[13], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[14], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[14], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[15], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[15], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )

    s_a = tl.load(a_s_ptr + rows_a)  # [BM]
    val = (acc.to(tl.float32) * s_a[:, None]) * s_w[None, :]
    safe_toks = tl.where(valid, toks, 0)
    tl.store(
        c_ptr + safe_toks[:, None] * N1 + offs_n[None, :], val, mask=valid[:, None]
    )


@triton.jit
def pascal_g2_int8(
    a_ptr,
    b_ptr,
    c_ptr,
    a_s_ptr,
    b_s_ptr,
    w_ptr,
    expert_ids_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    H_: tl.constexpr,
    ROW: tl.constexpr,
    STRIDE_E: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    VW: tl.constexpr,
    NSTEPS: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    naive_block_assignment: tl.constexpr,
):
    """w2 GEMM over int32 words (M18-C corrected family): A is per SLOT; the
    router weight is applied to the fp32 accumulator in the epilogue (M17's
    verified semantics -- TopKWeightAndReduceNoOP).  MUL_ROUTED_WEIGHT is the
    one addition over the M18 window kernel: vLLM's
    apply_router_weight_on_input must skip it."""
    pid = tl.program_id(0)
    nb_total = tl.cdiv(H_, BLOCK_SIZE_N)
    pid_m = pid // nb_total
    pid_n = pid % nb_total
    ntp = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= ntp:
        return
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    if naive_block_assignment:
        toks = tl.where(offs_m == 0, pid_m, num_valid_tokens)
    else:
        toks = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m)
    toks = toks.to(tl.int64)
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    valid = toks < num_valid_tokens
    rows_a = tl.where(valid, toks, 0)  # g2 A is per SLOT
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_v = tl.arange(0, VW)
    offs_v = tl.max_contiguous(tl.multiple_of(offs_v, VW), VW)
    a_base = a_ptr + rows_a * KW
    b_base = b_ptr + eid * STRIDE_E + offs_n * ROW
    s_w = tl.load(b_s_ptr + eid * H_ + offs_n)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
    for it in range(NSTEPS):
        k0 = it * VW
        av = tl.load(a_base[:, None] + (k0 + offs_v)[None, :])
        bv = tl.load(b_base[:, None] + (k0 + offs_v)[None, :])
        aw = _unfan_rows(av, BLOCK_SIZE_M)
        bw = _unfan_cols(bv, BLOCK_SIZE_N)
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[0], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[0], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[1], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[1], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[2], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[2], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[3], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[3], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[4], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[4], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[5], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[5], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[6], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[6], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[7], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[7], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[8], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[8], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[9], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[9], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[10], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[10], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[11], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[11], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[12], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[12], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[13], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[13], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[14], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[14], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )
        acc = _dp4a_word(
            acc,
            tl.broadcast_to(aw[15], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
            tl.broadcast_to(bw[15], (BLOCK_SIZE_M, BLOCK_SIZE_N)),
        )

    s_a = tl.load(a_s_ptr + rows_a)  # [BM]
    val = (acc.to(tl.float32) * s_a[:, None]) * s_w[None, :]
    if MUL_ROUTED_WEIGHT:
        rw = tl.load(w_ptr + rows_a)  # [BM] router weight
        val = val * rw[:, None]
    safe_toks = tl.where(valid, toks, 0)
    tl.store(
        c_ptr + safe_toks[:, None] * H_ + offs_n[None, :], val, mask=valid[:, None]
    )


# ---------------------------------------------------------------------------
# The fp16 pair-word family -- the M18 interpreter-equivalence instruments.
# apply() never launches these; the backend is int8-W8A8 by contract.
# ---------------------------------------------------------------------------


@triton.jit
def pascal_g1_fp16(
    a_ptr,
    b_ptr,
    c_ptr,
    expert_ids_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    N1: tl.constexpr,
    TOP_K: tl.constexpr,
    ROW: tl.constexpr,
    STRIDE_E: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    VW: tl.constexpr,
    NSTEPS: tl.constexpr,
    naive_block_assignment: tl.constexpr,
):
    """FP16 g1 over int32 PAIR-WORDS (M18-C iteration 3 port): a_ptr/b_ptr are
    the int32 views of the fp16 activations/weights, 2 lanes per word
    little-endian; same products, fp32 accumulation, unpack in-kernel bit ops
    (_acc_pair_fma)."""
    pid = tl.program_id(0)
    nb_total = tl.cdiv(N1, BLOCK_SIZE_N)
    pid_m = pid // nb_total
    pid_n = pid % nb_total
    ntp = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= ntp:
        return
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    if naive_block_assignment:
        toks = tl.where(offs_m == 0, pid_m, num_valid_tokens)
    else:
        toks = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m)
    toks = toks.to(tl.int64)
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    valid = toks < num_valid_tokens
    rows_a = tl.where(valid, toks // TOP_K, 0)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_v = tl.arange(0, VW)  # W contiguous PAIR-WORDS
    offs_v = tl.max_contiguous(tl.multiple_of(offs_v, VW), VW)
    a_base = a_ptr + rows_a * KW
    b_base = b_ptr + eid * STRIDE_E + offs_n * ROW

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for it in range(NSTEPS):
        k0 = it * VW
        av = tl.load(a_base[:, None] + (k0 + offs_v)[None, :])
        bv = tl.load(b_base[:, None] + (k0 + offs_v)[None, :])
        aw = _unfan_rows(av, BLOCK_SIZE_M)
        bw = _unfan_cols(bv, BLOCK_SIZE_N)
        acc = _acc_pair_fma(acc, aw[0], bw[0])
        acc = _acc_pair_fma(acc, aw[1], bw[1])
        acc = _acc_pair_fma(acc, aw[2], bw[2])
        acc = _acc_pair_fma(acc, aw[3], bw[3])
        acc = _acc_pair_fma(acc, aw[4], bw[4])
        acc = _acc_pair_fma(acc, aw[5], bw[5])
        acc = _acc_pair_fma(acc, aw[6], bw[6])
        acc = _acc_pair_fma(acc, aw[7], bw[7])
        acc = _acc_pair_fma(acc, aw[8], bw[8])
        acc = _acc_pair_fma(acc, aw[9], bw[9])
        acc = _acc_pair_fma(acc, aw[10], bw[10])
        acc = _acc_pair_fma(acc, aw[11], bw[11])
        acc = _acc_pair_fma(acc, aw[12], bw[12])
        acc = _acc_pair_fma(acc, aw[13], bw[13])
        acc = _acc_pair_fma(acc, aw[14], bw[14])
        acc = _acc_pair_fma(acc, aw[15], bw[15])

    safe_toks = tl.where(valid, toks, 0)
    tl.store(
        c_ptr + safe_toks[:, None] * N1 + offs_n[None, :], acc, mask=valid[:, None]
    )


@triton.jit
def pascal_g2_fp16(
    a_ptr,
    b_ptr,
    c_ptr,
    w_ptr,
    expert_ids_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    H_: tl.constexpr,
    ROW: tl.constexpr,
    STRIDE_E: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    VW: tl.constexpr,
    NSTEPS: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    naive_block_assignment: tl.constexpr,
):
    """FP16 g2 over int32 PAIR-WORDS (see pascal_g1_fp16).  A is per SLOT; the
    router weight is applied to the fp32 accumulator in the epilogue."""
    pid = tl.program_id(0)
    nb_total = tl.cdiv(H_, BLOCK_SIZE_N)
    pid_m = pid // nb_total
    pid_n = pid % nb_total
    ntp = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= ntp:
        return
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    if naive_block_assignment:
        toks = tl.where(offs_m == 0, pid_m, num_valid_tokens)
    else:
        toks = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m)
    toks = toks.to(tl.int64)
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    valid = toks < num_valid_tokens
    rows_a = tl.where(valid, toks, 0)  # g2 A is per SLOT
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_v = tl.arange(0, VW)
    offs_v = tl.max_contiguous(tl.multiple_of(offs_v, VW), VW)
    a_base = a_ptr + rows_a * KW
    b_base = b_ptr + eid * STRIDE_E + offs_n * ROW

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for it in range(NSTEPS):
        k0 = it * VW
        av = tl.load(a_base[:, None] + (k0 + offs_v)[None, :])
        bv = tl.load(b_base[:, None] + (k0 + offs_v)[None, :])
        aw = _unfan_rows(av, BLOCK_SIZE_M)
        bw = _unfan_cols(bv, BLOCK_SIZE_N)
        acc = _acc_pair_fma(acc, aw[0], bw[0])
        acc = _acc_pair_fma(acc, aw[1], bw[1])
        acc = _acc_pair_fma(acc, aw[2], bw[2])
        acc = _acc_pair_fma(acc, aw[3], bw[3])
        acc = _acc_pair_fma(acc, aw[4], bw[4])
        acc = _acc_pair_fma(acc, aw[5], bw[5])
        acc = _acc_pair_fma(acc, aw[6], bw[6])
        acc = _acc_pair_fma(acc, aw[7], bw[7])
        acc = _acc_pair_fma(acc, aw[8], bw[8])
        acc = _acc_pair_fma(acc, aw[9], bw[9])
        acc = _acc_pair_fma(acc, aw[10], bw[10])
        acc = _acc_pair_fma(acc, aw[11], bw[11])
        acc = _acc_pair_fma(acc, aw[12], bw[12])
        acc = _acc_pair_fma(acc, aw[13], bw[13])
        acc = _acc_pair_fma(acc, aw[14], bw[14])
        acc = _acc_pair_fma(acc, aw[15], bw[15])

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(w_ptr + rows_a)  # [BM]
        acc = acc * rw[:, None]
    safe_toks = tl.where(valid, toks, 0)
    tl.store(
        c_ptr + safe_toks[:, None] * H_ + offs_n[None, :], acc, mask=valid[:, None]
    )


# ---------------------------------------------------------------------------
# Tile family + guards.  Only tiles the offline-compile gate has proven are
# accepted at launch; everything else fails closed with a named reason.
# ---------------------------------------------------------------------------

# sm_61 dp4a int8: the _unfan fan-out locks the k-step at VW=16 int32 words
# (the t41-proven configuration), so the launch-time requirement is
# row_words % 16 == 0, i.e. the row extent (int8 elements) is a multiple of
# 64.  Selection-time C7 keeps the M18B tileability contract's stricter
# modulus 128 (4*32 words, the TILE value the M18 window pinned) -- the
# deployed geometry (2560/640/1280) satisfies both, and the 2026-10-21 I=64
# field crash (16 int32 words) is rejected by either.
TILE_MODULUS = 128
MIN_INTERMEDIATE = 128
# Compile-proven tile family (offline, GPUTarget("cuda", 61, 32); see
# the port's PTX verifier, which compiles the full
# BM x BN x {naive, aligned} matrix and is the authority for these tuples).
# VW is fixed at 16 words by the _unfan fan-out.
PROVEN_BM = (16, 32, 64, 128)
PROVEN_BN = (32, 64, 128)
PROVEN_VW = (16,)
# BM=128 ALIGNED fails to lower for every BN (PassManager::run failed, 6 of
# 96 offline variants -- the register budget of the [128, BN] accumulator +
# the sorted-rows gather); the naive BM=128 kernels compile.  Aligned
# assignments are therefore proven only up to BM=64 and rejected by name
# beyond it (get_default_config emits BM=128 for M > 512, so prefill batches
# above 512 tokens are out of the proven envelope until re-earned).
PROVEN_ALIGNED_BM = (16, 32, 64)


def _clamp_config_to_proven_aligned(
    config: dict, num_tokens: int, top_k_num: int, global_num_experts: int
) -> dict:
    """C8 launcher half (R27, field 2026-10-26): keep aligned launches
    inside the offline-proven tile family.

    The comment above documents that prefill batches can be handed a
    BM=128 config, and BM=128 aligned failed to lower for every BN
    (M18-B; re-proving is not viable) -- documentation alone did not
    stop the launcher from selecting it on real hardware (the attempt-4
    e2e profile_run crash).  The naive/aligned predicate lives in
    _prepare_expert_assignment (naive iff expert_map is None and
    num_tokens*top_k*4 <= E and no block-quant clause); on this path
    expert_map is always None (C5) and block_shape is None, so an
    ALIGNED launch is exactly num_tokens*top_k*4 > E.  Clamp those to
    the largest proven aligned tile BEFORE the token layout is computed
    (the aligned layout depends on BLOCK_SIZE_M).  Naive launches are
    untouched (BM=128 naive is in PROVEN_BM).  Returns a shallow copy
    when clamping so a shared/cached config dict is never mutated.
    """
    if (
        config.get("BLOCK_SIZE_M") == 128
        and num_tokens * top_k_num * 4 > global_num_experts
    ):
        return {**config, "BLOCK_SIZE_M": 64}
    return config


def _assert_proven_tile(bm: int, bn: int, naive: bool) -> None:
    """C8 launch half: only offline-compile-proven (tile, assignment) pairs.

    Anything else fails closed by name -- never an unproven JIT launch.
    """
    if bm not in PROVEN_BM or bn not in PROVEN_BN:
        raise RuntimeError(
            f"PascalDP4A[C8]: tile (BM={bm}, BN={bn}) is outside the "
            f"offline-compile-proven family BM={PROVEN_BM}, BN={PROVEN_BN}; "
            "prove it first (ASTSource/GPUTarget cuda,61,32)"
        )
    if not naive and bm not in PROVEN_ALIGNED_BM:
        raise RuntimeError(
            f"PascalDP4A[C8]: aligned assignment at BM={bm} is outside the "
            f"offline-compile-proven family (aligned proven for "
            f"BM={PROVEN_ALIGNED_BM}; BM=128 aligned failed to lower for "
            "every BN)"
        )


def _tileability_reason(intermediate_size: int, hidden_dim: int) -> str | None:
    """C7: the geometry must tile at the production VW (modulus 128; the
    kernels' VW=16-word step needs row % 64, kept stricter at selection)."""
    for name, dim in (
        ("intermediate_size", intermediate_size),
        ("hidden_dim", hidden_dim),
    ):
        if dim % TILE_MODULUS != 0:
            return (
                f"geometry not tileable: {name}={dim} is not a multiple of "
                f"{TILE_MODULUS} (4*VW_int8=32 words; the kernels' VW=16-"
                "word step needs row % 64); int8 word-view loads would be "
                "out of bounds or scalar"
            )
    if intermediate_size < MIN_INTERMEDIATE:
        return (
            f"intermediate_size={intermediate_size} < {MIN_INTERMEDIATE}: "
            "fewer than 32 int32 words per w2 row (the 2026-10-21 "
            f"I=64 field crash)"
        )
    return None


def _device_reason() -> str | None:
    """C1: CUDA and EXACTLY cc (6, 1) -- and nothing else.

    The bound is explicit in BOTH directions: cc < 61 is below the part, cc
    6.2..6.9 is the rest of the family the kernels were never built or tuned
    for, and cc >= 70 is outside it, so Volta (cc 7.0) cannot fall through to
    this backend on the way to Turing (cc >= 7.5, where tensor-core int8 keeps
    TRITON selected)."""
    p = _current_platform()
    if not p.is_cuda():
        return f"current device {getattr(p, 'device_name', 'unknown')} is not CUDA"
    if not is_pascal_sm61():
        cap = p.get_device_capability()
        if cap is None:
            return "current device capability is unknown (no CUDA context)"
        cc = cap.to_int()
        if cc < 61:
            return f"compute capability {cc} < 61 (below the Pascal dp4a part)"
        if cc < 70:
            return (
                f"compute capability {cc} is cc 6.x but not exactly (6, 1); "
                "the Pascal dp4a kernels are built and tuned for the P40 "
                "class only"
            )
        if cc >= 75:
            return (
                f"compute capability {cc} >= 75: tensor-core int8 path "
                "available (TRITON); the Pascal dp4a path does not apply"
            )
        return (
            f"compute capability {cc} is cc 7.x (Volta/Turing < 7.5), "
            "outside the Pascal dp4a part; not a Pascal dp4a device"
        )
    return None


def _quant_scheme_reason(
    weight_key: QuantKey | None, activation_key: QuantKey | None
) -> str | None:
    """C2 + C3: exactly per-channel symmetric int8 weights x dynamic per-token
    int8 activations.  Anything else -- tensor/group/block-scaled int8,
    asymmetric (zero-point) int8, static activation scales, fp8/int4 keys --
    is rejected by name; a config that cannot reach this backend must never
    silently execute with wrong scales/layout/dtypes."""
    if weight_key != kInt8StaticChannelSym:
        return (
            f"weight scheme {weight_key} is not per-channel symmetric "
            "int8 (kInt8StaticChannelSym): block/group/tensor-scaled or "
            "asymmetric int8, and non-int8 weights, are unsupported"
        )
    if activation_key != kInt8DynamicTokenSym:
        return (
            f"activation scheme {activation_key} is not dynamic per-token "
            "int8 (kInt8DynamicTokenSym): per-tensor or static activation "
            "scales are unsupported"
        )
    return None


class PascalDP4AExperts(mk.FusedMoEExpertsModular):
    """sm_61 dp4a int8-W8A8 experts wrapping the M18-C corrected family.

    Selection contract (every rejection is a named (False, reason)):
      C1 CUDA, cc exactly (6, 1)        C5 no EP / expert_map
      C2 per-channel sym int8 weights   C6 Standard activation format
      C3 dynamic per-token int8 acts    C7 tileable geometry (modulus 128)
      C4 genuinely W8A8 (launch guard)  C8 dp4a + v4 lowering (offline gate)
    plus the shared rejections: VLLM_BATCH_INVARIANT, LoRA, padded experts
    >= 1024 (align unavailable), and BatchedExperts NYI for W8A8
    (fused_batched_moe.py's assert not use_int8_w8a8, "NYI").
    """

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # Named C-matrix reasons first; then the shared base gates (act_and_mul,
        # activation fn, routing, batch invariance, LoRA, Standard format).
        if (reason := _device_reason()) is not None:  # C1
            return False, f"PascalDP4A: {reason}"
        if (reason := _quant_scheme_reason(weight_key, activation_key)) is not None:
            return False, f"PascalDP4A: {reason}"  # C2/C3
        intermediate = getattr(moe_config, "intermediate_size_per_partition", -1)
        if not isinstance(intermediate, int) or intermediate <= 0:
            intermediate = moe_config.intermediate_size
        if (
            reason := _tileability_reason(intermediate, moe_config.hidden_dim)
        ) is not None:
            return False, f"PascalDP4A: {reason}"  # C7
        padded_num_experts = (moe_config.num_experts + 31) // 32 * 32
        if padded_num_experts >= 1024:
            return False, (
                "PascalDP4A: moe_align_block_size requires fewer than 1024 "
                f"padded experts (got {padded_num_experts})"
            )
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return _device_reason() is None

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return _quant_scheme_reason(weight_key, activation_key) is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # C5: no EP -- the supported contract is expert_map is None.  The
        # aligned path is implemented, but the M18 layout contract was verified
        # single-rank only; EP stays an explicit rejection until re-earned.
        return (
            not moe_parallel_config.use_ep
            and not moe_parallel_config.use_fi_nvl_two_sided_kernels
            and not moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # Router weight applied in the w2 epilogue in fp32 (M17/M18 semantics).
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M, topk, max(activation_out_dim, K))
        workspace2 = (M, topk, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Canonical (E, 2I, H) / (E, H, I) int8 + fp32 per-channel scales are
        # consumed directly; the int32 word views are zero-copy at launch.
        pass

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        ops.moe_sum(input, output)

    # -- launch-time contract (C4 + the launch half of C2/C3/C5/C7/C8) ------

    def _assert_launch_contract(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        a1q_scale: torch.Tensor | None,
    ) -> None:
        qc = self.quant_config
        if hidden_states.dtype != torch.int8:
            raise RuntimeError(
                f"PascalDP4A[C3]: activations must be int8, got {hidden_states.dtype}"
            )
        for name, w in (("w13", w1), ("w2", w2)):
            if w.dtype != torch.int8:
                raise RuntimeError(
                    f"PascalDP4A[C2]: {name} must be int8, got {w.dtype}"
                )
            if w.stride(-1) != 1 or not w.is_contiguous():
                raise RuntimeError(
                    f"PascalDP4A[C2]: {name} must be K-contiguous for the "
                    "int32 word view"
                )
            if w.shape[-1] % 4 != 0:
                raise RuntimeError(
                    f"PascalDP4A[C7]: {name} row extent {w.shape[-1]} is not "
                    "a multiple of 4 (int32 word view impossible)"
                )
        if not qc.use_int8_w8a8 or qc.use_int8_w8a16 or qc.use_int4_w4a16:
            raise RuntimeError(
                "PascalDP4A[C4]: quant config is not genuine per-channel W8A8 "
                f"(use_int8_w8a8={qc.use_int8_w8a8}, "
                f"use_int8_w8a16={qc.use_int8_w8a16})"
            )
        if qc.block_shape is not None:
            raise RuntimeError(
                "PascalDP4A[C2]: block-quantised scales are unsupported "
                f"(block_shape={qc.block_shape})"
            )
        if qc.w1_scale is None or qc.w2_scale is None:
            raise RuntimeError(
                "PascalDP4A[C2]: per-channel weight scales missing "
                f"(w1_scale={qc.w1_scale is not None}, "
                f"w2_scale={qc.w2_scale is not None})"
            )
        if a1q_scale is None:
            raise RuntimeError(
                "PascalDP4A[C3]: dynamic per-token activation scales missing "
                "(a1q_scale is None)"
            )
        if (reason := _device_reason()) is not None:
            raise RuntimeError(f"PascalDP4A[C1]: {reason}")
        if (reason := _tileability_reason(w2.shape[1], w1.shape[2])) is not None:
            raise RuntimeError(f"PascalDP4A[C7]: {reason}")

    def _launch_g1(
        self,
        hidden_states,
        w1,
        cache1,
        a1q_scale,
        config,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_valid_tokens,
        top_k_num,
    ):
        n1 = w1.shape[1]
        kw = w1.shape[2] // 4
        bm = config["BLOCK_SIZE_M"]
        bn = config["BLOCK_SIZE_N"]
        naive = sorted_token_ids is None
        _assert_proven_tile(bm, bn, naive)
        vw = 16  # fixed by the _unfan fan-out (the t41-proven configuration)
        if kw % vw != 0:
            raise RuntimeError(
                f"PascalDP4A[C7]: w13 row extent {kw} words is not a "
                f"multiple of the VW={vw}-word k-step"
            )
        grid_m = expert_ids.shape[0]  # numel (naive) | max_m_blocks (aligned)
        nb_total = triton.cdiv(n1, bn)
        pascal_g1_int8[(grid_m * nb_total,)](
            hidden_states.view(torch.int32),
            w1.view(torch.int32),
            cache1.reshape(-1, n1),
            a1q_scale.reshape(-1),
            self.w1_scale,
            expert_ids.to(torch.int32),
            sorted_token_ids,
            num_tokens_post_padded,
            num_valid_tokens,
            N1=n1,
            TOP_K=top_k_num,
            ROW=kw,
            STRIDE_E=n1 * kw,
            KW=kw,
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            VW=vw,
            NSTEPS=kw // vw,
            naive_block_assignment=naive,
            num_warps=4,
            num_stages=3,
        )

    def _launch_g2(
        self,
        qcache2,
        w2,
        cache3,
        a2q_scale,
        topk_weights_flat,
        config,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_valid_tokens,
        apply_router_weight_on_input,
    ):
        h = w2.shape[1]
        kw = w2.shape[2] // 4
        bm = config["BLOCK_SIZE_M"]
        bn = config["BLOCK_SIZE_N"]
        naive = sorted_token_ids is None
        _assert_proven_tile(bm, bn, naive)
        vw = 16  # fixed by the _unfan fan-out (the t41-proven configuration)
        if kw % vw != 0:
            raise RuntimeError(
                f"PascalDP4A[C7]: w2 row extent {kw} words is not a "
                f"multiple of the VW={vw}-word k-step"
            )
        grid_m = expert_ids.shape[0]
        nb_total = triton.cdiv(h, bn)
        pascal_g2_int8[(grid_m * nb_total,)](
            qcache2.view(torch.int32),
            w2.view(torch.int32),
            cache3.reshape(-1, h),
            a2q_scale.reshape(-1),
            self.w2_scale,
            topk_weights_flat,
            expert_ids.to(torch.int32),
            sorted_token_ids,
            num_tokens_post_padded,
            num_valid_tokens,
            H_=h,
            ROW=kw,
            STRIDE_E=h * kw,
            KW=kw,
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            VW=vw,
            NSTEPS=kw // vw,
            MUL_ROUTED_WEIGHT=not apply_router_weight_on_input,
            naive_block_assignment=naive,
            num_warps=4,
            num_stages=3,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        self._assert_launch_contract(hidden_states, w1, w2, a1q_scale)
        if hidden_states.dim() != 2 or not hidden_states.is_contiguous():
            raise RuntimeError(
                "PascalDP4A[C2]: hidden_states must be a contiguous 2D int8 "
                f"tensor, got {tuple(hidden_states.shape)}"
            )
        if expert_map is not None:  # C5, launch half
            raise RuntimeError(
                "PascalDP4A[C5]: expert_map present (EP) is unsupported; the "
                "M18 layout contract was verified single-rank only"
            )

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E

        config = _clamp_config_to_proven_aligned(
            try_get_optimal_moe_config(
                w1.size(),
                w2.size(),
                top_k_num,
                self.quant_config.config_name(hidden_states.dtype),
                num_tokens,
                block_shape=self.block_shape,
            ),
            num_tokens,
            top_k_num,
            global_num_experts,
        )

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        # The activated intermediate is the gated half only (N // 2); the gemm2
        # word views and the per-token requant both assume exactly that width.
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        # Per-channel W8A8 has block_shape None, so clause 3 never fires and
        # decode keeps the naive assignment below the M*topk*4 <= E threshold
        # (E21); the aligned path is the same kernel with
        # naive_block_assignment=False.
        sorted_token_ids, expert_ids, num_tokens_post_padded = (
            _prepare_expert_assignment(
                topk_ids,
                config,
                num_tokens,
                top_k_num,
                global_num_experts,
                expert_map,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                block_shape=None,
            )
        )
        num_valid_tokens = topk_ids.numel()

        self._launch_g1(
            hidden_states,
            w1,
            intermediate_cache1,
            a1q_scale,
            config,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            num_valid_tokens,
            top_k_num,
        )

        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )
        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            intermediate_cache2,
            a2_scale,
            self.quant_dtype,
            self.per_act_token_quant,
            self.block_shape,
        )

        self._launch_g2(
            qintermediate_cache2,
            w2,
            intermediate_cache3,
            a2q_scale,
            topk_weights.reshape(-1),
            config,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            num_valid_tokens,
            apply_router_weight_on_input,
        )

        self.moe_sum(intermediate_cache3, output)
