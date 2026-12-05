# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""sm_61 (Pascal) dense W8A8 GEMM over DP4A — R27-B.

The dense sibling of the routed-expert DP4A backend
(``vllm.model_executor.layers.fused_moe.experts.pascal_dp4a_moe``): a plain
``[M, K] x [N, K]^T`` scaled int8 GEMM following the M_W8A8 contract
(the port's W8A8 contract): signed int8 x signed int8, ONE int32
full-K accumulator, dequantized exactly once as ``(acc * s_a) * s_w`` with
fp32 per-token ``s_a`` ``[M, 1]`` and fp32 per-output-channel ``s_w``
``[N, 1]``, then cast to the fp16 output (bias added after the cast, like
``triton_scaled_mm``).

Structure (the M18-C corrected loop nest, re-derived for a dense GEMM):
one k-loop stepped by ``VW`` int32 words, no row loop, a 2D
``[BLOCK_M, BLOCK_N]`` int32 accumulator; per step the A tile is loaded as
per-row contiguous ``VW``-word runs and the W tile as one wide block -- both
lower to ``ld.global.v4`` -- and the MAC is a chain of ``dp4a.s32.s32``
word-ops.  Lanes pair by *position* along K, little-endian, identically for
A and W (contract §6): both operands are int32 views of K-contiguous int8
rows, so lane ``i`` is ``k0 + i`` on both sides.

Weight layout: the checkpoint's ``[N, K]`` orientation is consumed AS-IS
(K-contiguous rows are exactly what the word loads need) -- zero repack at
``process_weights_after_loading``, in contrast to the Cutlass/Triton
kernels which transpose.  The launcher requires ``K % 64 == 0`` (the
``VW=16`` word step; every 27B projection K satisfies this) and rejects
anything else by name.

Nothing here launches a kernel at import or selection time.  The offline
sm_61 compile gate (ASTSource + ``GPUTarget("cuda", 61, 32)``, the
m19/verify_i2 pattern) defines ``PROVEN_BM``/``PROVEN_BN``; tiles outside
the proven family fail closed at launch with a named reason.
"""

import os

try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton installed (e.g. CPU wheels): keep the module importable
    from vllm.triton_utils import tl, triton

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.pascal_capability import is_pascal_sm61

from .ScaledMMLinearKernel import (
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)

# Raw triton import above, NOT vllm.triton_utils: the offline sm_61 compile
# gate needs the real @triton.jit objects (the pascal_dp4a_moe.py lesson).

# The one dp4a primitive: the M6 Route-A inline-asm word op, operand order
# copied verbatim from pascal_dp4a_moe._dp4a_word (the M17 hand-typed copy
# got the operand order wrong and voided windows).  Duplicated -- not
# imported -- so this module stays off the fused-MoE import chain; the
# offline PTX census and the float64 CPU reference both pin the semantics.
#
#   dp4a.s32.s32 d, a, b, c:  d = c + sum_i a.byte_i * b.byte_i   (signed)
#
# $3 (``acc``) is the read-write accumulator operand; ``a``/``b`` are the
# packed int32 words (4 int8 lanes, little-endian).
# tl.constexpr is None in the no-Triton placeholder; a plain value then (never traced).
_VW_ASM = (tl.constexpr or (lambda v: v))("dp4a.s32.s32 $0, $1, $2, $3;")


@triton.jit
def _dp4a_word(acc, a, b):
    return tl.inline_asm_elementwise(
        _VW_ASM,
        "=r,r,r,r",
        [a, b, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _unfan_rows(t, m: tl.constexpr):
    """A [M, 16] int32 word tile -> sixteen [M, 1] word slices, by binary
    ``tl.split`` (register permutes, no memory traffic).  Verbatim port of
    ``pascal_dp4a_moe._unfan_rows``: ONE SHAPE, ONE HELPER -- a helper whose
    return shape varies by call site fails make_ir's return-type
    unification."""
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
    return (w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15)


@triton.jit
def _unfan_cols(t, m: tl.constexpr):
    """A [N, 16] int32 word tile -> sixteen [1, N] word slices: the B-side
    twin of ``_unfan_rows`` (same body, broadcast-ready shape)."""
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


# int32 words per k-step (the _unfan fan-out locks VW at 16; the t41-proven
# configuration).  BLOCK_SIZE_K = 4 * VW = 64 int8 lanes per step.
VW = 16

# Launch pins inherited from the M18-B/M19 window constants.  NUM_WARPS was
# A/B'd 4 vs 8 per run card L5a (offline re-proof out/r27d/l5a_scoping_nw4/_nw8:
# every picker-reachable tile spill-free-or-marginal at 8 warps) — but the GPU
# A/B (out/r27b/l5a_numwarps8_*, out/r27d/kernel_diag_l5a_nw8_*) measured
# prefill ~flat (-0.8%) and decode M=2-4 +4.0% aggregate, tripping the card's
# >3% decode guard: REVERTED to the proven 4-warp pin (round 28).
NUM_WARPS = 4
NUM_STAGES = 3

# The offline-compile-proven tile family (r27b_offline_ptx_census.py, sm_61
# target).  Anything else fails closed at launch -- never an unproven JIT.
PROVEN_BM = (16, 32, 64, 128)
PROVEN_BN = (32, 64, 128)


@triton.jit
def pascal_dp4a_dense_int8(
    a_ptr,  # int32 words, [M, KW] view of int8 [M, K], K contiguous
    b_ptr,  # int32 words, [N, KW] view of int8 [N, K], K contiguous
    c_ptr,  # out dtype [M, N]
    a_s_ptr,  # fp32 [M]   per-token activation scale
    b_s_ptr,  # fp32 [N]   per-output-channel weight scale
    bias_ptr,  # out dtype [N]; dummy when HAS_BIAS is False
    M,
    N,
    KW: tl.constexpr,  # K in int32 words (K-contiguous operands)
    stride_cm,
    stride_cn,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    VW: tl.constexpr,
):
    """One program computes a [BLOCK_M, BLOCK_N] tile of C = (A_q @ W_q^T)
    dequantized.  See the module docstring for the contract."""
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    # int64 offsets: the 27B matrices reach ~22M int32 words per operand and
    # the fused qkv/gate_up merges push row strides past int8-element int16
    # range; the scaled_mm_kernel carries the same note.
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    mask_am = offs_am < M
    mask_bn = offs_bn < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)

    # UNMASKED wide loads (the v4 idiom): the M/N tails are clamped onto the
    # last valid row instead of masked -- a clamped row re-reads valid data
    # whose product lands in a lane the masked store discards, so the
    # output stays exact.  Masked loads would lower to scalar ld.global.b32
    # (the ~10x M18-C pathology this structure exists to avoid).  K needs
    # no tail handling at all: the launcher rejects K % 64 != 0, so every
    # step's VW words are in-bounds and the k-mask would be all-true.
    # KW is constexpr (the operands are K-contiguous, so the word row
    # stride IS KW): a runtime stride cannot be proven 16-byte aligned and
    # the loads degrade to scalar -- the calibrated m18_g1_int8 comparison
    # in the census pins this.
    rows_a = tl.minimum(offs_am, M - 1)
    rows_w = tl.minimum(offs_bn, N - 1)

    offs_v = tl.arange(0, VW)
    offs_v = tl.max_contiguous(tl.multiple_of(offs_v, VW), VW)

    a_base = a_ptr + rows_a * KW
    b_base = b_ptr + rows_w * KW

    nsteps = KW // VW
    for it in range(nsteps):
        k0 = it * VW
        av = tl.load(a_base[:, None] + (k0 + offs_v)[None, :])  # [BM, VW] v4/row
        bv = tl.load(b_base[:, None] + (k0 + offs_v)[None, :])  # [BN, VW] once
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

    # Dequant once, at the end, in the contract's operand order:
    # (acc * s_a) * s_w, both scales fp32, then cast to the output dtype.
    s_a = tl.load(a_s_ptr + offs_am, mask=mask_am, other=0.0)
    s_b = tl.load(b_s_ptr + offs_bn, mask=mask_bn, other=0.0)
    c = (acc.to(tl.float32) * s_a[:, None]) * s_b[None, :]
    c = c.to(c_ptr.type.element_ty)

    # Bias is already in the output format: added after the cast (the
    # triton_scaled_mm epilogue order).
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_bn, mask=mask_bn, other=0.0)
        c += bias[None, :]

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


PREFILL_BM_ENV = "PASCAL_DP4A_PREFILL_BM"
_VALID_PREFILL_BM = (16, 32, 64)


def _prefill_bm_from_env() -> int:
    """Operator A/B override for the prefill tile (R27 round 20 request):
    PASCAL_DP4A_PREFILL_BM=16|32|64 — default 32 (the ptxas-measured
    near-spill-free pick).  64×64 was marginal at 8 warps in the scoping
    (248 B) but is UNMEASURED at this launcher's 4 warps — allowed for
    A/B measurement, not pre-validated.  128 is excluded outright
    (9.4 KB/thread spill, measured catastrophic).  Invalid values fail
    closed by name at pick time."""
    raw = os.environ.get(PREFILL_BM_ENV, "32")
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(
            f"pascal_dp4a_dense_int8: {PREFILL_BM_ENV}={raw!r} is not an "
            f"integer; valid values {_VALID_PREFILL_BM} (fail closed)"
        ) from None
    if v not in _VALID_PREFILL_BM:
        raise ValueError(
            f"pascal_dp4a_dense_int8: {PREFILL_BM_ENV}={v} is outside the "
            f"measured A/B family {_VALID_PREFILL_BM} (128 measured "
            f"catastrophic: 9.4 KB/thread spill; fail closed)"
        )
    return v


def _pick_tile(m: int, n: int) -> tuple[int, int]:
    """Tile picker, ptxas-measured 2026-10-26 (R27 kernel scoping,
    the port's kernel scoping study): BM=128 spilled the ENTIRE
    accumulator to local memory (9,408 B spill stores + 9,440 B spill
    loads per thread — every dp4a in the k-loop round-trips local
    storage), producing the measured flat ~0.11-0.13 TFLOP/s at every
    M.  BM=32 compiles near-spill-free (255 regs, 280 B ≈ 2%) and
    BM=16 spill-free (168 regs) — both already in the offline-proven
    family, and the two tiles Gate-B measured FASTER than fp16 in the
    decode regime.  Wide BN=128 at prefill spills 4.4 KB and is
    dropped: BN is always 64.  Prefill BM is operator-overridable for
    A/B measurement via PASCAL_DP4A_PREFILL_BM (default 32)."""
    if m <= 16:
        return 16, 64
    return _prefill_bm_from_env(), 64


NUM_WARPS_ENV = "PASCAL_DP4A_NUM_WARPS"
_VALID_NUM_WARPS = (4, 8)


def _num_warps_from_env() -> int:
    """Operator A/B override for the launch warp count (R27 round 29, L5b):
    PASCAL_DP4A_NUM_WARPS=4|8 — default 4 (the round-28 proven pin; L5a
    measured 8 warps flat at prefill and +4.0% decode at the BM16 tile).
    8 warps changed ONLY the spill profile of the wider prefill tiles
    (32,64): 280 B -> 0; (64,64): 4,076 B -> 248 B — those cells are
    L5b's unmeasured candidates.  Invalid values fail closed by name at
    launch time."""
    raw = os.environ.get(NUM_WARPS_ENV, str(NUM_WARPS))
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(
            f"pascal_dp4a_dense_int8: {NUM_WARPS_ENV}={raw!r} is not an "
            f"integer; valid values {_VALID_NUM_WARPS} (fail closed)"
        ) from None
    if v not in _VALID_NUM_WARPS:
        raise ValueError(
            f"pascal_dp4a_dense_int8: {NUM_WARPS_ENV}={v} is outside the "
            f"offline-proven warp family {_VALID_NUM_WARPS} (fail closed)"
        )
    return v


def _assert_proven_tile(bm: int, bn: int) -> None:
    if bm not in PROVEN_BM or bn not in PROVEN_BN:
        raise ValueError(
            f"pascal_dp4a_dense_int8 tile ({bm}, {bn}) is outside the "
            f"offline-compile-proven family BM={PROVEN_BM}, BN={PROVEN_BN}; "
            "refusing to JIT an unproven tile (fail closed by name)"
        )


def plan_pascal_dp4a_scaled_mm(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    x_s: torch.Tensor,
    w_s: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    """Validate operands and compute the launch geometry (pure, CPU-safe).

    Returns a dict describing the launch; raises ValueError with a named
    reason for every unsupported shape/dtype.  Split from the launcher so
    CPU tests can drive the tile/loop logic without Triton.
    """
    if x_q.dtype != torch.int8 or w_q.dtype != torch.int8:
        raise ValueError(
            "pascal_dp4a dense GEMM requires int8 x int8 operands; got "
            f"x_q={x_q.dtype}, w_q={w_q.dtype}"
        )
    m, k = x_q.shape
    n, k_w = w_q.shape
    if k_w != k:
        raise ValueError(f"K mismatch: x_q[1]={k}, w_q[1]={k_w}")
    if not x_q.is_contiguous() or not w_q.is_contiguous():
        raise ValueError(
            "x_q and w_q must be K-contiguous (the int32 word view is the "
            "dp4a operand contract); preprocess in "
            "process_weights_after_loading"
        )
    if k % 4 != 0:
        raise ValueError(
            f"K={k} is not a multiple of 4: the int32 word view is "
            "impossible (dp4a packs along K)"
        )
    kw = k // 4
    if kw % VW != 0:
        raise ValueError(
            f"K={k} is not a multiple of {4 * VW} (the VW={VW} word step); "
            "every served 27B projection K satisfies this"
        )
    if x_s.dtype != torch.float32 or w_s.dtype != torch.float32:
        raise ValueError(
            "scales must be fp32 per the M_W8A8 contract; got "
            f"x_s={x_s.dtype}, w_s={w_s.dtype}"
        )
    if tuple(x_s.reshape(-1).shape) != (m,):
        raise ValueError(f"x_s must be per-token [M, 1]; got {tuple(x_s.shape)}")
    if tuple(w_s.reshape(-1).shape) != (n,):
        raise ValueError(
            f"w_s must be per-output-channel [N, 1]; got {tuple(w_s.shape)}"
        )
    if bias is not None and bias.dtype != out_dtype:
        raise ValueError("bias dtype must match the output dtype")
    bm, bn = _pick_tile(m, n)
    _assert_proven_tile(bm, bn)
    nsteps = kw // VW
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    return {
        "m": m,
        "n": n,
        "k": k,
        "kw": kw,
        "nsteps": nsteps,
        "bm": bm,
        "bn": bn,
        "grid": grid,
        "has_bias": bias is not None,
        "out_shape": (m, n),
        "x_word_shape": (m, kw),
        "w_word_shape": (n, kw),
    }


BACKEND_ENV = "PASCAL_DP4A_BACKEND"
_VALID_BACKENDS = ("triton", "cuda")
_CUDA_SRC = os.path.join(os.path.dirname(__file__), "pascal_dp4a_gemm.cu")
_cuda_ext = None


def _backend_from_env() -> str:
    """PASCAL_DP4A_BACKEND=triton|cuda (default triton).  ``cuda`` selects the
    register-tiled CUDA dp4a kernels in ``pascal_dp4a_gemm.cu``; a failed
    build raises (never falls back to Triton)."""
    v = os.environ.get(BACKEND_ENV, "triton")
    if v not in _VALID_BACKENDS:
        raise ValueError(
            f"pascal_dp4a: {BACKEND_ENV}={v!r} not in {_VALID_BACKENDS} (fail closed)"
        )
    return v


def _load_cuda_ext():
    global _cuda_ext
    if _cuda_ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _cuda_ext = load_pascal_cuda_extension("pascal_dp4a_cuda", [_CUDA_SRC])
    return _cuda_ext


def _cuda_scaled_mm(x_q, w_q, x_s, w_s, out_dtype, bias):
    if out_dtype != torch.float16:
        raise ValueError(f"cuda backend is fp16-out only; got {out_dtype}")
    out = _load_cuda_ext().dp4a_gemm(
        x_q, w_q, x_s.reshape(-1).contiguous(), w_s.reshape(-1).contiguous()
    )
    if bias is not None:
        out += bias
    return out


def pascal_dp4a_scaled_mm(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    x_s: torch.Tensor,
    w_s: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """out[M, N] = ((x_q @ w_q^T) * x_s) * w_s, fp16 out.

    x_q int8 [M, K] K-contiguous; w_q int8 [N, K] in the checkpoint
    orientation (no transpose); x_s fp32 [M, 1]; w_s fp32 [N, 1].
    """
    plan = plan_pascal_dp4a_scaled_mm(x_q, w_q, x_s, w_s, out_dtype, bias)
    if _backend_from_env() == "cuda":
        return _cuda_scaled_mm(x_q, w_q, x_s, w_s, out_dtype, bias)
    out = torch.empty(plan["out_shape"], dtype=out_dtype, device=x_q.device)
    pascal_dp4a_dense_int8[plan["grid"]](
        x_q.view(torch.int32),
        w_q.view(torch.int32),
        out,
        x_s.reshape(-1),
        w_s.reshape(-1),
        bias if bias is not None else out,
        plan["m"],
        plan["n"],
        KW=plan["kw"],
        stride_cm=out.stride(0),
        stride_cn=out.stride(1),
        HAS_BIAS=plan["has_bias"],
        BLOCK_SIZE_M=plan["bm"],
        BLOCK_SIZE_N=plan["bn"],
        VW=VW,
        num_warps=_num_warps_from_env(),
        num_stages=NUM_STAGES,
    )
    return out


def _debug_w8a16(w_q: torch.Tensor) -> bool:
    """PASCAL_DEBUG_W8A16 = "1" (every linear) or a comma list of ``K:N``
    fnmatch patterns (per-rank shapes, e.g. ``8704:*``); diagnostics only."""
    spec = os.environ.get("PASCAL_DEBUG_W8A16")
    if not spec:
        return False
    if spec == "1":
        return True
    import fnmatch

    key = f"{w_q.shape[1]}:{w_q.shape[0]}"
    return any(fnmatch.fnmatch(key, pat) for pat in spec.split(","))


class PascalDP4AInt8ScaledMMLinearKernel(Int8ScaledMMLinearKernel):
    """The sm_61-only dense W8A8 kernel, selected ONLY on the Pascal cc 6.1
    family with a dynamic-symmetric channelwise recipe; every other device
    keeps the existing kernel order unchanged."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # An explicit capability is a stated premise (tests, forced
        # selection) and is evaluated on its own; otherwise ask the
        # platform -- through the exact-(6, 1) predicate, which asks the
        # CURRENT device (not device 0) on a mixed host.
        cap = compute_capability
        if cap is None:
            if not current_platform.is_cuda_alike():
                return False, "requires CUDA."
            if not is_pascal_sm61():
                cap_tuple = current_platform.get_device_capability()
                shown = (
                    "unavailable"
                    if cap_tuple is None
                    else f"({cap_tuple.major}, {cap_tuple.minor})"
                )
                return False, (
                    f"device compute capability {shown} is not exactly (6, 1)"
                )
            return True, None
        # dp4a exists on cc >= 6.1 (sm_60/P100 famously lacks it), but the
        # Pascal primitive is deliberately scoped to EXACTLY cc (6, 1): the
        # kernels are built and tuned only for the P40-class parts, cc 6.0 has
        # no dp4a, and cc >= 70 keeps the existing Turing+ kernel order.
        if cap != 61:
            return False, (
                f"compute capability {cap} is not exactly cc (6, 1); the "
                "Pascal dp4a kernels are built and tuned for the P40 class "
                "only (cc 6.0 has no dp4a, cc >= 7.0 uses the default W8A8 "
                "kernels)"
            )
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        # The Avesed W8A8 recipe (dynamic per-token symmetric input,
        # per-output-channel weight scales).  Anything else on cc 6.1 is
        # rejected by name rather than silently served wrongly.
        if not c.is_channelwise:
            return False, "requires per-output-channel weight scales"
        if c.is_static_input_scheme:
            return False, "requires dynamic per-token input quantization"
        if not c.input_symmetric:
            return False, "requires symmetric input quantization (no azp)"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        # Checkpoint orientation [N, K] int8, K contiguous, is the dp4a
        # operand layout: zero repack.  Only enforce contiguity (TP
        # K-sharding can leave a strided slice).
        w_q = getattr(layer, w_q_name)
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(w_q.data.contiguous(), requires_grad=False),
        )
        w_s = getattr(layer, w_s_name)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(w_s.data.contiguous(), requires_grad=False),
        )
        # Dynamic per-token input scheme: no static input scale/azp exists.
        setattr(layer, i_s_name, None)
        setattr(layer, i_zp_name, None)
        setattr(layer, azp_adj_name, None)

    def _get_layer_params(self, layer) -> tuple:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        return (
            getattr(layer, w_q_name),
            getattr(layer, w_s_name),
            getattr(layer, i_s_name),
            getattr(layer, i_zp_name),
            getattr(layer, azp_adj_name),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)
        # Dynamic per-token symmetric quantization (the checkpoint recipe;
        # static/asymmetric configs are rejected at can_implement).
        del i_s, i_zp, azp_adj
        if _debug_w8a16(w_q):
            # Diagnostics only (R27-F numerical-sensitivity study): skip the
            # activation quantization and multiply in fp32 against the
            # dequantized weights.  Slow; never a serving path.
            out = (x.float() @ (w_q.float() * w_s.float()).T).to(x.dtype)
            return out if bias is None else out + bias
        x_q, x_s, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
        return pascal_dp4a_scaled_mm(x_q, w_q, x_s, w_s, out_dtype=x.dtype, bias=bias)
