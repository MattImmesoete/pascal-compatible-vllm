# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense weights kept quantized (D3-3): exact repack of GGUF blocks and the small-M kernel.

A Q8_0 or Q6_K tensor [N, K] is repacked, without changing any value, into int8 codes [N, K] and one scale per G
consecutive values of a row: Q8_0 -> G = 32 with the block's fp16 d; Q6_K -> G = 16 with d * sub-scale in fp32
(an fp16 times an int8 is exact in fp32). ``codes * scales`` per group equals :func:`.quants.dequantize` in fp32, and
:func:`dequant_rows` rounds it to fp16 exactly like the loader does.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearMethodBase

from .quants import FORMATS

logger = init_logger(__name__)

_SRC = os.path.join(os.path.dirname(__file__), "pascal_gguf_dense.cu")
_ext = None

QTYPE_GROUP = {"Q8_0": 32, "Q6_K": 16}


def load_ext():
    """JIT-builds (or reuses) the dense kernel extension for the current device's architecture."""
    global _ext
    if _ext is None:
        from vllm.utils.pascal_jit import load_pascal_cuda_extension

        _ext = load_pascal_cuda_extension("pascal_gguf_dense", [_SRC], for_device=True)
    return _ext


def repack(qtype: str, raw_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Repacks GGUF block rows into (codes int8 [N, K], scales [N, K / G]).

    Args:
        qtype: ``"Q8_0"`` or ``"Q6_K"``.
        raw_rows: uint8 [N, row_bytes] (whole blocks per row), on any device.

    Returns:
        codes (int8) and scales (fp16 for Q8_0, fp32 for Q6_K) on ``raw_rows.device``.

    """
    fmt = FORMATS[qtype]
    n, rb = raw_rows.shape
    nb = rb // fmt.type_size
    if nb * fmt.type_size != rb:
        raise ValueError(f"{qtype}: row of {rb} bytes is not whole blocks")
    k = nb * fmt.block_size
    blk = raw_rows.reshape(n, nb, fmt.type_size)
    if qtype == "Q8_0":
        scales = blk[:, :, :2].contiguous().view(torch.float16).reshape(n, nb)
        codes = blk[:, :, 2:].contiguous().view(torch.int8).reshape(n, k)
        return codes, scales
    if qtype == "Q6_K":  # mirrors quants.dequantize's Q6_K branch value order
        b = blk.reshape(n * nb, fmt.type_size)
        m = b.shape[0]
        ql = b[:, :128].to(torch.int16)
        qh = b[:, 128:192].to(torch.int16)
        sc = b[:, 192:208].contiguous().view(torch.int8).to(torch.float32)
        d = b[:, 208:210].contiguous().view(torch.float16).to(torch.float32)
        lo = torch.cat(
            [ql.reshape(m, 2, 1, 64) & 0x0F, (ql.reshape(m, 2, 1, 64) >> 4) & 0x0F],
            dim=2,
        ).reshape(m, 8, 32)
        sh = torch.tensor([0, 2, 4, 6], device=b.device, dtype=torch.int16)
        hi = ((qh.reshape(m, 2, 1, 32) >> sh.reshape(1, 1, 4, 1)) & 0x03).reshape(
            m, 8, 32
        )
        q = ((lo | (hi << 4)) - 32).to(torch.int8).reshape(n, k)
        scales = (d * sc).reshape(n, nb * 16).contiguous()
        return q.contiguous(), scales
    raise ValueError(f"no exact int8 repack for {qtype}")


def group_of(scales: torch.Tensor, codes: torch.Tensor) -> int:
    return codes.shape[1] // scales.shape[1]


def dequant_rows(
    codes: torch.Tensor, scales: torch.Tensor, row0: int, nrows: int, out: torch.Tensor
) -> torch.Tensor:
    """fp16 rows [row0, row0 + nrows) of the weight into ``out`` (flat or [nrows, K]); returns the [nrows, K] view."""
    k = codes.shape[1]
    load_ext().dq_dequant(codes, scales, group_of(scales, codes), row0, nrows, out)
    return out.reshape(-1)[: nrows * k].view(nrows, k)


def dq_small(codes, scales, x, y, mt, r, ks):
    """Y = x . W^T with the small-M kernel and an explicit config (see pascal_gguf_dense.cu)."""
    load_ext().dq_small(codes, scales, group_of(scales, codes), x, y, mt, r, ks)
    return y


# ---------------------------------------------------------------------------------------------------------------------
# Loader side: GGUF raw rows -> repacked (codes, scales) -> the inverse transforms of inverse_map at row / group
# granularity -> one uint8 row per output row: [K codes | K / G scales]. The packed row is what the linear layer's
# own weight_loader copies (merged layers narrow rows only), and process_weights_after_loading splits it again.


def pack_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    n = codes.shape[0]
    return torch.cat(
        [codes.view(torch.uint8), scales.contiguous().view(torch.uint8).reshape(n, -1)],
        dim=1,
    )


def transform(
    kind: str, codes: torch.Tensor, scales: torch.Tensor, gdn
) -> tuple[torch.Tensor, torch.Tensor]:
    """inverse_map._apply for repacked weights: row permutations move whole rows, the column permutation moves whole
    scale groups (head_v_dim must be a multiple of G). Unsupported kinds raise (never a silent wrong transform)."""
    from .inverse_map import unreorder_v

    g = codes.shape[1] // scales.shape[1]
    if kind == "id":
        return codes, scales
    if kind == "qkv":
        qk = 2 * gdn.num_k_heads * gdn.head_k_dim
        return (
            torch.cat([codes[:qk], unreorder_v(codes[qk:], 0, gdn, gdn.head_v_dim)], 0),
            torch.cat(
                [scales[:qk], unreorder_v(scales[qk:], 0, gdn, gdn.head_v_dim)], 0
            ),
        )
    if kind == "v_rows_d":
        return unreorder_v(codes, 0, gdn, gdn.head_v_dim), unreorder_v(
            scales, 0, gdn, gdn.head_v_dim
        )
    if kind == "out_cols":
        if gdn.head_v_dim % g:
            raise ValueError(
                f"out_cols: head_v_dim {gdn.head_v_dim} is not a multiple of the group {g}"
            )
        return unreorder_v(codes, 1, gdn, gdn.head_v_dim), unreorder_v(
            scales, 1, gdn, gdn.head_v_dim // g
        )
    raise ValueError(f"no quantized form of transform {kind!r}")


def load_packed(t, kind: str, gdn, device) -> torch.Tensor:
    """GGUF tensor -> packed uint8 rows on ``device`` (exact; see module docstring)."""
    fmt = FORMATS[t.qtype]
    k = t.shape[-1]
    rows = t.n_elements // k
    raw = torch.from_numpy(
        t.raw().reshape(rows, k // fmt.block_size * fmt.type_size).copy()
    ).to(device)
    codes, scales = repack(t.qtype, raw)
    codes, scales = transform(kind, codes, scales, gdn)
    return pack_rows(codes.contiguous(), scales.contiguous())


# ---------------------------------------------------------------------------------------------------------------------
# Linear method

DEFAULT_PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "kv_proj": ["key_proj", "value_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
SUPPORTED_KINDS = ("id", "qkv", "v_rows_d", "out_cols")


_SMALL_M_BY_CC: dict = {}


def small_m_max(device=None) -> int:
    """Largest token count served by the small-M kernel on ``device``; larger calls use the exact fp16 weight +
    F.linear. Measured adoption bounds (D3-3 K1, kernel vs cuBLAS fp16 summed over the 48 layers' shapes): sm_61
    (P40) 12 (<= 0.5x for every M in 2..12; 0.56x at 13); other architectures 4 (RTX 3090: <= 0.80x up to 4, 1.07x
    at 5). 2026-12-04 (Qwen4 shapes, kernel micro-benchmark): against what large M actually costs here
    (dequantize to fp16 + F.linear), sm_61 is 0.40-0.62x at M=16 and 0.72-0.90x at M=24 (LM head 0.41x / 0.90x),
    parity near 32 -> sm_61 bound 24. ``PASCAL_GGUF_DENSE_SMALL_M`` overrides both."""
    env = os.environ.get("PASCAL_GGUF_DENSE_SMALL_M")
    if env:
        return int(env)
    idx = torch.cuda.current_device() if device is None else torch.device(device).index
    if idx not in _SMALL_M_BY_CC:
        _SMALL_M_BY_CC[idx] = (
            24 if torch.cuda.get_device_capability(idx) == (6, 1) else 4
        )
    return _SMALL_M_BY_CC[idx]


# Smallest token count the DP4A GEMM serves. Provisional, from a kernel
# micro-benchmark only (P40, 2026-12-08, Qwen4 shapes, activation rounding
# included): vs dequantize + F.linear it is 0.5-1.1x as fast at M=8, 1.2-3.1x at
# M=64 and 2.0-2.7x at M=512 (through apply(), the 1024 x 2048 layer is at parity at
# M=64). 64 also keeps decode batches below 64 tokens on the exact paths.
DP4A_MIN_M = 64


def dp4a_wanted(g: int, x: torch.Tensor, m: int) -> bool:
    """Whether this call uses the DP4A GEMM.

    Opt-in (``PASCAL_GGUF_DENSE_DP4A=1``): activations are rounded to int8 per 32
    values, so outputs differ from the exact paths by that rounding. sm_61 only,
    Q8_0 (G = 32) only, never inside a CUDA graph capture.
    """
    return (
        os.environ.get("PASCAL_GGUF_DENSE_DP4A") == "1"
        and g == 32
        and m >= DP4A_MIN_M
        and x.dtype == torch.float16
        and torch.cuda.get_device_capability(x.device) == (6, 1)
        and not torch.cuda.is_current_stream_capturing()
    )


def dq_dp4a(codes: torch.Tensor, scales: torch.Tensor, x: torch.Tensor):
    """fp16 [M, N] = x . W^T (G = 32) with int8-rounded activations (DP4A)."""
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    y = torch.empty(x.shape[0], codes.shape[0], dtype=torch.float16, device=x.device)
    load_ext().dq_dp4a(codes, scales, x, y)
    return y


# ---------------------------------------------------------------------------
# Decode batches with int8 activations (PASCAL_GGUF_DECODE_DP4A=1)

# Token range of the decode DP4A kernel. From a kernel micro-benchmark (P40,
# 2026-12-08, Qwen4 shapes, activation rounding included): the large layers and
# the output head are at parity with the exact paths at M=4 and 1.5x / 1.5x as
# fast at M=8; at M=64 it is 2-4x as fast as dequantize + F.linear. Above the
# upper bound an eager call is taken to be a prefill chunk and keeps the prefill
# choice; inside a CUDA graph capture every call is a decode step.
DECODE_DP4A_MIN_M = 8
DECODE_DP4A_MAX_M = 64

_DECODE_CHUNK = 64  # tokens the scratch holds; larger calls run in chunks
_DECODE_PART = _DECODE_CHUNK * 8192  # fp32 partial sums of a split K
# (device index, pool) -> (xq, xs, part). Allocated while the weights are
# processed, never inside a graph. Shared-expert layers have their own pool:
# they may run on a side stream beside the main one.
_SCRATCH: dict = {}


def decode_dp4a_forced() -> bool:
    """Test knob: every call of any size takes the decode kernel."""
    return os.environ.get("PASCAL_GGUF_DECODE_DP4A_FORCE") == "1"


def decode_dp4a_enabled(device) -> bool:
    return (
        os.environ.get("PASCAL_GGUF_DECODE_DP4A") == "1" or decode_dp4a_forced()
    ) and torch.cuda.get_device_capability(device) == (6, 1)


def decode_dp4a_wanted(g: int, x: torch.Tensor, m: int) -> bool:
    """Whether this call uses the decode DP4A kernel.

    Opt-in, sm_61 only: activations are rounded to int8 per 32 values.
    """
    if x.dtype != torch.float16 or m < 1 or not decode_dp4a_enabled(x.device):
        return False
    if decode_dp4a_forced():
        return True
    if m < DECODE_DP4A_MIN_M:
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    # an eager call that the prefill GEMM serves stays with it
    return m <= DECODE_DP4A_MAX_M and not dp4a_wanted(g, x, m)


def prepare_decode_scratch(device: torch.device, k: int, pool: str):
    """Allocates (or grows) the scratch of ``pool`` for layers of input size K."""
    key = (device.index, pool)
    have = _SCRATCH.get(key)
    if have is not None and have[0].numel() >= _DECODE_CHUNK * k // 4:
        return have
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "pascal_gguf decode DP4A: no scratch was prepared before the CUDA "
            "graph capture"
        )
    _SCRATCH[key] = (
        torch.empty(_DECODE_CHUNK * k // 4, dtype=torch.int32, device=device),
        torch.empty(_DECODE_CHUNK * k // 32, dtype=torch.float32, device=device),
        torch.empty(_DECODE_PART, dtype=torch.float32, device=device),
    )
    return _SCRATCH[key]


def decode_config(n: int, k: int, m: int) -> tuple[int, int]:
    """(tile tokens, K split) of the decode kernel for an [n, k] weight.

    The split depends on the shape only: it fixes the order of each output's sum,
    so a token's result does not depend on how many others share the call. The
    tile size changes speed, not results. A split fills the GPU with blocks when
    there are few rows (at most 128 blocks of 64 rows, at least 8 groups of 32
    values each).
    """
    bm = 32 if m > 16 or n >= 12288 else 16
    blocks, ks = -(-n // 64), 1
    while ks < 16 and blocks * ks * 2 <= 128 and (k // 32) // (ks * 2) >= 8:
        ks *= 2
    return bm, ks


def dq_decode(
    codes: torch.Tensor, scales: torch.Tensor, x: torch.Tensor, pool: str = "main"
):
    """fp16 [M, N] = x . W^T with int8-rounded activations, graph safe."""
    n, k = codes.shape
    m = x.shape[0]
    if x.stride(-1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
        x = x.contiguous()
    xq, xs, part = prepare_decode_scratch(x.device, k, pool)
    y = torch.empty(m, n, dtype=torch.float16, device=x.device)
    bm, ks = decode_config(n, k, m)
    g = group_of(scales, codes)
    load_ext().dq_decode(codes, scales, g, x, y, xq, xs, part, bm, ks)
    return y


def kernel_config(n: int, k: int, m: int) -> tuple[int, int, int]:
    """(mt, r, ks) for an [n, k] weight and m tokens (D3-3 K1 sweep winners). KS depends on the shape only, so a
    token's result does not depend on how many other tokens share the call: decode is batch-invariant up to
    small_m_max() (mt and r change neither the per-token summation order nor the lane reduction)."""
    ks = 4 if k >= 8192 else 2
    if m == 1:
        return 1, 4, ks
    if m == 2:
        return 2, 8, ks
    if k >= 6144 and 4 < m <= 8:
        return 8, 4, ks
    return 4, 4, ks


class PascalGgufDenseLinearMethod(LinearMethodBase):
    """Dense linear layer kept as exact int8 codes + per-group scales (Q8_0 sources); fp16 activations/outputs.

    Small token counts (decode) use the small-M kernel; larger calls dequantize into a bounded fp16 workspace that is
    bit-identical to the weight the unquantized path loads and call the same ``F.linear``.
    With ``PASCAL_GGUF_DENSE_DP4A=1`` (sm_61), calls of at least ``DP4A_MIN_M``
    tokens use the int8-activation GEMM instead. With
    ``PASCAL_GGUF_DECODE_DP4A=1`` (sm_61), calls of ``DECODE_DP4A_MIN_M`` to
    ``DECODE_DP4A_MAX_M`` tokens, and every call of at least
    ``DECODE_DP4A_MIN_M`` tokens inside a CUDA graph capture, use the decode
    int8-activation kernel (also for the Q6_K output head).
    """

    # fp16 workspace bound per call (80 MiB). Must cover every dense linear layer (largest: QSA qkv_proj 13312 x 2560 =
    # 34.1M): a weight split into row chunks makes cuBLAS pick other kernels (seen on sm_86), so the prefill output
    # would no longer be bit-identical to the unquantized path. Only larger weights (none today) run in chunks.
    _WS_ELEMS = 40 << 20

    def __init__(self, qtype: str, gguf_names: list[str]):
        if qtype not in QTYPE_GROUP:
            raise ValueError(qtype)
        self.qtype, self.g = qtype, QTYPE_GROUP[qtype]
        self.sbytes = 2 if self.g == 32 else 4
        self.gguf_names = list(gguf_names)
        shared = any("_shexp." in name for name in self.gguf_names)
        self.pool = "shexp" if shared else "main"

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        from vllm.model_executor.utils import set_weight_attrs

        k = input_size_per_partition
        if k % 32 or params_dtype != torch.float16:
            raise ValueError(
                f"pascal_gguf dense quant needs K % 32 == 0 and fp16 (K={k}, {params_dtype})"
            )
        weight_loader = extra_weight_attrs.pop("weight_loader")
        w = torch.nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                k + (k // self.g) * self.sbytes,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("weight", w)
        set_weight_attrs(
            w, {"input_dim": 1, "output_dim": 0, "weight_loader": weight_loader}
        )
        set_weight_attrs(w, extra_weight_attrs)
        layer.dq_k = k

    def process_weights_after_loading(self, layer) -> None:
        w, k = layer.weight.data, layer.dq_k
        codes = w[:, :k].contiguous().view(torch.int8)
        scales = (
            w[:, k:].contiguous().view(torch.float16 if self.g == 32 else torch.float32)
        )
        layer.weight = torch.nn.Parameter(
            codes, requires_grad=False
        )  # [N, K]: shape introspection still works
        layer.register_buffer("dq_scales", scales, persistent=False)
        if codes.is_cuda and decode_dp4a_enabled(codes.device):
            load_ext()
            prepare_decode_scratch(codes.device, k, self.pool)
            logger.info_once(
                "pascal_gguf: decode DP4A is on (%s calls)",
                "all" if decode_dp4a_forced() else "decode-sized",
            )

    def apply(
        self, layer, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        codes, scales = layer.weight, layer.dq_scales
        n, k = codes.shape
        lead = x.shape[:-1]
        x2 = x.reshape(-1, k)
        m = x2.shape[0]
        if decode_dp4a_wanted(self.g, x2, m):
            y = dq_decode(codes, scales, x2, self.pool)
            if bias is not None:
                y += bias
            return y.reshape(*lead, n)
        if 0 < m <= small_m_max(x.device):
            mt, r, ks = kernel_config(n, k, m)
            xin = x2
            if xin.stride(-1) != 1 or xin.stride(0) % 8 or xin.data_ptr() % 16:
                xin = xin.contiguous()
            y = torch.empty(m, n, dtype=torch.float16, device=x.device)
            load_ext().dq_small(codes, scales, self.g, xin, y, mt, r, ks)
            if bias is not None:
                y += bias
            return y.reshape(*lead, n)
        if dp4a_wanted(self.g, x2, m):
            y = dq_dp4a(codes, scales, x2)
            if bias is not None:
                y += bias
            return y.reshape(*lead, n)
        step = max(1, self._WS_ELEMS // k)
        if n <= step:
            ws = torch.empty(n * k, dtype=torch.float16, device=x.device)
            return torch.nn.functional.linear(
                x, dequant_rows(codes, scales, 0, n, ws), bias
            )
        y = torch.empty(m, n, dtype=torch.float16, device=x.device)
        ws = torch.empty(step * k, dtype=torch.float16, device=x.device)
        for r0 in range(0, n, step):
            nr = min(step, n - r0)
            y[:, r0 : r0 + nr] = torch.nn.functional.linear(
                x2,
                dequant_rows(codes, scales, r0, nr, ws),
                None if bias is None else bias[r0 : r0 + nr],
            )
        return y.reshape(*lead, n)


def dense_quant_enabled() -> bool:
    """Q8_0 dense linear layers stay quantized (default; D3-3: exact weights, prefill bit-identical, decode within the
    teacher-forced limit, ~0.8 GiB less per PP=3 stage). ``PASCAL_GGUF_DENSE_QUANT=0`` loads them as fp16 instead."""
    return os.environ.get("PASCAL_GGUF_DENSE_QUANT", "1") != "0"


def gguf_dense_index(model) -> tuple[dict, dict]:
    """(hf name -> [gguf names], gguf name -> transform kind) for the checkpoint's dense tensors."""
    from .arch import get_arch

    return get_arch(model).dense_index(model)


def resolve_dense_layer(
    prefix: str,
    hf_to_gguf: dict,
    kinds: dict,
    tensors: dict,
    packed: dict,
    lm_prefix: str = "model.language_model.",
) -> list[str] | None:
    """GGUF tensors feeding the linear layer at ``prefix`` if ALL are Q8_0 with a supported transform, else None."""
    import regex as re

    m = re.search(r"layers\.(\d+)\.(.+)$", prefix)
    if not m:
        return None
    n, path = m.groups()
    parent, _, leaf = path.rpartition(".")
    names = []
    for child in packed.get(leaf, [leaf]):
        hf = f"{lm_prefix}layers.{n}.{parent + '.' if parent else ''}{child}.weight"
        src = hf_to_gguf.get(hf)
        if not src or len(src) != 1:
            return None
        g = src[0]
        if tensors[g].qtype != "Q8_0" or kinds.get(g) not in SUPPORTED_KINDS:
            return None
        names.append(g)
    return names


class PascalGgufEmbeddingMethod:
    """Token embedding kept as exact int8 codes + per-32 fp16 scales (Q8_0 ``token_embd``); rows are dequantized on
    lookup with the loader's single fp16 rounding, so outputs are bit-identical to the fp16 table (D3-4 item 4a)."""

    def embedding(self, layer, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).contiguous()
        out = torch.empty(
            flat.numel(), layer.weight.shape[1], dtype=torch.float16, device=ids.device
        )
        load_ext().dq_embed(layer.weight, layer.dq_scales, 32, flat, out)
        return out.reshape(*ids.shape, layer.weight.shape[1])

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("the quantized token embedding is not an output head")

    def process_weights_after_loading(self, layer) -> None:
        return


def quantize_token_embedding(model, gguf_model, device) -> float:
    """Replaces the fp16 token-embedding table of ``model`` (if this rank has one and the GGUF stores it as Q8_0)
    with exact int8 codes + scales read from the GGUF. Returns the GiB freed (0.0 if nothing was converted)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    t = gguf_model.tensors.get("token_embd.weight")
    if t is None or t.qtype != "Q8_0":
        return 0.0
    freed = 0.0
    for mod in model.modules():
        if not isinstance(mod, VocabParallelEmbedding) or isinstance(
            mod, ParallelLMHead
        ):
            continue
        w = getattr(mod, "weight", None)
        if (
            w is None
            or w.dtype != torch.float16
            or tuple(w.shape) != tuple(t.shape)
            or getattr(mod, "tp_size", 1) != 1
        ):
            continue
        fmt = FORMATS["Q8_0"]
        rows, k = t.shape
        raw = torch.from_numpy(
            t.raw().reshape(rows, k // fmt.block_size * fmt.type_size).copy()
        ).to(device)
        codes, scales = repack("Q8_0", raw)
        del raw
        freed += (w.numel() * 2 - codes.numel() - scales.numel() * 2) / 2**30
        mod.weight = torch.nn.Parameter(codes.contiguous(), requires_grad=False)
        mod.register_buffer("dq_scales", scales.contiguous(), persistent=False)
        mod.quant_method = PascalGgufEmbeddingMethod()  # type: ignore[assignment]
    if freed:
        torch.cuda.empty_cache()
    return freed
