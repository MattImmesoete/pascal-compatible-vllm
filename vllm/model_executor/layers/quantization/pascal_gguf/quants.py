# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Portions adapted from ggml (https://github.com/ggml-org/ggml):
# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026 The ggml authors, MIT License; see NOTICE.
"""Bit-exact decoders for the GGUF block formats used by Qwen3.8-Flash-Next.

Supported types: Q8_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS (routed experts and dense
tensors) and Q6_K (output head). Every function takes raw block bytes as a uint8 tensor
of shape [n_blocks, type_size] on any device and runs in bounded temporaries
proportional to n_blocks; callers chunk large tensors.

The five expert formats reduce *exactly* to int8 codes + one fp32 scale per
32 values (see :func:`decode_groups`), which is the representation a
DP4A kernel consumes. This is a storage-to-execution mapping, not a
re-quantization: no rounding happens until the optional fp16 cast.

Block layouts follow ggml-quants (ggml-common.h); the IQ3_S and IQ3_XXS grids
are the ggml ``iq3s_grid`` and ``iq3xxs_grid`` tables (MIT licensed, ggml project).
"""

from dataclasses import dataclass

import numpy as np
import torch

QK_K = 256
GROUP = 32

# fmt: off
_IQ4_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10,
                1, 13, 25, 38, 53, 69, 89, 113)
_IQ3S_GRID_HEX = (
    "0000010002000500070010001100120014001600200021002500330040004200"
    "4500470051005300600062007100740077000001010102010401100111011501"
    "2001230127013101350144016101650172010002010205020702100213021602"
    "2102250230023402420245024702510253027002730203031103150320032203"
    "3103330336034403500352036703710375030004130417042104240432044004"
    "4304510470040205040520052205260533054105450547056605730506061106"
    "1306310652067106000702070407200722072607330750075407001001100210"
    "0410101011101310151017102010221031103410361054105610611072100011"
    "0111031106111011141121113011331141115011521170117611001212121512"
    "1712201224123212401243125512601272120113041307131013131321132713"
    "3013341341136213701303140514121414143114331442144614501454140115"
    "1015131521153015321551152016241627164416461601170317101712172117"
    "3517411762177017002001200320052007201020122014201620212023202720"
    "3020322041204320452050205220672070207320752000210221102113211721"
    "2221252131213421422151210122042207222122232230223722412253225722"
    "7122742200230223052311232223242331233323422350236623012407242024"
    "2324322435244124722475240425112522253725402553257025002602260726"
    "2126552661260527112726273027432750270230113013301530173022303130"
    "3330353042304430473051306330713001310331053114312131233140316031"
    "7231763100321232203232323432503201331033143321332333273330334133"
    "4333473355337333033411341634223431345234603464340135103512352535"
    "3235443556357335163641360137033720372237353700400440124020402440"
    "2740324041405040704002410741114113412241304135414341514155410142"
    "0342104215422142334240425742624270420443114313432043224331433543"
    "0044024424443744404471440545074521456245134634466046104715473047"
    "4347514702501050145022504050445047505250665074500151035105511251"
    "2151325172510052115223523052365253520253075310532753445351536553"
    "7353015404542054325446541255265551555355425602570457225711601360"
    "1560316033606060006120612761646112623462426255626262706200631463"
    "2163406325644364626400650365346560650566406611671367007004700770"
    "2070227036704070547062700271117124714371457101720472107216722172"
    "3072517202733273357353730174057413742074507422754275027631760077"
)
_IQ3XXS_GRID_U32 = (
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
)
# fmt: on


@dataclass(frozen=True)
class QuantFormat:
    """Static description of one GGUF block format.

    Attributes:
        name: ggml type name.
        ggml_type: ggml_type enum value.
        block_size: values per block.
        type_size: bytes per block.
        int8_groups: True if the format reduces exactly to int8 + group scales.
        plain_dtype: torch dtype name for unquantized F32/F16/BF16 tensors.

    """

    name: str
    ggml_type: int
    block_size: int
    type_size: int
    int8_groups: bool
    plain_dtype: str | None = None


FORMATS: dict[str, QuantFormat] = {
    "Q8_0": QuantFormat("Q8_0", 8, 32, 34, True),
    "IQ4_NL": QuantFormat("IQ4_NL", 20, 32, 18, True),
    "IQ4_XS": QuantFormat("IQ4_XS", 23, 256, 136, True),
    "IQ3_S": QuantFormat("IQ3_S", 21, 256, 110, True),
    "IQ3_XXS": QuantFormat("IQ3_XXS", 18, 256, 98, True),
    "Q6_K": QuantFormat("Q6_K", 14, 256, 210, False),
    "Q4_0": QuantFormat("Q4_0", 2, 32, 18, True),
    "Q5_0": QuantFormat("Q5_0", 6, 32, 22, True),
    "Q4_1": QuantFormat("Q4_1", 3, 32, 20, False),
    "Q5_1": QuantFormat("Q5_1", 7, 32, 24, False),
    "Q4_K": QuantFormat("Q4_K", 12, 256, 144, False),
    "Q5_K": QuantFormat("Q5_K", 13, 256, 176, False),
    "F32": QuantFormat("F32", 0, 1, 4, False, "float32"),
    "F16": QuantFormat("F16", 1, 1, 2, False, "float16"),
    "BF16": QuantFormat("BF16", 30, 1, 2, False, "bfloat16"),
}
FORMATS_BY_GGML = {f.ggml_type: f for f in FORMATS.values()}


def _build_iq3s_grid() -> np.ndarray:
    raw = np.frombuffer(
        _IQ3S_GRID_HEX.encode()
        if isinstance(_IQ3S_GRID_HEX, str)
        else b"".join(_IQ3S_GRID_HEX),
        dtype=np.uint8,
    )
    pairs = raw.reshape(-1, 2)
    nib = (np.where(pairs > 0x40, pairs + 9, pairs) & 0x0F) << np.array(
        [4, 0], dtype=np.uint8
    )
    byte = nib[:, 0] | nib[:, 1]
    vals = (byte.reshape(-1, 1) >> np.array([0, 4], dtype=np.uint8)) & 0x07
    odd = np.array([1, 3, 5, 7, 9, 11, 13, 15], dtype=np.int8)
    return odd[vals.reshape(-1)].reshape(512, 4)


_IQ3S_GRID_NP = _build_iq3s_grid()
# [256, 4] magnitudes (little-endian bytes of each table word; all <= 62, so int8 holds them with either sign)
_IQ3XXS_GRID_NP = np.array(_IQ3XXS_GRID_U32, dtype="<u4").view(np.int8).reshape(256, 4)
_TABLE_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _table(name: str, device: torch.device) -> torch.Tensor:
    key = (name, str(device))
    if key not in _TABLE_CACHE:
        if name == "iq3s_grid":
            t = torch.from_numpy(_IQ3S_GRID_NP.copy())
        elif name == "iq3xxs_grid":
            t = torch.from_numpy(_IQ3XXS_GRID_NP.copy())
        else:
            t = torch.tensor(_IQ4_KVALUES, dtype=torch.int8)
        _TABLE_CACHE[key] = t.to(device)
    return _TABLE_CACHE[key]


def _check(fmt: QuantFormat, raw: torch.Tensor) -> None:
    if raw.dtype != torch.uint8 or raw.dim() != 2:
        raise ValueError(f"{fmt.name}: raw must be uint8 [n_blocks, type_size]")
    if raw.shape[1] != fmt.type_size:
        raise ValueError(
            f"{fmt.name}: expected type_size {fmt.type_size}, got {raw.shape[1]}"
        )


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).to(torch.float32)


def _nibbles_lo_hi(qs: torch.Tensor) -> torch.Tensor:
    """Returns [..., 2 * nbytes]: low nibbles first, then high nibbles."""
    q = qs.to(torch.int16)
    return torch.cat([q & 0x0F, (q >> 4) & 0x0F], dim=-1)


def _q5_codes(qh: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
    """Q5_0/Q5_1 unsigned 5-bit codes [n, 32]: bit j of the u32 ``qh`` is value j's high bit."""
    h = qh.to(torch.int64)
    h = h[:, 0] | (h[:, 1] << 8) | (h[:, 2] << 16) | (h[:, 3] << 24)
    bits = (h.unsqueeze(-1) >> torch.arange(32, device=qh.device)) & 1
    return _nibbles_lo_hi(qs) | (bits.to(torch.int16) << 4)


def _k_scale_min(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The 8 six-bit (scale, min) pairs of a Q4_K/Q5_K block (ggml get_scale_min_k4), int32 [n, 8] each."""
    q = scales.to(torch.int32)
    sc = torch.cat(
        [q[:, 0:4] & 63, (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)], dim=1
    )
    mn = torch.cat([q[:, 4:8] & 63, (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)], dim=1)
    return sc, mn


def _affine(qtype: str, raw: torch.Tensor) -> torch.Tensor:
    """fp32 reconstruction of the formats with an additive term, in ggml's operation order.

    Q4_1/Q5_1: ``code * d + m``; Q4_K/Q5_K: ``(d * sc) * code - (dmin * m)`` per 32 values, each
    product and sum rounded to fp32 separately (dequantize_row_*, ggml-quants.c).
    """
    n = raw.shape[0]
    if qtype in ("Q4_1", "Q5_1"):
        d, m = _f16(raw[:, 0:2]), _f16(raw[:, 2:4])
        if qtype == "Q4_1":
            codes = _nibbles_lo_hi(raw[:, 4:20])
        else:
            codes = _q5_codes(raw[:, 4:8], raw[:, 8:24])
        return codes.to(torch.float32) * d + m
    d, dmin = _f16(raw[:, 0:2]), _f16(raw[:, 2:4])
    sc, mn = _k_scale_min(raw[:, 4:16])
    d1 = d * sc.to(torch.float32)  # [n, 8]
    m1 = dmin * mn.to(torch.float32)
    qs = raw[:, -128:].reshape(n, 4, 32).to(torch.int16)
    codes = torch.stack([qs & 0xF, qs >> 4], dim=2).reshape(
        n, 8, 32
    )  # sub-block 2j: low, 2j+1: high
    if qtype == "Q5_K":
        qh = raw[:, 16:48].to(torch.int16).reshape(n, 1, 32)
        bit = torch.arange(8, device=raw.device, dtype=torch.int16).reshape(1, 8, 1)
        codes = codes | (((qh >> bit) & 1) << 4)
    w = codes.to(torch.float32) * d1.unsqueeze(-1) - m1.unsqueeze(-1)
    return w.reshape(n, 256)


def decode_groups(qtype: str, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decodes a block tensor into exact int8 codes and per-32 fp32 scales.

    Args:
        qtype: One of Q8_0, Q4_0, Q5_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS.
        raw: uint8 [n_blocks, type_size].

    Returns:
        (codes, scales): int8 [n_blocks, block_size] and float32
        [n_blocks, block_size // 32]. codes * scales per group equals
        the format's reconstruction (in fp32) exactly.

    Raises:
        ValueError: If the type is not an int8-group format or the shape is wrong.

    """
    fmt = FORMATS[qtype]
    if not fmt.int8_groups:
        raise ValueError(f"{qtype} has no exact int8 + group-scale form")
    _check(fmt, raw)
    n = raw.shape[0]
    dev = raw.device
    if qtype == "Q8_0":
        d = _f16(raw[:, :2])
        return raw[:, 2:].contiguous().view(torch.int8), d
    if qtype == "Q4_0":
        d = _f16(raw[:, :2])
        return (_nibbles_lo_hi(raw[:, 2:18]) - 8).to(torch.int8), d
    if qtype == "Q5_0":
        d = _f16(raw[:, :2])
        return (_q5_codes(raw[:, 2:6], raw[:, 6:22]) - 16).to(torch.int8), d
    if qtype == "IQ4_NL":
        d = _f16(raw[:, :2])
        idx = _nibbles_lo_hi(raw[:, 2:18]).to(torch.int32).reshape(-1)
        return _table("kv", dev).index_select(0, idx).reshape(n, 32), d
    if qtype == "IQ4_XS":
        d = _f16(raw[:, :2])
        sh = raw[:, 2:4].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        sl = raw[:, 4:8].to(torch.int32)
        low = torch.stack([sl & 0x0F, (sl >> 4) & 0x0F], dim=-1).reshape(n, 8)
        shift = torch.arange(8, device=dev, dtype=torch.int32) * 2
        high = (sh.reshape(n, 1) >> shift) & 0x03
        ls = (low | (high << 4)) - 32
        scales = d * ls.to(torch.float32)
        qs = raw[:, 8:136].reshape(n, 8, 16)
        idx = _nibbles_lo_hi(qs).reshape(-1).to(torch.int32)
        return _table("kv", dev).index_select(0, idx).reshape(n, 256), scales
    if qtype == "IQ3_XXS":
        # block: fp16 d | 64 grid indices | 8 little-endian u32 (one per 32 values: 4 x 7 sign bits, 4 scale bits)
        d = _f16(raw[:, :2])
        idx = raw[:, 2:66].to(torch.int64).reshape(-1)
        aux = raw[:, 66:98].reshape(n, 8, 4).to(torch.int64)
        aux = (
            aux[..., 0] | (aux[..., 1] << 8) | (aux[..., 2] << 16) | (aux[..., 3] << 24)
        )
        scales = d * (0.5 + (aux >> 28).to(torch.float32)) * 0.5
        shift = torch.arange(4, device=dev, dtype=torch.int64) * 7
        s7 = (
            aux.unsqueeze(-1) >> shift
        ) & 127  # [n, 8, 4]: signs of 8 consecutive values
        bit = torch.arange(7, device=dev, dtype=torch.int64)
        parity = ((s7.unsqueeze(-1) >> bit) & 1).sum(-1) & 1  # the 8th sign bit
        s8 = s7 | (parity << 7)
        neg = ((s8.unsqueeze(-1) >> torch.arange(8, device=dev)) & 1).reshape(n, 256)
        grid = _table("iq3xxs_grid", dev).index_select(0, idx).reshape(n, 256)
        return grid * (1 - 2 * neg.to(torch.int8)), scales
    if qtype != "IQ3_S":
        raise ValueError(f"no int8 decoder for {qtype}")
    d = _f16(raw[:, :2])
    qs = raw[:, 2:66].to(torch.int32)
    qh = raw[:, 66:74]
    signs = raw[:, 74:106]
    sc = raw[:, 106:110].to(torch.int32)
    nib = torch.stack([sc & 0x0F, (sc >> 4) & 0x0F], dim=-1).reshape(n, 8)
    scales = d * (1 + 2 * nib).to(torch.float32)
    bit = torch.arange(8, device=dev, dtype=torch.uint8)
    hi = ((qh.reshape(n, 8, 1) >> bit) & 1).reshape(n, 64).to(torch.int32)
    idx = (qs | (hi << 8)).reshape(-1)
    grid = _table("iq3s_grid", dev).index_select(0, idx).reshape(n, 256)
    sg = ((signs.reshape(n, 32, 1) >> bit) & 1).reshape(n, 256).to(torch.int8)
    return grid * (1 - 2 * sg), scales


def dequantize(
    qtype: str, raw: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Dequantizes a block tensor.

    Args:
        qtype: One of FORMATS.
        raw: uint8 [n_blocks, type_size].
        dtype: Output dtype; the fp32 reconstruction is cast last.

    Returns:
        Tensor [n_blocks, block_size].

    """
    fmt = FORMATS[qtype]
    _check(fmt, raw)
    n = raw.shape[0]
    if fmt.plain_dtype is not None:
        plain = raw.contiguous().view(getattr(torch, fmt.plain_dtype))
        return plain.reshape(n, 1).to(dtype)
    if fmt.int8_groups:
        codes, scales = decode_groups(qtype, raw)
        w = codes.to(torch.float32).reshape(n, -1, GROUP) * scales.reshape(n, -1, 1)
        return w.reshape(n, fmt.block_size).to(dtype)
    if qtype in ("Q4_1", "Q5_1", "Q4_K", "Q5_K"):
        return _affine(qtype, raw).to(dtype)
    if qtype != "Q6_K":
        raise ValueError(f"no decoder for {qtype}")
    ql = raw[:, :128].to(torch.int16)
    qh = raw[:, 128:192].to(torch.int16)
    sc = raw[:, 192:208].contiguous().view(torch.int8).to(torch.float32)
    d = _f16(raw[:, 208:210])
    lo = torch.cat(
        [ql.reshape(n, 2, 1, 64) & 0x0F, (ql.reshape(n, 2, 1, 64) >> 4) & 0x0F], dim=2
    )
    lo = lo.reshape(n, 8, 32)
    sh = torch.tensor([0, 2, 4, 6], device=raw.device, dtype=torch.int16)
    hi = ((qh.reshape(n, 2, 1, 32) >> sh.reshape(1, 1, 4, 1)) & 0x03).reshape(n, 8, 32)
    q = ((lo | (hi << 4)) - 32).to(torch.float32).reshape(n, 16, 16)
    return ((d * sc).reshape(n, 16, 1) * q).reshape(n, 256).to(dtype)


def n_blocks(qtype: str, n_elements: int) -> int:
    """Returns the block count for n_elements values.

    Raises:
        ValueError: If n_elements is not a multiple of the block size.

    """
    bs = FORMATS[qtype].block_size
    if n_elements % bs:
        raise ValueError(f"{qtype}: {n_elements} is not a multiple of {bs}")
    return n_elements // bs


def tensor_bytes(qtype: str, n_elements: int) -> int:
    """Returns the byte size of n_elements values in qtype."""
    return n_blocks(qtype, n_elements) * FORMATS[qtype].type_size
