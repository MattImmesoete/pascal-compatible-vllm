# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal GGUF v3 writer and tiny synthetic checkpoints for the pascal_gguf tests."""

import struct

import numpy as np

from vllm.model_executor.layers.quantization.pascal_gguf.quants import FORMATS

_PLAIN = {"F32": 0, "F16": 1, "BF16": 30}


def write_gguf(path, meta: dict, tensors: dict) -> str:
    """Writes ``tensors`` (name -> (qtype, shape, raw bytes)) with ``meta`` to ``path``."""

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(v):
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<Iq", 11, v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        et, fmt = (6, "<f") if isinstance(v[0], float) else (11, "<q")
        return struct.pack("<IIQ", 9, et, len(v)) + b"".join(
            struct.pack(fmt, x) for x in v
        )

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    head += b"".join(s(k) + val(v) for k, v in meta.items())
    data, off = [], 0
    for name, (qtype, shape, raw) in tensors.items():
        gid = _PLAIN[qtype] if qtype in _PLAIN else FORMATS[qtype].ggml_type
        head += s(name) + struct.pack("<I", len(shape))
        head += b"".join(struct.pack("<Q", d) for d in reversed(shape))
        head += struct.pack("<IQ", gid, off)
        pad = (-len(raw)) % 32
        data.append(raw + b"\0" * pad)
        off += len(raw) + pad
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"".join(data))
    return str(path)


def random_blocks(rng, qtype: str, n_blocks: int) -> np.ndarray:
    """Random, valid blocks of ``qtype`` (finite block scale), uint8 [n_blocks, type_size]."""
    fmt = FORMATS[qtype]
    raw = rng.integers(0, 256, (n_blocks, fmt.type_size), dtype=np.uint8)
    d = (rng.uniform(0.001, 0.02, n_blocks)).astype(np.float16)
    at = 208 if qtype == "Q6_K" else 0
    raw[:, at : at + 2] = np.frombuffer(d.tobytes(), np.uint8).reshape(n_blocks, 2)
    if qtype in (
        "Q4_1",
        "Q5_1",
        "Q4_K",
        "Q5_K",
    ):  # second fp16 field: m / dmin (signed for m)
        lo = -0.02 if qtype in ("Q4_1", "Q5_1") else 0.0005
        m = rng.uniform(lo, 0.02, n_blocks).astype(np.float16)
        raw[:, 2:4] = np.frombuffer(m.tobytes(), np.uint8).reshape(n_blocks, 2)
    return raw


def quant_tensor(rng, qtype: str, shape):
    """(qtype, shape, bytes) with random content."""
    n = int(np.prod(shape))
    if qtype == "F32":
        return qtype, shape, rng.standard_normal(n).astype(np.float32).tobytes()
    if qtype == "BF16":
        x = rng.standard_normal(n).astype(np.float32)
        return qtype, shape, (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    return (
        qtype,
        shape,
        random_blocks(rng, qtype, n // FORMATS[qtype].block_size).tobytes(),
    )


# Tiny ERNIE 5.5 shaped checkpoint: 3 layers (dense HCA, MoE HCA, MoE MLA-DSA).
E, H, LATENT, HEADS, QK_NOPE, V_DIM = 8, 256, 256, 2, 192, 64


def ernie_meta(**over) -> dict:
    a = "ernie5_5."
    meta = {
        "general.architecture": "ernie5_5",
        a + "block_count": 3,
        a + "leading_dense_block_count": 1,
        a + "attention.compress_ratios": [128, 128, 0],
        a + "expert_count": E,
        a + "activation.situ_beta": 4.0,
        a + "activation.situ_linear_beta": 25.0,
        a + "logit_multimax": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    }
    meta.update({a + k: v for k, v in over.items()})
    return meta


def ernie_tensors(rng, gate_q="IQ3_XXS", up_q="IQ3_XXS", down_q="IQ4_XS") -> dict:
    from vllm.model_executor.layers.quantization.pascal_gguf import arch_ernie5_5 as A

    t = {}
    special = {
        "ffn_gate_inp.weight": ("F32", (2 * E, 32)),
        "attn_k_b.weight": ("Q8_0", (HEADS, 64, QK_NOPE)),
        "attn_v_b.weight": ("Q8_0", (HEADS, V_DIM, 64)),
    }
    for layer, kind in enumerate(("hca", "hca", "dsa")):
        table = {
            **A._COMMON,
            **(A._HCA if kind == "hca" else A._DSA),
            **(A._MOE if layer >= 1 else A._DENSE_FFN),
        }
        for suffix, (_, op) in table.items():
            if op == "scale3":
                q, shape = "F32", (3,)
            elif op == "t":
                q, shape = "F32", (6, 40)
            elif suffix in special:
                q, shape = special[suffix]
            else:
                q, shape = "Q8_0", (4, 64)
            t[f"blk.{layer}.{suffix}"] = quant_tensor(rng, q, shape)
        if layer >= 1:
            for part, q in (("gate", gate_q), ("up", up_q), ("down", down_q)):
                t[f"blk.{layer}.ffn_{part}_exps.weight"] = quant_tensor(
                    rng, q, (E, LATENT, H)
                )
    for name, (_, op) in A._TOP.items():
        t[name] = quant_tensor(rng, "F32", (4, 40) if op == "t" else (4,))
    t["token_embd.weight"] = quant_tensor(rng, "Q8_0", (8, 64))
    t["output.weight"] = quant_tensor(rng, "Q8_0", (8, 64))
    return t
