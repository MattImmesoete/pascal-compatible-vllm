# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Malformed GGUF headers raise GgufFormatError (a ValueError) quickly (CPU)."""

import struct
import time

import numpy as np
import pytest

from tests.quantization.pascal_gguf.gguf_synth import write_gguf
from vllm.model_executor.layers.quantization.pascal_gguf.gguf_file import (
    GgufFormatError,
    GgufModel,
    read_metadata_key,
)

_U32, _I32, _STR, _ARR, _U64 = 4, 5, 8, 9, 10
_F32 = 0


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _info(name: str, ne, gtype: int = _F32, off: int = 0) -> bytes:
    return (
        _s(name)
        + struct.pack("<I", len(ne))
        + b"".join(struct.pack("<Q", d) for d in ne)
        + struct.pack("<IQ", gtype, off)
    )


def _gguf(kvs=(), infos=(), data=b"", n_kv=None, n_tensors=None, align=32) -> bytes:
    head = b"GGUF" + struct.pack(
        "<IQQ",
        3,
        len(infos) if n_tensors is None else n_tensors,
        len(kvs) if n_kv is None else n_kv,
    )
    head += b"".join(kvs) + b"".join(infos)
    head += b"\0" * ((-len(head)) % align)
    return head + data


def _f32_file(**kw) -> bytes:
    data = np.arange(8, dtype=np.float32).tobytes()
    return _gguf(
        [_kv("general.architecture", _STR, _s("synth"))],
        [_info("w", [4, 2])],
        data,
        **kw,
    )


def _write(tmp_path, blob: bytes) -> str:
    path = tmp_path / "m.gguf"
    path.write_bytes(blob)
    return str(path)


def _raises(path: str, match: str):
    t0 = time.perf_counter()
    with pytest.raises(GgufFormatError, match=match) as info:
        GgufModel(path)
    assert time.perf_counter() - t0 < 1.0
    assert isinstance(info.value, ValueError)
    assert path in str(info.value)


def test_valid_raw_file(tmp_path):
    m = GgufModel(_write(tmp_path, _f32_file()))
    t = m.tensors["w"]
    assert (t.shape, t.qtype, t.nbytes) == ((2, 4), "F32", 32)
    assert t.offset % 32 == 0
    assert np.array_equal(t.raw().view(np.float32), np.arange(8, dtype=np.float32))
    assert m.meta == {"general.architecture": "synth"}


def test_valid_synth_file(tmp_path):
    rng = np.random.default_rng(0)
    w = rng.standard_normal(64).astype(np.float32)
    meta = {"general.architecture": "x", "x.list": [1, 2, 3], "general.alignment": 32}
    path = write_gguf(tmp_path / "s.gguf", meta, {"a": ("F32", (8, 8), w.tobytes())})
    m = GgufModel(path)
    assert m.meta == meta
    assert m.tensors["a"].shape == (8, 8)
    assert np.array_equal(m.tensors["a"].raw().view(np.float32), w)
    assert read_metadata_key(path, "x.list") == [1, 2, 3]


@pytest.mark.parametrize(
    "ne",
    [
        [2**32, 2**32],  # np.prod wraps to 0
        [2**63 - 1, 2],  # np.prod wraps negative
        [2**63, 1],  # negative as ggml int64
        [2**40, 1],  # far more elements than the file could hold
    ],
)
def test_overflowing_dims(tmp_path, ne):
    blob = _gguf([], [_info("w", ne)], b"\0" * 64)
    _raises(_write(tmp_path, blob), "tensor w: dims")


def test_too_many_dims(tmp_path):
    blob = _gguf([], [_info("w", [1, 1, 1, 1, 1])], b"\0" * 32)
    _raises(_write(tmp_path, blob), "tensor w: 5 dimensions")


def test_tensor_data_past_eof(tmp_path):
    blob = _gguf([], [_info("w", [4, 2])], b"\0" * 16)  # needs 32 bytes
    _raises(_write(tmp_path, blob), "tensor w: data .* past the end")


def test_tensor_offset_past_eof(tmp_path):
    blob = _gguf([], [_info("w", [4, 2], off=1 << 40)], b"\0" * 32)
    _raises(_write(tmp_path, blob), "tensor w: data .* past the end")


def test_unaligned_offset(tmp_path):
    blob = _gguf([], [_info("w", [2], off=4)], b"\0" * 64)
    _raises(_write(tmp_path, blob), "tensor w: offset 4 is not a multiple")


@pytest.mark.parametrize(
    ("vtype", "payload"),
    [
        (_U32, struct.pack("<I", 0)),
        (_U32, struct.pack("<I", 3)),
        (_I32, struct.pack("<i", -32)),
        (_STR, _s("32")),
    ],
)
def test_bad_alignment(tmp_path, vtype, payload):
    blob = _gguf([_kv("general.alignment", vtype, payload)], [_info("w", [8])])
    blob += b"\0" * 64
    _raises(_write(tmp_path, blob), "general.alignment")


def test_huge_string_length(tmp_path):
    kv = _s("k") + struct.pack("<IQ", _STR, 1 << 62) + b"abc"
    _raises(_write(tmp_path, _gguf([kv])), "k length .* exceeds the cap")


def test_string_past_eof(tmp_path):
    kv = _s("k") + struct.pack("<IQ", _STR, 1000) + b"abc"
    _raises(_write(tmp_path, _gguf([kv])), "k length 1000 runs past the end")


@pytest.mark.parametrize("et", [_U64, _STR, _ARR])
def test_huge_array_count(tmp_path, et):
    kv = _s("k") + struct.pack("<IIQ", _ARR, et, 1 << 40)
    _raises(_write(tmp_path, _gguf([kv])), "k array length .* exceeds the cap")


@pytest.mark.parametrize("et", [_U64, _STR, _ARR])
def test_array_past_eof(tmp_path, et):
    kv = _s("k") + struct.pack("<IIQ", _ARR, et, 1 << 20)
    _raises(_write(tmp_path, _gguf([kv])), "k array length .* past the end")


def test_deep_nesting(tmp_path):
    payload = struct.pack("<IQ", _ARR, 1) * 1000 + struct.pack("<IQ", _U32, 0)
    kv = _s("k") + struct.pack("<I", _ARR) + payload
    _raises(_write(tmp_path, _gguf([kv])), "nested deeper than 8")


def test_huge_kv_and_tensor_counts(tmp_path):
    _raises(_write(tmp_path, _f32_file(n_kv=1 << 60)), "key count .* exceeds the cap")
    _raises(
        _write(tmp_path, _f32_file(n_tensors=1 << 60)),
        "tensor count .* exceeds the cap",
    )
    _raises(_write(tmp_path, _f32_file(n_tensors=1000)), "tensor count .* past the end")


@pytest.mark.parametrize("cut", [10, 20, 30, 50, 60, 80])
def test_truncated_header(tmp_path, cut):
    blob = _f32_file()
    _raises(_write(tmp_path, blob[:cut]), "past the end")


def test_read_metadata_key_rejects_huge_string(tmp_path):
    kv = _s("k") + struct.pack("<IQ", _STR, 1 << 62)
    path = _write(tmp_path, _gguf([kv]))
    with pytest.raises(GgufFormatError, match="exceeds the cap"):
        read_metadata_key(path, "other")
