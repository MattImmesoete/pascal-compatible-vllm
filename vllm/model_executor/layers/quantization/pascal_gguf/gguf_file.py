# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal read-only GGUF v3 reader (headers + memory-mapped tensor bytes).

Handles split checkpoints (``*-00001-of-0000N.gguf``). Tensor data is never
copied: :meth:`GgufTensor.raw` returns a read-only ``numpy`` view over the
mapping, so only pages that are actually touched become resident.
"""

import math
import mmap
import os
import struct
from dataclasses import dataclass, field

import numpy as np
import regex as re

from .quants import FORMATS_BY_GGML, tensor_bytes

_SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}  # fmt: skip
_F32, _F16, _BF16 = 0, 1, 30
_PLAIN_BYTES = {_F32: 4, _F16: 2, _BF16: 2}
_TYPE_NAMES = {_F32: "F32", _F16: "F16", _BF16: "BF16"}

# Header caps. Real checkpoints (Qwen4-35B-A3B, ERNIE 5.5 Flash, Qwen3.8-27B) peak
# at 1294 tensors, 72 keys, 11373-byte strings, 248320-element arrays and arrays
# nested 1 deep. Counts and lengths are also bounded by the bytes left in the file.
_MAX_TENSORS = 1 << 20
_MAX_KV = 1 << 20
_MAX_STRING = 64 << 20
_MAX_ARRAY = 1 << 28
_MAX_DEPTH = 8
_MAX_DIMS = 4  # GGML_MAX_DIMS
_MIN_TENSOR_INFO = 24  # empty name, 0 dims, type and offset
_MIN_KV = 13  # empty key, value type and one byte of value
_MIN_ITEM = {8: 8, 9: 12}  # string length / nested array header


class GgufFormatError(ValueError):
    """A malformed or hostile GGUF header (the message names the file and field)."""


@dataclass
class GgufTensor:
    """One tensor of a GGUF file.

    Attributes:
        name: GGUF tensor name.
        shape: Row-major (numpy) shape, i.e. the reverse of ggml's ``ne``.
        qtype: Format name (F32/F16/BF16 or a quantized type name).
        nbytes: Size of the stored data in bytes.
        file: Index of the owning shard in :attr:`GgufModel.files`.
        offset: Absolute byte offset of the data within the shard.

    """

    name: str
    shape: tuple[int, ...]
    qtype: str
    nbytes: int
    file: int
    offset: int
    _model: "GgufModel" = field(repr=False, default=None)  # type: ignore[assignment]

    @property
    def n_elements(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def raw(self) -> np.ndarray:
        """Returns a read-only uint8 view of the stored bytes (no copy)."""
        m = self._model._maps[self.file]
        return np.frombuffer(m, dtype=np.uint8, count=self.nbytes, offset=self.offset)

    def release_pages(self) -> None:
        """Drops this tensor's pages from the mapping and the page cache.

        Only whole pages inside the tensor are dropped; pages another process
        has mapped stay cached. The data is read from the file again if touched.
        """
        page = mmap.PAGESIZE
        start = (self.offset + page - 1) // page * page
        length = (self.offset + self.nbytes) // page * page - start
        if length <= 0:
            return
        self._model._maps[self.file].madvise(mmap.MADV_DONTNEED, start, length)
        fd = os.open(self._model.files[self.file], os.O_RDONLY)
        try:
            os.posix_fadvise(fd, start, length, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


class _Cursor:
    def __init__(self, buf, path: str = "<buffer>"):
        self.b, self.p, self.path = buf, 0, path

    def fail(self, what: str) -> GgufFormatError:
        if len(what) > 300:  # field names come from the file
            what = what[:150] + "..." + what[-150:]
        return GgufFormatError(f"{self.path}: {what} (header byte {self.p})")

    def remaining(self) -> int:
        return len(self.b) - self.p

    def count(self, what: str, n: int, cap: int, min_size: int, kind: str = "") -> int:
        """Checks a length/count field against ``cap`` and the bytes left."""
        if n > cap:
            raise self.fail(f"{what}{kind} {n} exceeds the cap {cap}")
        if n * min_size > self.remaining():
            raise self.fail(f"{what}{kind} {n} runs past the end of the file")
        return n

    def unpack(self, fmt, what: str = "field"):
        size = struct.calcsize(fmt)
        if size > self.remaining():
            raise self.fail(f"truncated file: {what} runs past the end")
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += size
        return v[0] if len(v) == 1 else v

    def string(self, what: str = "string"):
        n = self.count(what, self.unpack("<Q", what), _MAX_STRING, 1, " length")
        s = bytes(self.b[self.p : self.p + n]).decode("utf-8", "replace")
        self.p += n
        return s

    def value(self, t, what: str = "value", depth: int = 0):
        if t in _SCALAR:
            return self.unpack(_SCALAR[t], what)
        if t == 8:
            return self.string(what)
        if t == 9:
            if depth >= _MAX_DEPTH:
                raise self.fail(f"{what}: arrays nested deeper than {_MAX_DEPTH}")
            et = self.unpack("<I", what)
            if et in _SCALAR:
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
            else:
                sz = _MIN_ITEM.get(et, 1)
            n = self.count(
                what, self.unpack("<Q", what), _MAX_ARRAY, sz, " array length"
            )
            if et in _SCALAR:
                arr = np.frombuffer(
                    self.b, dtype=np.dtype(fmt), count=n, offset=self.p
                ).tolist()
                self.p += sz * n
                return arr
            return [self.value(et, what, depth + 1) for _ in range(n)]
        raise self.fail(f"{what}: unknown GGUF value type {t}")


def read_metadata_key(path: str, key: str):
    """One metadata value from a GGUF header, or None if the file does not carry it.

    Reads key/value pairs only until ``key`` is found, so it neither parses the tensor
    table nor touches other shards (``general.architecture`` is normally the first key).

    Raises:
        ValueError: If the file is not a version-3 GGUF.
        GgufFormatError: If the header is malformed (a ValueError).

    """
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if bytes(mm[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        c = _Cursor(mm, path)
        c.p = 4
        version = c.unpack("<I", "version")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        c.unpack("<Q", "tensor count")
        n_kv = c.count(
            "metadata key count", c.unpack("<Q", "key count"), _MAX_KV, _MIN_KV
        )
        for _ in range(n_kv):
            name = c.string("metadata key")
            value = c.value(c.unpack("<I", name), name)
            if name == key:
                return value
    return None


class GgufModel:
    """All shards of one GGUF checkpoint.

    Attributes:
        files: Shard paths in order.
        meta: Key/value metadata of the first shard (arrays kept as lists).
        tensors: Tensor name -> :class:`GgufTensor` across all shards.

    """

    def __init__(self, first_shard: str):
        self.files = self._shard_paths(first_shard)
        self._maps: list[mmap.mmap] = []
        self.meta: dict = {}
        self.tensors: dict[str, GgufTensor] = {}
        for i, path in enumerate(self.files):
            self._parse(i, path)

    @staticmethod
    def _shard_paths(first: str) -> list[str]:
        m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
        if not m:
            return [first]
        n = int(m.group(3))
        return [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]

    def _parse(self, idx: int, path: str) -> None:
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._maps.append(mm)
        c = _Cursor(mm, path)
        if bytes(mm[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        c.p = 4
        version = c.unpack("<I", "version")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        file_size = len(mm)
        n_tensors = c.unpack("<Q", "tensor count")
        n_kv = c.count(
            "metadata key count", c.unpack("<Q", "key count"), _MAX_KV, _MIN_KV
        )
        kv = {}
        for _ in range(n_kv):
            key = c.string("metadata key")
            kv[key] = c.value(c.unpack("<I", key), key)
        c.count("tensor count", n_tensors, _MAX_TENSORS, _MIN_TENSOR_INFO)
        if idx == 0:
            self.meta = kv
        align = kv.get("general.alignment", 32)
        if (
            not isinstance(align, int)
            or isinstance(align, bool)
            or align <= 0
            or align & (align - 1)
        ):
            raise GgufFormatError(
                f"{path}: general.alignment {align!r} is not a positive power of two"
            )
        infos = []
        for _ in range(n_tensors):
            name = c.string("tensor name")
            nd = c.unpack("<I", f"tensor {name} n_dims")
            if nd > _MAX_DIMS:
                raise c.fail(f"tensor {name}: {nd} dimensions (max {_MAX_DIMS})")
            ne = [c.unpack("<Q", f"tensor {name} dims") for _ in range(nd)]
            gt = c.unpack("<I", f"tensor {name} type")
            off = c.unpack("<Q", f"tensor {name} offset")
            infos.append((name, ne, gt, off))
        data_start = (c.p + align - 1) // align * align
        for name, ne, gt, off in infos:
            shape = tuple(reversed(ne))
            # Python ints: no int64 wrap. ggml dims are int64, so >= 2**63 is
            # negative there; no format stores fewer than 1 bit per element.
            n_el = math.prod(shape)
            if any(d >= 1 << 63 for d in ne) or n_el > 8 * file_size:
                raise GgufFormatError(
                    f"{path}: tensor {name}: dims {ne} are negative or exceed "
                    f"the file size"
                )
            if off % align:
                raise GgufFormatError(
                    f"{path}: tensor {name}: offset {off} is not a multiple of "
                    f"general.alignment {align}"
                )
            if gt in _PLAIN_BYTES:
                qname, nbytes = _TYPE_NAMES[gt], n_el * _PLAIN_BYTES[gt]
            elif gt in FORMATS_BY_GGML:
                qname = FORMATS_BY_GGML[gt].name
                nbytes = tensor_bytes(qname, n_el)
            else:
                qname, nbytes = f"GGML_TYPE_{gt}", 0
            if name in self.tensors:
                raise ValueError(f"duplicate tensor {name}")
            if data_start + off + nbytes > file_size:
                raise GgufFormatError(
                    f"{path}: tensor {name}: data [{data_start + off}, "
                    f"{data_start + off + nbytes}) runs past the end of the file "
                    f"({file_size} bytes)"
                )
            self.tensors[name] = GgufTensor(
                name, shape, qname, nbytes, idx, data_start + off, self
            )
        if data_start > os.path.getsize(path):
            raise ValueError(f"{path}: header overruns file")

    def __contains__(self, name: str) -> bool:
        return name in self.tensors
