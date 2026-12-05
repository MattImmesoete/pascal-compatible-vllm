# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal read-only GGUF v3 reader (headers + memory-mapped tensor bytes).

Handles split checkpoints (``*-00001-of-0000N.gguf``). Tensor data is never
copied: :meth:`GgufTensor.raw` returns a read-only ``numpy`` view over the
mapping, so only pages that are actually touched become resident.
"""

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
    def __init__(self, buf):
        self.b, self.p = buf, 0

    def unpack(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.unpack("<Q")
        s = bytes(self.b[self.p : self.p + n]).decode("utf-8", "replace")
        self.p += n
        return s

    def value(self, t):
        if t in _SCALAR:
            return self.unpack(_SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et = self.unpack("<I")
            n = self.unpack("<Q")
            if et in _SCALAR:
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
                arr = np.frombuffer(
                    self.b, dtype=np.dtype(fmt), count=n, offset=self.p
                ).tolist()
                self.p += sz * n
                return arr
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")


def read_metadata_key(path: str, key: str):
    """One metadata value from a GGUF header, or None if the file does not carry it.

    Reads key/value pairs only until ``key`` is found, so it neither parses the tensor
    table nor touches other shards (``general.architecture`` is normally the first key).

    Raises:
        ValueError: If the file is not a version-3 GGUF.

    """
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if bytes(mm[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        c = _Cursor(mm)
        c.p = 4
        version = c.unpack("<I")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        c.unpack("<Q")  # tensor count
        for _ in range(c.unpack("<Q")):
            name = c.string()
            value = c.value(c.unpack("<I"))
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
        c = _Cursor(mm)
        if bytes(mm[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        c.p = 4
        version = c.unpack("<I")
        if version != 3:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        n_tensors = c.unpack("<Q")
        n_kv = c.unpack("<Q")
        kv = {}
        for _ in range(n_kv):
            key = c.string()
            kv[key] = c.value(c.unpack("<I"))
        if idx == 0:
            self.meta = kv
        align = int(kv.get("general.alignment", 32))
        infos = []
        for _ in range(n_tensors):
            name = c.string()
            nd = c.unpack("<I")
            ne = [c.unpack("<Q") for _ in range(nd)]
            gt = c.unpack("<I")
            off = c.unpack("<Q")
            infos.append((name, ne, gt, off))
        data_start = (c.p + align - 1) // align * align
        for name, ne, gt, off in infos:
            shape = tuple(reversed(ne))
            n_el = int(np.prod(shape)) if shape else 1
            if gt in _PLAIN_BYTES:
                qname, nbytes = _TYPE_NAMES[gt], n_el * _PLAIN_BYTES[gt]
            elif gt in FORMATS_BY_GGML:
                qname = FORMATS_BY_GGML[gt].name
                nbytes = tensor_bytes(qname, n_el)
            else:
                qname, nbytes = f"GGML_TYPE_{gt}", 0
            if name in self.tensors:
                raise ValueError(f"duplicate tensor {name}")
            self.tensors[name] = GgufTensor(
                name, shape, qname, nbytes, idx, data_start + off, self
            )
        if data_start > os.path.getsize(path):
            raise ValueError(f"{path}: header overruns file")

    def __contains__(self, name: str) -> bool:
        return name in self.tensors
