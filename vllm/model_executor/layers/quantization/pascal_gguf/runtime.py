# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-wide state of the Pascal GGUF streaming path (one per checkpoint)."""

import os
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .arch import GgufArch, get_arch
from .expert_store import (
    SWIGLU,
    ExpertStore,
    StreamedExpertExecutor,
    apply_numpy_readonly_filter,
)
from .gguf_file import GgufModel
from .quants import FORMATS, dequantize

PLE_TENSOR = "per_layer_token_embd.weight"
_DTYPES = {"float32": torch.float32, "float16": torch.float16}


class PleTable:
    """Host-resident compact PLE n-gram table (IQ4_NL rows, gathered on demand)."""

    def __init__(self, model: GgufModel):
        t = model.tensors[PLE_TENSOR]
        rows, dim = t.shape
        fmt = FORMATS[t.qtype]
        if dim % fmt.block_size:
            raise ValueError(f"PLE row dim {dim} not a multiple of {fmt.block_size}")
        self.rows, self.dim, self.qtype = rows, dim, t.qtype
        self.row_bytes = dim // fmt.block_size * fmt.type_size
        self.raw = t.raw().reshape(rows, self.row_bytes)
        self.rows_read = 0
        self.diag_skip = os.environ.get("PASCAL_GGUF_DIAG_SKIP_PLE") == "1"

    def lookup(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Gathers and dequantizes rows.

        Args:
            ids: Integer ids of any shape, on any device.
            dtype: Output dtype.

        Returns:
            ``ids.shape + (dim,)`` on ``ids.device``.

        Raises:
            ValueError: If an id is outside the table.

        """
        if self.diag_skip:
            return torch.zeros(*ids.shape, self.dim, dtype=dtype, device=ids.device)
        flat = ids.detach().reshape(-1).to("cpu", torch.int64).numpy()
        if flat.size and (flat.min() < 0 or flat.max() >= self.rows):
            raise ValueError("PLE id out of range")
        uniq, inv = np.unique(flat, return_inverse=True)
        self.rows_read += uniq.size
        blocks = torch.from_numpy(
            np.ascontiguousarray(self.raw[uniq]).reshape(
                -1, FORMATS[self.qtype].type_size
            )
        ).to(ids.device)
        rows = dequantize(self.qtype, blocks, dtype).reshape(uniq.size, self.dim)
        inv_t = torch.from_numpy(inv.reshape(-1)).to(ids.device)
        return rows.index_select(0, inv_t).reshape(*ids.shape, self.dim)


@dataclass
class PascalGgufRuntime:
    """Opened checkpoint, expert backing store, PLE table and per-device executors."""

    path: str
    workspace_experts: int
    compute_dtype: torch.dtype
    expand_backend: str = "torch"
    cache_slots: int | tuple[int, ...] = 0
    model: GgufModel = field(init=False)
    arch: GgufArch = field(init=False)
    store: ExpertStore = field(init=False)
    ple: PleTable | None = field(init=False, default=None)
    layers_used: set = field(default_factory=set)

    def __post_init__(self) -> None:
        # The NumPy read-only-mmap warning filter is process-global: apply it
        # here, when a pascal_gguf checkpoint actually opens, rather than at
        # module import (finding F6).
        apply_numpy_readonly_filter()
        self.model = GgufModel(self.path)
        self.arch = get_arch(self.model)
        n_layer = self.arch.num_layers(self.model)
        layers, activation = (
            self.arch.expert_layers(self.model),
            self.arch.activation(self.model),
        )
        extra: dict[str, Any] = {}
        if layers != list(range(n_layer)):
            extra["layers"] = layers
        if activation != SWIGLU:
            extra["activation"] = activation
        self.store = ExpertStore(self.model, n_layer, **extra)
        if PLE_TENSOR in self.model.tensors:
            self.ple = PleTable(self.model)
        self._executors: dict[str, StreamedExpertExecutor] = {}

    def executor(self, device: torch.device) -> StreamedExpertExecutor:
        key = str(device)
        if key not in self._executors:
            self._executors[key] = StreamedExpertExecutor(
                self.store,
                device,
                self.workspace_experts,
                self.compute_dtype,
                self.expand_backend,
                slots_for_device(self.cache_slots, device),
                layers=sorted(self.layers_used) or None,
            )
        return self._executors[key]


def slots_for_device(slots: int | tuple[int, ...], device: torch.device) -> int:
    """The cache slot count of ``device`` (see ``quant_config.parse_cache_slots``).

    Raises:
        ValueError: A per-device list has no entry for the device.

    """
    if isinstance(slots, int):
        return slots
    index = torch.device(device).index or 0
    if index >= len(slots):
        raise ValueError(
            f"PASCAL_GGUF_CACHE_SLOTS lists {len(slots)} devices, none for cuda:{index}"
        )
    return slots[index]


_RUNTIMES: dict[tuple, PascalGgufRuntime] = {}
_LOCK = threading.Lock()


def get_runtime(
    path: str,
    workspace_experts: int = 8,
    compute_dtype: str = "float32",
    expand_backend: str = "torch",
    cache_slots: int | tuple[int, ...] = 0,
) -> PascalGgufRuntime:
    """Returns the shared runtime for ``path`` (created on first use)."""
    key = (path, workspace_experts, compute_dtype, expand_backend, cache_slots)
    with _LOCK:
        if key not in _RUNTIMES:
            # A Pascal checkpoint is ABOUT to be opened (finding F-5): second
            # line behind Worker.init_device. Raises PascalTritonError on an
            # sm_61 device whose Triton is not the known-good patched build.
            from vllm.utils.pascal_triton import ensure_patched_triton_on_pascal

            ensure_patched_triton_on_pascal()
            _RUNTIMES[key] = PascalGgufRuntime(
                path,
                workspace_experts,
                _DTYPES[compute_dtype],
                expand_backend,
                cache_slots,
            )
        return _RUNTIMES[key]
