# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact routed-expert backing store and bounded streamed executor.

The backing store keeps every routed expert in its on-disk GGUF block format
(memory-mapped, never copied; with ``PASCAL_GGUF_RESIDENCY=swap`` it is only
read at start-up and each expert then lives on the device or in pinned host
memory, see ``residency.py``). The executor takes the router's
``(topk_ids, topk_weights)`` and, for each layer call, stages only the selected
experts' compact bytes through a bounded pinned buffer, expands them on the
device into a fixed workspace and applies them. GPU memory used by the
executor is ``workspace_experts`` x one expert's expanded size, independent of
the number of experts in the model.
"""

import itertools
import json
import logging
import os
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import prefetch_hint, residency
from .expand_cuda import QTYPE_IDS as QTYPE_IDS_MV
from .gguf_file import GgufModel, GgufTensor
from .quants import FORMATS, dequantize

logger = logging.getLogger(__name__)


def _page_ranges(arrays: list[np.ndarray]) -> list[tuple[int, int]]:
    """Page-aligned ``[start, end)`` address ranges covering ``arrays``, sorted, with overlapping ranges merged.

    GGUF tensors are 32-byte aligned, so neighbouring tensors share pages; after rounding to whole pages those ranges
    overlap and are merged, so no page is in two ranges. Ranges that only touch stay apart (they may be different
    mappings)."""
    import mmap

    page = mmap.PAGESIZE
    spans = sorted(
        (
            a.ctypes.data // page * page,
            -(-(a.ctypes.data + a.nbytes) // page) * page,
        )
        for a in arrays
        if a.nbytes
    )
    merged: list[tuple[int, int]] = []
    for lo, hi in spans:
        if merged and lo < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _subtract_ranges(
    ranges: list[tuple[int, int]], taken: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The parts of ``ranges`` not covered by any range of ``taken`` (both lists of ``[start, end)``)."""
    out = []
    for lo, hi in ranges:
        for t_lo, t_hi in sorted(taken):
            if t_hi <= lo or t_lo >= hi:
                continue
            if t_lo > lo:
                out.append((lo, t_lo))
            lo = max(lo, t_hi)
            if lo >= hi:
                break
        if lo < hi:
            out.append((lo, hi))
    return out


def _register_mapped(matrices: list["ExpertMatrix"]) -> None:
    """Registers the pages of each ``m.raw`` (read-only views of checkpoint mappings) with the CUDA driver
    (PASCAL_GGUF_PIN_MMAP).

    Whole pages are registered, each page once (``_page_ranges``). A registration belongs to the GgufModel that owns
    the mapping: once per model (executors share it; pages an earlier call registered are skipped) and released when
    the model is collected, before its mapping closes. Keying it by address alone is unsafe: a later mapping can reuse
    the address, and a stale registration would DMA the old pages. If any registration fails, every range this call
    registered is unregistered again and RuntimeError is raised: nothing stays locked for a path that is not used.
    """
    import weakref

    by_owner: dict[int, tuple[Any, list[np.ndarray]]] = {}
    for m in matrices:
        owner = m.source._model if m.source is not None else None
        if owner is None:
            raise RuntimeError(
                "PASCAL_GGUF_PIN_MMAP needs expert matrices backed by a GgufModel mapping"
            )
        by_owner.setdefault(id(owner), (owner, []))[1].append(m.raw)
    cudart = torch.cuda.cudart()
    added: list[tuple[dict, tuple[int, int]]] = []
    try:
        for owner, arrays in by_owner.values():
            # (start, end) -> finalizer that unregisters it when the model is collected
            done = owner.__dict__.setdefault("_cuda_registered", {})
            for lo, hi in _subtract_ranges(_page_ranges(arrays), list(done)):
                # cudaHostRegisterPortable | cudaHostRegisterReadOnly: the mapping is read-only
                err = cudart.cudaHostRegister(lo, hi - lo, 1 | 8)
                if int(err) != 0:
                    cudart.cudaGetLastError()  # clear the error so later CUDA calls do not report it
                    raise RuntimeError(
                        f"cudaHostRegister failed ({err}) for {hi - lo} bytes at {lo:#x}"
                    )
                done[(lo, hi)] = weakref.finalize(owner, cudart.cudaHostUnregister, lo)
                added.append((done, (lo, hi)))
    except BaseException:
        for done, key in reversed(added):
            done.pop(key).detach()
            if int(cudart.cudaHostUnregister(key[0])) != 0:
                cudart.cudaGetLastError()
                logger.warning(
                    "pascal_gguf: cudaHostUnregister failed for %d bytes at %#x",
                    key[1] - key[0],
                    key[0],
                )
        raise


# Swap residency with async write-back: device slots of each layer kept free to receive promoted experts, and so the
# most experts one call can promote.
SWAP_SPARES = 8
DEFAULT_SWAP_PROFILE = str(
    Path(__file__).resolve().parent / "profiles" / "ernie5_5_routing_counts.json"
)
DEFAULT_KV_RESERVE_MIB = 1280  # about 40k tokens of ERNIE 5.5 KV (32 KB per token)
EXPLICIT_KV_HEADROOM_MIB = 3072  # no vLLM memory profiling with an explicit KV size: graphs of all decode batch sizes (~2 GiB per stage) and activations come out of this
AUTO_HEADROOM_MIB = 2048  # activations, graphs, allocator fragmentation and the context's own growth (calibrated on P40 + 3090)
F32_CACHE_MIB_PER_LAYER = (
    70  # fp32 copies of the compressor / kv_b weights per layer (cc < 8)
)
AUTO_SLOTS = -1  # PASCAL_GGUF_CACHE_SLOTS=auto: sized from the card's free memory (StreamedExpertExecutor._auto_slots)


# D3-9: device-path calls with at least this many tokens use the tiled kernel (prefill); bit-identical to mmvq_f32.
DEVICE_TILED_T = 256


def full_resident_nt(t: int) -> int:
    """Tokens per weight pass in the device path, from T only (the per-expert counts are on the device): any NT is
    exact (per-token accumulators); 1 for 1-2 tokens, 2 up to 32 (decode: most experts get 1-2 tokens), else 8."""
    return 1 if t <= 2 else 2 if t <= 32 else 8


HOST_MEMORY_MARGIN = (
    2 << 30
)  # left for the OS, the page cache and the other stages' own allocations


def _available_host_bytes() -> int | None:
    """``MemAvailable`` of this host (page cache included: it is reclaimed on demand), or None if unknown."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _check_host_memory(need: int, device: torch.device) -> None:
    """Refuses to start swap residency when the pinned host homes of this stage cannot fit in host RAM.

    Without it the failure is a bare allocation error from torch after minutes of reading the file. Each pipeline stage
    pins its own homes, so the whole model needs the sum over the stages (about 63 GiB for ERNIE 5.5 on 2x P40 + 3090).
    ``PASCAL_GGUF_SKIP_HOST_CHECK=1`` skips the check.
    """
    avail = _available_host_bytes()
    logger.info(
        "pascal_gguf swap residency on %s: pinning %.2f GiB of host RAM (%s available); reading the experts from disk "
        "takes several minutes on the first start",
        device,
        need / 2**30,
        "unknown" if avail is None else f"{avail / 2**30:.1f} GiB",
    )
    if avail is None or os.environ.get("PASCAL_GGUF_SKIP_HOST_CHECK") == "1":
        return
    if need + HOST_MEMORY_MARGIN > avail:
        raise RuntimeError(
            f"pascal_gguf swap residency needs {need / 2**30:.1f} GiB of pinned host RAM for {device} alone (every pipeline "
            f"stage pins its own share), but only {avail / 2**30:.1f} GiB is available. Free host memory, spread the model "
            "over more or larger GPUs so that more experts stay on the devices (PASCAL_GGUF_CACHE_SLOTS), or set "
            "PASCAL_GGUF_SKIP_HOST_CHECK=1 to try anyway."
        )


_KINDS = ("gate", "up", "down")
_NAMES = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}


def apply_numpy_readonly_filter() -> None:
    """Silences NumPy's "array is not writable" warning (finding F6).

    The backing-store views are read-only mmaps that are only ever read; the
    warning fired on every stage otherwise. Applied at runtime construction
    (``PascalGgufRuntime.__post_init__``, and in the executor for the direct
    CPU-test path) instead of at module import, so merely importing the
    quantization lookup no longer mutates process-global warning state.
    Idempotent: `filterwarnings` prepends, so repeats are harmless.
    """
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


@dataclass
class ExpertMatrix:
    """One fused ``[E, N, K]`` expert tensor in compact form.

    Attributes:
        qtype: GGUF format name.
        n: Output rows per expert.
        k: Reduction dim per expert.
        per_expert: Compact bytes per expert.
        raw: Read-only uint8 view ``[E, per_expert]`` over the mapping.

    """

    qtype: str
    n: int
    k: int
    per_expert: int
    raw: np.ndarray
    source: GgufTensor | None = None


@dataclass(frozen=True)
class ExpertActivation:
    """Gated activation between the fused gate/up projections and the down projection.

    Attributes:
        name: ``"silu"`` (SwiGLU) or ``"situ"`` (SiTU-GLU).
        beta: SiTU gate beta (unused for SwiGLU).
        linear_beta: SiTU up-projection soft clip; <= 0 passes ``up`` through.

    """

    name: str = "silu"
    beta: float = 0.0
    linear_beta: float = -1.0

    def __post_init__(self) -> None:
        if self.name not in ("silu", "situ"):
            raise ValueError(f"unsupported expert activation {self.name!r}")
        if self.name == "situ" and not self.beta > 0:
            raise ValueError(f"situ needs beta > 0, got {self.beta}")

    def kernel_args(self) -> tuple:
        """Trailing ``(act, beta, linear_beta)`` of a fused gate/up kernel call; empty for SwiGLU (the default)."""
        return (
            ()
            if self.name == "silu"
            else (1, float(self.beta), float(self.linear_beta))
        )

    def require_swiglu(self, what: str) -> None:
        if self.name != "silu":
            raise NotImplementedError(
                f"{what} implements SwiGLU only, not {self.name!r}"
            )

    def apply(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Torch reference of the gated activation (same formula as ``vllm`` ``SituAndMul`` for SiTU)."""
        if self.name == "silu":
            return torch.nn.functional.silu(gate) * up
        gate = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta > 0:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return gate * up


SWIGLU = ExpertActivation()


@dataclass
class LayerExperts:
    """Gate/up/down matrices of one layer plus byte offsets in a staged expert."""

    gate: ExpertMatrix
    up: ExpertMatrix
    down: ExpertMatrix
    act: ExpertActivation = SWIGLU
    offsets: tuple[int, int, int] = field(init=False)
    expert_bytes: int = field(init=False)

    def __post_init__(self) -> None:
        sizes = [m.per_expert for m in (self.gate, self.up, self.down)]
        self.offsets = (0, sizes[0], sizes[0] + sizes[1])
        self.expert_bytes = sum(sizes)

    @property
    def num_experts(self) -> int:
        return self.gate.raw.shape[0]

    @property
    def hidden(self) -> int:
        return self.gate.k

    @property
    def inter(self) -> int:
        return self.gate.n


def _matrix(t: GgufTensor) -> ExpertMatrix:
    if len(t.shape) != 3:
        raise ValueError(f"{t.name}: expected [E, N, K], got {t.shape}")
    e, n, k = t.shape
    fmt = FORMATS.get(t.qtype)
    if fmt is None or fmt.plain_dtype is not None:
        raise ValueError(f"{t.name}: unsupported expert format {t.qtype}")
    if k % fmt.block_size:
        raise ValueError(f"{t.name}: K={k} not a multiple of {fmt.block_size}")
    per = t.nbytes // e
    if per * e != t.nbytes or per != n * (k // fmt.block_size) * fmt.type_size:
        raise ValueError(f"{t.name}: byte size does not match [E,N,K]")
    return ExpertMatrix(t.qtype, n, k, per, t.raw().reshape(e, per), t)


class ExpertStore:
    """Per-layer compact expert tensors of one GGUF checkpoint.

    Args:
        model: Opened GGUF.
        num_layers: Decoder layers of the model.
        layers: Layers that have routed experts (default: all of them; some architectures start with dense layers).
        activation: Gated activation of the expert FFNs.

    """

    def __init__(
        self,
        model: GgufModel,
        num_layers: int,
        layers: list[int] | None = None,
        activation: ExpertActivation = SWIGLU,
    ):
        self.layers: dict[int, LayerExperts] = {}
        for layer in range(num_layers) if layers is None else layers:
            mats = [
                _matrix(model.tensors[f"blk.{layer}.{_NAMES[kind]}.weight"])
                for kind in _KINDS
            ]
            self.layers[layer] = LayerExperts(mats[0], mats[1], mats[2], act=activation)

    def compact_bytes(self) -> int:
        return sum(le.expert_bytes * le.num_experts for le in self.layers.values())


@dataclass
class ExecStats:
    """Cumulative executor accounting (reset with :meth:`reset`)."""

    calls: int = 0
    experts_staged: int = 0
    skipped_ids: int = 0
    cuda_expand_launches: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_evictions: int = 0
    cache_h2d_bytes: int = 0
    cache_bypassed_calls: int = 0
    diag_skipped_calls: int = 0
    bypass_d2d_experts: int = 0
    bypass_streamed_experts: int = 0
    prefill_calls: int = 0
    gemm_experts: int = 0
    gemm_launches: int = 0
    mmvq_prefill_experts: int = 0
    overlap_chunks: int = 0
    fused_calls: int = 0
    fused_bypass_calls: int = 0
    bypass_inplace_experts: int = 0
    swap_promotions: int = 0
    pf_calls: int = 0  # prefetches issued
    pf_issued: int = 0  # experts copied ahead
    pf_used: int = 0  # of those, computed from the prefetch buffer
    pf_bytes: int = 0
    attr: dict = field(default_factory=dict)
    tok_hist: np.ndarray = field(default_factory=lambda: np.zeros(258, np.int64))
    uniq_log: list = field(default_factory=list)
    layer_calls: dict = field(default_factory=dict)
    bytes_staged: int = 0
    stage_s: float = 0.0
    decode_s: float = 0.0
    compute_s: float = 0.0
    peak_workspace_bytes: int = 0

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


def check_mmvq_layout(store: "ExpertStore", layers: list[int]) -> None:
    """The fused MMVQ gate/up call decodes both matrices with the gate's format and row length, and the activations of
    the down call are the gate's rows: refuse any layer where that does not hold (it would compute wrong values).

    Raises:
        ValueError: On the first inconsistent layer.

    """
    for lyr in layers:
        le = store.layers[lyr]
        g, u, d = le.gate, le.up, le.down
        if (g.qtype, g.n, g.k, g.per_expert) != (u.qtype, u.n, u.k, u.per_expert):
            raise ValueError(
                f"layer {lyr}: expert gate ({g.qtype} {g.n}x{g.k}) and up ({u.qtype} {u.n}x{u.k}) differ; "
                "expand_backend=mmvq requires the same format and shape"
            )
        if (d.n, d.k) != (g.k, g.n):
            raise ValueError(
                f"layer {lyr}: expert down shape {d.n}x{d.k} does not match gate {g.n}x{g.k}"
            )


class StreamedExpertExecutor:
    """Runs routed experts from compact storage inside a fixed workspace.

    Args:
        store: Backing store.
        device: Execution device.
        workspace_experts: Experts expanded at once (bounds GPU temporaries).
        compute_dtype: dtype of the expanded weights and expert matmuls.

    """

    def __init__(
        self,
        store: ExpertStore,
        device: torch.device,
        workspace_experts: int = 8,
        compute_dtype: torch.dtype = torch.float32,
        expand_backend: str = "torch",
        cache_slots: int = 0,
        layers: list[int] | None = None,
    ):
        if workspace_experts < 1:
            raise ValueError("workspace_experts must be >= 1")
        if expand_backend not in ("torch", "cuda", "mmvq"):
            raise ValueError(
                f"expand_backend must be torch|cuda|mmvq, got {expand_backend!r}"
            )
        apply_numpy_readonly_filter()
        self.expand_backend = expand_backend
        self.layers = sorted(layers) if layers is not None else sorted(store.layers)
        if int(cache_slots) == AUTO_SLOTS:
            cache_slots = self._auto_slots(store, device)
        self.cache_slots = int(cache_slots)
        self._layer_set = set(self.layers)
        # fine-grained staging attribution (perf_counter only, no extra syncs) and host-copy mode
        self.attr = os.environ.get("PASCAL_GGUF_STAGE_ATTR") == "1"
        self.copy_mode = os.environ.get("PASCAL_GGUF_COPY_MODE", "numpy")
        if self.copy_mode not in ("numpy", "torch"):
            raise ValueError(
                f"PASCAL_GGUF_COPY_MODE must be numpy|torch, got {self.copy_mode!r}"
            )
        self._h2d_events: list = []
        # Per-chunk phase timing (diagnostic, opt-in with PASCAL_GGUF_PHASE_TIMING=1): it synchronizes the whole device
        # after every expert chunk. A device-wide sync also waits for other streams (e.g. the PP sampled-token
        # broadcast), which serialized PP stages; D3-2 measured 1.3-1.7x higher PP=3 throughput with it off.
        self.phase_timing = os.environ.get("PASCAL_GGUF_PHASE_TIMING", "0") == "1"
        # DIAGNOSTIC ONLY (non-expert attribution): returns zeros, output is meaningless; counted in stats
        self.skip_experts = os.environ.get("PASCAL_GGUF_DIAG_SKIP_EXPERTS") == "1"
        if self.cache_slots and expand_backend not in ("cuda", "mmvq"):
            raise ValueError(
                "expert cache requires expand_backend=cuda|mmvq (slot-indexed kernels)"
            )
        if self.cache_slots and self.cache_slots < workspace_experts:
            raise ValueError("cache_slots must be >= workspace_experts")
        self._legacy_dispatch = (
            False  # test hook: A2 regroups tokens from topk_ids (pre-R1 behaviour)
        )
        # A2 activation precision: q8 = int8 activations + DP4A (A2), f32 = fp32 activations + FMA (A3, no activation quantization)
        self.act_prec = os.environ.get("PASCAL_GGUF_A2_PREC", "q8")
        if self.act_prec not in ("q8", "f32"):
            raise ValueError(
                f"PASCAL_GGUF_A2_PREC must be q8|f32, got {self.act_prec!r}"
            )
        # opt-in prefill path (tiled grouped GEMM + call-level buffers + combine kernel); decode and small calls keep the validated A3 path
        self._prefill_kernel = os.environ.get("PASCAL_GGUF_PREFILL_KERNEL", "")
        if self._prefill_kernel not in ("", "mmvq", "gemm"):
            raise ValueError(
                f"PASCAL_GGUF_PREFILL_KERNEL must be '', mmvq or gemm, got {self._prefill_kernel!r}"
            )
        self._prefill_min_tokens = int(
            os.environ.get("PASCAL_GGUF_PREFILL_MIN_TOKENS", "32")
        )
        self._prefill_gemm_min_m = int(
            os.environ.get("PASCAL_GGUF_PREFILL_GEMM_MIN_M", "8")
        )
        self._prefill_tm32_min_m = int(
            os.environ.get("PASCAL_GGUF_PREFILL_TM32_MIN_M", "0")
        )
        # copy/compute overlap for streamed prefill chunks: H2D on a copy stream into alternating device buffers (opt-in, needs the prefill backend)
        self._prefill_combine = os.environ.get("PASCAL_GGUF_PREFILL_COMBINE", "fused")
        if self._prefill_combine not in ("fused", "legacy"):
            raise ValueError(
                f"PASCAL_GGUF_PREFILL_COMBINE must be fused or legacy, got {self._prefill_combine!r}"
            )
        # opt-in batch-invariant combine: per-(token, slot) results land in a call-level [T, k, H] buffer reduced over slots in
        # fixed order once per call, so a token's MoE output does not depend on the other tokens' routing (chunk grouping)
        self._slot_combine = os.environ.get("PASCAL_GGUF_MOE_SLOT_COMBINE") == "1"
        # D3-4 Fix 1: with slot combine, a call whose experts all fit the cache runs in one pass (one H2D, two MMVQ
        # launches, the slot-combine kernel) instead of per-`workspace_experts` chunks; bit-identical to the chunked
        # path. PASCAL_GGUF_MOE_FUSED=0 restores the chunked loop.
        self._fused = os.environ.get("PASCAL_GGUF_MOE_FUSED", "1") != "0"
        # D3-4 Fix 3: cache-bypass calls (prefill) in one pass, resident experts read in place, no device syncs;
        # bit-identical to the chunked bypass loop. PASCAL_GGUF_MOE_FUSED_BYPASS=0 restores the loop.
        self._fused_bypass = (
            self._fused and os.environ.get("PASCAL_GGUF_MOE_FUSED_BYPASS", "1") != "0"
        )
        self._prefill_overlap = os.environ.get("PASCAL_GGUF_PREFILL_OVERLAP") == "1"
        if self._prefill_overlap and not self._prefill_kernel:
            raise ValueError(
                "PASCAL_GGUF_PREFILL_OVERLAP requires PASCAL_GGUF_PREFILL_KERNEL"
            )
        self._copy_stream: Any = None
        self._dev_raw2 = None
        # Swap residency: stage missed experts on a copy stream into two device buffers so that the copy of one chunk
        # overlaps the kernels of the previous chunk and of the resident experts (PASCAL_GGUF_SWAP_OVERLAP=0 disables).
        self._swap_overlap = os.environ.get("PASCAL_GGUF_SWAP_OVERLAP", "1") != "0"
        # A one-token call has few misses and little to overlap them with: the stream hand-offs cost more than they save
        # (1-request decode 7.6 -> 6.6 tok/s), while prefill chunks and batched decode gain.
        self._swap_overlap_min_t = int(
            os.environ.get("PASCAL_GGUF_SWAP_OVERLAP_MIN_T", "2")
        )
        self._k_events: list[Any] = [None, None]
        if self._prefill_kernel and (
            expand_backend != "mmvq" or self.act_prec != "f32"
        ):
            raise ValueError(
                "PASCAL_GGUF_PREFILL_KERNEL requires expand_backend=mmvq and PASCAL_GGUF_A2_PREC=f32"
            )
        if self._slot_combine and (
            expand_backend != "mmvq" or self._prefill_kernel == "gemm"
        ):
            # gemm: the per-expert GEMM-vs-MMVQ choice follows token counts (other tokens' routing), so no combine order can
            # make a token's output independent of its partners there
            raise ValueError(
                "PASCAL_GGUF_MOE_SLOT_COMBINE requires expand_backend=mmvq and is refused with PASCAL_GGUF_PREFILL_KERNEL=gemm"
            )
        self._mmvq: Any = None
        if expand_backend == "mmvq":
            if compute_dtype != torch.float32:
                raise ValueError("expand_backend=mmvq requires compute_dtype=float32")
            from . import mmvq_cuda

            self._mmvq = (mmvq_cuda, mmvq_cuda.load())
        if expand_backend in ("cuda", "mmvq"):
            from . import expand_cuda

            if torch.device(device).type != "cuda":
                raise ValueError("expand_backend=cuda requires a CUDA device")
            ok = (
                expand_cuda.supported
                if expand_backend == "cuda"
                else expand_cuda.QTYPE_IDS.__contains__
            )
            bad = {
                m.qtype
                for le in store.layers.values()
                for m in (le.gate, le.up, le.down)
                if not ok(m.qtype)
            }
            if bad:
                raise NotImplementedError(
                    f"expand_backend={expand_backend} does not support formats {sorted(bad)}"
                )
        if expand_backend == "mmvq":
            check_mmvq_layout(store, self.layers)
            used = [store.layers[lyr] for lyr in self.layers]
            if self.act_prec == "q8":
                for le in used:
                    le.act.require_swiglu("PASCAL_GGUF_A2_PREC=q8")
                no_int8 = {
                    m.qtype for le in used for m in (le.gate, le.down)
                } - expand_cuda.INT8_ACT_QTYPES
                if no_int8:
                    raise NotImplementedError(
                        f"PASCAL_GGUF_A2_PREC=q8 does not support {sorted(no_int8)}"
                    )
            if self._prefill_kernel == "gemm":
                for le in used:
                    le.act.require_swiglu("PASCAL_GGUF_PREFILL_KERNEL=gemm")
                    late = {
                        m.qtype for m in (le.gate, le.down)
                    } - expand_cuda.EXPAND_QTYPES
                    if late:
                        raise NotImplementedError(
                            f"PASCAL_GGUF_PREFILL_KERNEL=gemm does not support {sorted(late)}"
                        )
        self.store = store
        self.device = torch.device(device)
        self.c = workspace_experts
        self.compute_dtype = compute_dtype
        self.stats = ExecStats()
        self.trace: list | None = (
            [] if os.environ.get("PASCAL_GGUF_TRACE_IDS") else None
        )
        tx = os.environ.get(
            "PASCAL_GGUF_TRACE_X"
        )  # comma list of layers: capture real expert inputs
        self.trace_x_layers = {int(v) for v in tx.split(",")} if tx else set()
        self.trace_x: dict[int, tuple] = {}
        first = store.layers[self.layers[0]]
        self._max_expert_bytes = max(
            store.layers[lyr].expert_bytes for lyr in self.layers
        )
        self._cuda = self.device.type == "cuda"
        # PASCAL_GGUF_PIN_MMAP (set further down)
        self._pinned_src: dict[int, list[torch.Tensor]] | None = None
        n_stage = 2
        self._stage = [
            torch.empty(self.c * self._max_expert_bytes, dtype=torch.uint8).pin_memory()
            if self._cuda
            else torch.empty(self.c * self._max_expert_bytes, dtype=torch.uint8)
            for _ in range(n_stage)
        ]
        self._events: list[Any] = [None] * n_stage
        self._dev_raw = torch.empty(
            self.c * self._max_expert_bytes, dtype=torch.uint8, device=self.device
        )
        h, i = first.hidden, first.inter
        wc = (
            1 if expand_backend == "mmvq" else self.c
        )  # mmvq computes from compact bytes: no workspace
        self._w13 = torch.empty(wc, 2 * i, h, dtype=compute_dtype, device=self.device)
        self._w2 = torch.empty(wc, h, i, dtype=compute_dtype, device=self.device)
        self._shape = (h, i)
        self.workspace_bytes = (
            self._dev_raw.numel()
            + (self._w13.numel() + self._w2.numel()) * self._w13.element_size()
        )
        self._pools: dict[int, torch.Tensor] = {}
        self._maps: dict[int, OrderedDict[int, int]] = {}
        self._free: dict[int, list[int]] = {}
        self.cache_bytes = 0
        # D3-5: every expert resident (slot e = expert e) and the MoE call dispatched on the device (no host
        # round-trip, capturable into the decode CUDA graph). Default whenever the slots hold every expert (Qwen4 PP=2,
        # 2026-12-04: the per-layer routing read and two stream syncs cost ~11 ms per decode step); "1" requires it,
        # "0" keeps the host-dispatched path.
        fr_env = os.environ.get("PASCAL_GGUF_FULL_RESIDENT")
        need = max(store.layers[lyr].num_experts for lyr in self.layers)
        fr_ok = (
            self.cache_slots >= need
            and expand_backend == "mmvq"
            and self.act_prec == "f32"
        )
        self.full_resident = fr_env == "1" or (
            fr_env is None
            and fr_ok
            and self._cuda
            and os.environ.get("PASCAL_GGUF_STATIC_RESIDENT") != "1"
            and os.environ.get("PASCAL_GGUF_RESIDENCY", "host_backed") == "host_backed"
        )
        if self.full_resident and not fr_ok:
            raise ValueError(
                f"PASCAL_GGUF_FULL_RESIDENT=1 needs PASCAL_GGUF_CACHE_SLOTS >= {need} (got {self.cache_slots}), "
                "expand_backend=mmvq and PASCAL_GGUF_A2_PREC=f32"
            )
        # D3-9 (opt-in): static residency. PASCAL_GGUF_CACHE_SLOTS experts per layer stay resident (the most used ones
        # from PASCAL_GGUF_STATIC_RESIDENT_PROFILE, else the lowest ids); the rest live in pinned host memory and a
        # device kernel copies the ones a call routes to into shared staging slots (zero-copy reads over PCIe). The MoE
        # call needs no host round-trip (device dispatch, as full residency) and is recorded in the decode CUDA graph.
        self.static_resident = os.environ.get("PASCAL_GGUF_STATIC_RESIDENT") == "1"
        if self.static_resident and self.full_resident:
            raise ValueError(
                "PASCAL_GGUF_STATIC_RESIDENT=1 and PASCAL_GGUF_FULL_RESIDENT=1 are exclusive"
            )
        # "host_backed" (default): the host keeps every expert (the mapped file) and the device caches copies.
        # "swap": each expert has one home, a device slot or a pinned host slot, and moves between them.
        self.residency = os.environ.get("PASCAL_GGUF_RESIDENCY", "host_backed")
        if self.residency not in ("host_backed", "swap"):
            raise ValueError(
                f"PASCAL_GGUF_RESIDENCY must be host_backed or swap, got {self.residency!r}"
            )
        self._swap = self.residency == "swap"
        self._pf_k = 0  # experts prefetched per layer call (swap residency, PASCAL_GGUF_SWAP_PREFETCH)
        if self._swap:
            self._check_swap(store)
        if self.static_resident:
            e_max = max(store.layers[lyr].num_experts for lyr in self.layers)
            if (
                not 0 < self.cache_slots < e_max
                or expand_backend != "mmvq"
                or self.act_prec != "f32"
                or not self._cuda
            ):
                raise ValueError(
                    f"PASCAL_GGUF_STATIC_RESIDENT=1 needs 0 < PASCAL_GGUF_CACHE_SLOTS < {e_max} (got "
                    f"{self.cache_slots}; use PASCAL_GGUF_FULL_RESIDENT=1 to hold every expert), expand_backend=mmvq, "
                    "PASCAL_GGUF_A2_PREC=f32 and a CUDA device"
                )
            self._setup_static()
        elif self._swap:
            self._setup_swap()
        elif self.cache_slots:
            for layer in self.layers:
                le = store.layers[layer]
                self._pools[layer] = torch.empty(
                    self.cache_slots * le.expert_bytes,
                    dtype=torch.uint8,
                    device=self.device,
                )
                self._maps[layer] = OrderedDict()
                self._free[layer] = list(range(self.cache_slots - 1, -1, -1))
                self.cache_bytes += self._pools[layer].numel()
        # Cache fills straight from the mapped checkpoint: the expert tensors' pages are registered with the driver
        # (read-only, so no copy and no second home: the page cache stays the only host copy), and a miss is one DMA
        # per matrix instead of a CPU copy into the pinned stage plus a DMA (~25 us per expert matrix on the host).
        # Opt-in (operator 2026-12-04: hosts may have less RAM than the checkpoint's expert bytes; registration locks
        # them). Qwen4 1x P40: c=8 decode +37%. Registration pins the expert pages already in the page cache (no second
        # host copy); if the driver refuses, the staged path is kept.
        pin = os.environ.get("PASCAL_GGUF_PIN_MMAP") == "1"
        if (
            pin
            and self._cuda
            and self.cache_slots
            and not (self.full_resident or self.static_resident or self._swap)
        ):
            self._pin_mapped_experts(store)
        if self.full_resident:
            self._preload_all()
        elif (
            os.environ.get("PASCAL_GGUF_CACHE_PRELOAD") == "1"
            and self.cache_slots
            and not (self.static_resident or self._swap)
        ):
            self._preload_lowest()

    def _pin_mapped_experts(self, store: ExpertStore) -> None:
        import warnings

        t0, total, src = time.perf_counter(), 0, {}
        try:
            _register_mapped(
                [
                    m
                    for layer in self.layers
                    for m in (
                        store.layers[layer].gate,
                        store.layers[layer].up,
                        store.layers[layer].down,
                    )
                ]
            )
        except RuntimeError as exc:
            # everything this call registered has been unregistered again; log the text only (a kept traceback
            # would keep the model, and with it the registrations of earlier calls, alive)
            logger.warning(
                "pascal_gguf: direct cache fills off (%s); expert misses use the pinned stage",
                str(exc),
            )
            return
        for layer in self.layers:
            le = store.layers[layer]
            views = []
            for m in (le.gate, le.up, le.down):
                a = m.raw
                with warnings.catch_warnings():
                    # read-only mapping: only ever a copy source
                    warnings.simplefilter("ignore")
                    views.append(torch.from_numpy(a))
                total += a.nbytes
            src[id(le)] = views
        self._pinned_src = src
        logger.info(
            "pascal_gguf: %.2f GiB of mapped expert weights registered for direct cache fills in %.1f s",
            total / 2**30,
            time.perf_counter() - t0,
        )

    def _auto_slots(self, store: ExpertStore, device: torch.device) -> int:
        """Expert slots per layer that fit the card: what is free now, less the KV cache, the activation/graph/fragmentation
        headroom and the staging buffers. The whole budget goes to the experts, so a card with more memory (or fewer layers)
        holds more of them. ``PASCAL_GGUF_KV_RESERVE_MIB`` / ``PASCAL_GGUF_HEADROOM_MIB`` override the two reserves."""
        mib = 1 << 20
        free, total = torch.cuda.mem_get_info(device)
        kv, util = None, 0.92
        try:
            from vllm.config import get_current_vllm_config

            cc = get_current_vllm_config().cache_config
            kv, util = cc.kv_cache_memory_bytes, cc.gpu_memory_utilization
        except Exception:
            pass
        if os.environ.get("PASCAL_GGUF_KV_RESERVE_MIB"):
            kv = int(os.environ["PASCAL_GGUF_KV_RESERVE_MIB"]) * mib
        explicit_kv = bool(
            kv
        )  # an explicit KV size is taken whole, outside the utilization fraction
        kv = kv if kv else DEFAULT_KV_RESERVE_MIB * mib
        headroom = (
            int(
                os.environ.get(
                    "PASCAL_GGUF_HEADROOM_MIB",
                    EXPLICIT_KV_HEADROOM_MIB if explicit_kv else AUTO_HEADROOM_MIB,
                )
            )
            * mib
        )
        per_slot = sum(store.layers[lyr].expert_bytes for lyr in self.layers)
        staging = 2 * 8 * max(store.layers[lyr].expert_bytes for lyr in self.layers)
        used = total - free
        # Without an explicit KV size vLLM budgets util*total for everything it measures (weights, activation peak, graph
        # estimate, KV), so the headroom comes off that too: a run at util 0.92 with the headroom only on free memory left
        # stage 0 with -0.71 GiB for the KV cache.
        # The fp32 weight caches (PASCAL_F32_WEIGHT_CACHE, built lazily after this runs) take about 70 MiB per layer on
        # cards below compute capability 8.0; vLLM's KV sizing sees them, this estimate does not, so add them here.
        f32_cache = 0
        if os.environ.get("PASCAL_F32_WEIGHT_CACHE", "auto") == "1" or (
            os.environ.get("PASCAL_F32_WEIGHT_CACHE", "auto") == "auto"
            and torch.cuda.get_device_capability(device)[0] < 8
        ):
            f32_cache = F32_CACHE_MIB_PER_LAYER * mib * len(self.layers)
        cap = (
            free - headroom
            if explicit_kv
            else min(free, int(total * util) - used) - headroom - f32_cache
        )
        budget = cap - kv - staging
        e_max = max(store.layers[lyr].num_experts for lyr in self.layers)
        e_min = min(store.layers[lyr].num_experts for lyr in self.layers)
        fit = max(0, budget // per_slot)
        # Spare slots (SWAP_SPARES) exist only in swap residency with async write-back. host_backed needs at most one
        # slot per expert: a card that holds every expert takes exactly e_max (full residency fills slots 0..E-1 and
        # never uses more). Swap needs fewer slots than experts (each expert has one home, see _check_swap): when
        # every expert fits, keep the swap the operator asked for and cap below e_min, so one expert per layer lives
        # in a pinned host home (host_backed, the default, would hold them all on the device instead).
        swap = os.environ.get("PASCAL_GGUF_RESIDENCY", "host_backed") == "swap"
        n_spare = (
            SWAP_SPARES
            if swap and os.environ.get("PASCAL_GGUF_SWAP_WRITEBACK", "async") == "async"
            else 0
        )
        slots = min(fit, e_min - 1 if swap else e_max)
        # PASCAL_GGUF_PARTIAL_SLOTS: when not every expert fits, take at most this many (the rest of the budget stays
        # with the KV cache). A card that holds every expert still takes them all (full residency).
        partial = os.environ.get("PASCAL_GGUF_PARTIAL_SLOTS")
        if partial and fit < e_max:
            slots = min(slots, int(partial))
        logger.info(
            "pascal_gguf auto slots on %s: %d per layer (%d layers; free %.2f of %.2f GiB, kv reserve %.2f, "
            "headroom %.2f, staging %.2f -> budget %.2f GiB)",
            device,
            slots,
            len(self.layers),
            free / 2**30,
            total / 2**30,
            kv / 2**30,
            headroom / 2**30,
            staging / 2**30,
            budget / 2**30,
        )
        if swap and fit >= e_min:
            logger.info(
                "pascal_gguf auto slots on %s: every expert fits; PASCAL_GGUF_RESIDENCY=swap keeps %d of %d per layer "
                "on the device (host_backed would hold all of them)",
                device,
                slots - n_spare,
                e_min,
            )
        # host_backed works with any slot count; swap also needs its spare slots (async write-back) plus one home
        if slots <= n_spare:
            raise ValueError(
                f"PASCAL_GGUF_CACHE_SLOTS=auto: only {slots} slots fit on {device}"
                + (
                    f" (PASCAL_GGUF_RESIDENCY=swap needs more than its {n_spare} spare slots)"
                    if n_spare
                    else ""
                )
                + "; free memory is too small"
            )
        return int(slots)

    def _check_swap(self, store: ExpertStore) -> None:
        # "async" (default): a promoted expert is loaded into a spare device slot and its victim written back on a copy
        # stream, behind the compute. "sync": the victim is written back first, in the call's stream (no spare slots).
        self.swap_writeback = os.environ.get("PASCAL_GGUF_SWAP_WRITEBACK", "async")
        if self.swap_writeback not in ("sync", "async"):
            raise ValueError(
                f"PASCAL_GGUF_SWAP_WRITEBACK must be sync or async, got {self.swap_writeback!r}"
            )
        e_min = min(store.layers[lyr].num_experts for lyr in self.layers)
        needs = {
            f"0 < PASCAL_GGUF_CACHE_SLOTS < {e_min}": 0 < self.cache_slots < e_min,
            "expand_backend=mmvq": self.expand_backend == "mmvq",
            "PASCAL_GGUF_A2_PREC=f32": self.act_prec == "f32",
            "PASCAL_GGUF_MOE_SLOT_COMBINE=1": self._slot_combine,
            "PASCAL_GGUF_MOE_FUSED and _FUSED_BYPASS not 0": self._fused_bypass,
            "no PASCAL_GGUF_PREFILL_KERNEL": not self._prefill_kernel,
            "no full or static residency": not (
                self.full_resident or self.static_resident
            ),
            f"PASCAL_GGUF_CACHE_SLOTS > the {SWAP_SPARES} spare slots of async write-back": self.swap_writeback
            == "sync"
            or self.cache_slots > SWAP_SPARES,
        }
        missing = [what for what, ok in needs.items() if not ok]
        if missing:
            raise ValueError(
                f"PASCAL_GGUF_RESIDENCY=swap needs: {'; '.join(missing)} (slots: {self.cache_slots})"
            )
        self._pf_k = prefetch_hint.budget()
        policy = os.environ.get("PASCAL_GGUF_SWAP_POLICY", "heat")
        if policy not in residency.POLICIES:
            raise ValueError(
                f"PASCAL_GGUF_SWAP_POLICY must be one of {sorted(residency.POLICIES)}, got {policy!r}"
            )
        self.swap_policy = policy

    def _setup_swap(self) -> None:
        """Fills the device slots and the pinned host homes from the file, then drops the experts' file pages.

        The initial device residents are the most used experts of PASCAL_GGUF_SWAP_PROFILE (the format of the static
        residency profile), else the lowest ids.
        """
        t0 = time.perf_counter()
        path = os.environ.get("PASCAL_GGUF_SWAP_PROFILE")
        if path:
            with open(path) as f:
                counts = json.load(f)["counts"]
        else:
            counts = {}
        self._homes: dict[int, residency.HostHomes] = {}
        self._policy: dict = {}
        self._swap_stream: Any = None
        self._swap_failed = False
        n_spare = SWAP_SPARES if self.swap_writeback == "async" else 0
        self._spares: dict[int, list[int]] = {}
        self._written_back: dict = {}  # layer -> event of its last write-back on the copy stream
        self._writeback_stream = (
            torch.cuda.Stream(self.device) if n_spare and self._cuda else None
        )
        host_bytes = 0
        self._pf_entry: dict[
            int, tuple
        ] = {}  # layer -> (parity, {expert: row}, event) of its pending prefetch
        self._pf_flip = 0
        self._pf_stream: Any = None
        self._pf_raw: Any = None
        if self._swap_overlap and self._cuda and self._dev_raw2 is None:
            self._dev_raw2 = torch.empty_like(
                self._dev_raw
            )  # second staging buffer, allocated before the slots fill the card
        if self._pf_k and self._cuda:
            # two buffers, so that the prefetch for the next layer never overwrites what this layer reads
            self._pf_raw = torch.empty(
                2
                * self._pf_k
                * max(self.store.layers[lyr].expert_bytes for lyr in self.layers),
                dtype=torch.uint8,
                device=self.device,
            )
            self._pf_stream = torch.cuda.Stream(self.device)
        if self._cuda:
            _check_host_memory(
                sum(
                    (
                        self.store.layers[lyr].num_experts
                        - (self.cache_slots - n_spare)
                        + 1
                    )
                    * self.store.layers[lyr].expert_bytes
                    for lyr in self.layers
                ),
                self.device,
            )
        for layer in self.layers:
            le = self.store.layers[layer]
            # of the layer's device slots, `n_spare` stay free for async write-back; the rest are expert homes
            e_n, eb, r = le.num_experts, le.expert_bytes, self.cache_slots - n_spare
            c = counts.get(str(layer))
            if c is not None and len(c) != e_n and path == DEFAULT_SWAP_PROFILE:
                c = None  # the packaged profile is a seed for the ERNIE 5.5 expert count only
            if c is not None and len(c) != e_n:
                raise ValueError(
                    f"swap profile: layer {layer} has {len(c)} counts, expected {e_n}"
                )
            order = (
                sorted(range(e_n), key=lambda e: (-c[e], e))
                if c is not None
                else list(range(e_n))
            )
            res, hosted = order[:r], sorted(order[r:])
            self._pools[layer] = torch.empty(
                self.cache_slots * eb, dtype=torch.uint8, device=self.device
            )
            self._spares[layer] = list(range(r, self.cache_slots))
            # least used first: the order the LRU policy evicts in before it has seen traffic
            self._maps[layer] = OrderedDict((res[i], i) for i in reversed(range(r)))
            self._free[layer] = []
            self.cache_bytes += self._pools[layer].numel()
            self._load_misses(le, self._pools[layer], list(zip(res, range(r))))
            homes = residency.HostHomes(hosted, eb, pin=self._cuda)
            dst = homes.buffer.numpy()
            for e, i in homes.slot.items():
                self._copy_expert(dst, i * eb, le, e)
            self._homes[layer] = homes
            host_bytes += homes.buffer.numel()
            self._policy[layer] = residency.POLICIES[self.swap_policy](e_n, r, c)
            for m in (le.gate, le.up, le.down):
                if m.source is not None:
                    m.source.release_pages()
        if self._cuda:
            torch.cuda.synchronize(self.device)
        self.stats = ExecStats()
        logger.info(
            "pascal_gguf swap residency (%s, %s write-back): %d layers x %d device experts + %d spare slots "
            "(%.2f GiB), %.2f GiB pinned host homes (profile: %s), prefetch %d experts (%.2f GiB), set up in %.1f s",
            self.swap_policy,
            self.swap_writeback,
            len(self.layers),
            self.cache_slots - n_spare,
            n_spare,
            self.cache_bytes / 2**30,
            host_bytes / 2**30,
            path or "none: lowest ids",
            self._pf_k,
            (self._pf_raw.numel() if self._pf_raw is not None else 0) / 2**30,
            time.perf_counter() - t0,
        )

    def _take_prefetch(self, layer: int) -> tuple | None:
        """Removes every pending prefetch entry and returns the one issued for ``layer`` (or None).

        Called at the start of each swap-residency call, whether or not it routes any expert. An entry is issued by
        the previous layer's call for the next one, so at this point an entry for any other layer was never consumed
        by the call it was meant for; its buffer half may since have been refilled with another layer's experts, so it
        is dropped instead of being read later. Each popped entry's copy is waited for on the current stream: it read
        that layer's homes, and no later exchange may overwrite them before it finishes.
        """
        if not self._pf_entry:
            return None
        entries, self._pf_entry = self._pf_entry, {}
        if self._cuda:
            stream = torch.cuda.current_stream(self.device)
            for entry in entries.values():
                stream.wait_event(entry[2])
        return entries.get(layer)

    def _run_swap(self, layer, le, xc, w, uniq, order, bounds, k, t, pf=None):
        """One call under swap residency: move experts as the policy asks, then compute with the device-homed ones read
        in place and the rest staged from their host homes. ``pf`` is this layer's finished prefetch
        (``_take_prefetch``), if any."""
        if self._swap_failed:
            raise RuntimeError(
                "swap residency: an earlier expert exchange failed; the expert homes are unknown"
            )
        st = self.stats
        resident, homes, pool = (
            self._maps[layer],
            self._homes[layer],
            self._pools[layer],
        )
        stream = torch.cuda.current_stream(self.device) if self._cuda else None
        if self._swap_stream is not None and self._swap_stream[0] != stream:
            stream.wait_event(  # type: ignore[union-attr]
                self._swap_stream[1]
            )  # copies and kernels of a call are ordered by their stream only
        hits = sum(e in resident for e in uniq)
        st.cache_hits += hits
        st.cache_misses += len(uniq) - hits
        t0 = time.perf_counter()
        try:
            plan = self._policy[layer].plan(resident, uniq)
            if self.swap_writeback == "async":
                self._exchange_deferred(layer, plan)
            else:
                for expert, victim in plan:
                    residency.swap(pool, resident, homes, expert, victim)
                    self._count_promotions(le, 1)
        except BaseException:
            self._swap_failed = True
            raise
        self._a("lookup_s", t0)
        if all(e in resident for e in uniq):
            mod, ext = self._mmvq
            w32 = w if w.is_contiguous() else w.contiguous()
            out = mod.resident_call(
                ext,
                le,
                pool,
                xc.contiguous(),
                order,
                bounds,
                k,
                t,
                [resident[e] for e in uniq],
                w32,
                prec=self.act_prec,
            )
            st.experts_staged += len(uniq)
            st.fused_calls += 1
        else:
            out = self._run_bypass_fused(
                layer, le, xc, w, uniq, order, bounds, k, t, pf
            )
        if self._cuda:
            event = torch.cuda.Event()
            event.record(stream)
            self._swap_stream = (stream, event)
        return out

    def _issue_prefetch(self, layer: int, hint: np.ndarray, rows: np.ndarray) -> None:
        """Copies the hinted experts of ``layer`` that are not device-resident from their pinned homes into the prefetch
        buffer, on its own stream, while the previous layer computes. ``hint`` is ``[T, WIDTH]``, best first; the
        candidates are taken rank by rank across the real tokens' ``rows``, at most ``PASCAL_GGUF_SWAP_PREFETCH``."""
        resident, homes = self._maps[layer], self._homes[layer]
        picked: dict[int, int] = {}
        for e in hint[rows].T.reshape(-1).tolist():
            if e >= 0 and e not in picked and e not in resident and e in homes.slot:
                picked[e] = len(picked)
                if len(picked) == self._pf_k:
                    break
        if not picked:
            return
        eb, parity = self.store.layers[layer].expert_bytes, self._pf_flip
        self._pf_flip ^= 1
        # No wait on the main stream: run() has read this call's routing back, so everything enqueued before it (the
        # last exchange of this layer's homes, the last reader of this buffer) has finished. Only the asynchronous
        # write-back, which runs on its own stream, can still be writing the homes.
        side = self._pf_stream
        previous = self._written_back.get(layer)
        if previous is not None:
            side.wait_event(previous)
        with torch.cuda.stream(side):
            for e, j in picked.items():
                base = (parity * self._pf_k + j) * eb
                self._pf_raw[base : base + eb].copy_(
                    homes.row(homes.slot[e]), non_blocking=True
                )
            done = torch.cuda.Event()
            done.record(side)
        self._pf_entry[layer] = (parity, picked, done)
        st = self.stats
        st.pf_calls += 1
        st.pf_issued += len(picked)
        st.pf_bytes += len(picked) * eb
        if st.pf_calls % 500 == 0:
            logger.info(
                "pascal_gguf prefetch: %d calls, %d experts copied ahead, %d computed from the buffer (%.0f%%)",
                st.pf_calls,
                st.pf_issued,
                st.pf_used,
                100.0 * st.pf_used / st.pf_issued,
            )

    def _count_promotions(self, le: LayerExperts, n: int) -> None:
        self.stats.swap_promotions += n
        self.stats.cache_evictions += n
        self.stats.cache_h2d_bytes += n * le.expert_bytes

    def _exchange_deferred(self, layer: int, plan) -> None:
        """Loads up to ``SWAP_SPARES`` promoted experts into the layer's spare slots and writes their victims back on
        the copy stream, which the call's kernels do not wait for. Ordering: this call first waits for the layer's
        previous write-back (its device slots are the spares, its host slots hold those victims); the new write-back
        starts after this stream's loads, which read the host slots it overwrites, and after every earlier kernel that
        read the victims' slots."""
        main = torch.cuda.current_stream(self.device) if self._cuda else None
        previous = self._written_back.pop(layer, None)
        if previous is not None:
            main.wait_event(previous)  # type: ignore[union-attr]
        spares, resident, homes, pool = (
            self._spares[layer],
            self._maps[layer],
            self._homes[layer],
            self._pools[layer],
        )
        pending: list[Any] = []
        # one spare per promotion: the victims' slots are not free again before the write-back has run
        for expert, victim in itertools.islice(plan, len(spares)):
            pending.append(
                residency.promote(
                    pool, resident, homes, expert, victim, spares[len(pending)]
                )
            )
        if not pending:
            return
        spares[:] = spares[len(pending) :] + [device_slot for device_slot, _ in pending]
        if main is None:
            residency.write_back(pool, homes, pending)
        else:
            loaded = torch.cuda.Event()
            loaded.record(main)
            side = self._writeback_stream
            with torch.cuda.stream(side):
                side.wait_event(loaded)  # type: ignore[union-attr]
                residency.write_back(pool, homes, pending)
                done = torch.cuda.Event()
                done.record(side)
            self._written_back[layer] = done
        self._count_promotions(self.store.layers[layer], len(pending))

    def _preload_lowest(self) -> None:
        """Fills every slot at start-up (experts 0..slots-1 of each layer); the LRU takes over from there. A call that
        bypasses the cache (prefill) reads resident experts in place, so an empty cache makes it stream everything."""
        t0 = time.perf_counter()
        for layer in self.layers:
            le = self.store.layers[layer]
            experts = list(range(min(self.cache_slots, le.num_experts)))
            self._ensure_resident(layer, le, experts)
        if self._cuda:
            torch.cuda.synchronize(self.device)
        self.stats = ExecStats()
        logger.info(
            "pascal_gguf cache preload: %d layers x %d experts (%.2f GiB) in %.1f s",
            len(self.layers),
            min(self.cache_slots, self.store.layers[self.layers[0]].num_experts),
            self.cache_bytes / 2**30,
            time.perf_counter() - t0,
        )

    def _preload_all(self) -> None:
        """Full residency: expert e of every layer goes to slot e (identity map); the LRU never runs."""
        t0 = time.perf_counter()
        for layer in self.layers:
            le = self.store.layers[layer]
            m, free = self._maps[layer], self._free[layer]
            misses = list(zip(range(le.num_experts), range(le.num_experts)))
            for e, slot in misses:
                m[e] = slot
            free[:] = [s_ for s_ in free if s_ >= le.num_experts]
            self._load_misses(le, self._pools[layer], misses)
        if self._cuda:
            torch.cuda.synchronize(self.device)
        logger.info(
            "pascal_gguf full residency: %d layers x all experts preloaded (%.2f GiB) in %.1f s",
            len(self.layers),
            self.cache_bytes / 2**30,
            time.perf_counter() - t0,
        )

    def _setup_static(self) -> None:
        """Static residency layout (D3-9). One device arena per stage: [staging | pool(layer) ...]. Staging holds
        S = max(E - R) experts and is shared by the stage's layers (their MoE calls run one after another on one
        stream; nothing in this package overlaps two MoE calls of one stage - dual-batch overlap / micro-batch threads
        would break this assumption). Each pool starts at a multiple of its expert size, so staging slot m of a layer is the integer slot
        index -(pool offset / eb) + m relative to the pool view. Host rows (non-resident experts) are one pinned
        buffer, read by the device through its mapped pointer."""
        t0 = time.perf_counter()
        r = self.cache_slots
        prof_path = os.environ.get("PASCAL_GGUF_STATIC_RESIDENT_PROFILE")
        counts = json.loads(Path(prof_path).read_text())["counts"] if prof_path else {}
        sel: dict[int, tuple[list[int], list[int]]] = {}
        for layer in self.layers:
            e_n = self.store.layers[layer].num_experts
            c = counts.get(str(layer))
            if c is not None and len(c) != e_n:
                raise ValueError(
                    f"static residency profile: layer {layer} has {len(c)} counts, expected {e_n}"
                )
            order = (
                sorted(range(e_n), key=lambda e: (-c[e], e))
                if c is not None
                else list(range(e_n))
            )
            sel[layer] = (sorted(order[:r]), sorted(order[r:]))
        s_max = max(len(nonres) for _, nonres in sel.values())
        max_eb = max(self.store.layers[lyr].expert_bytes for lyr in self.layers)
        cur, offs = s_max * max_eb, {}
        for layer in self.layers:
            eb = self.store.layers[layer].expert_bytes
            offs[layer] = -(-cur // eb) * eb
            cur = offs[layer] + r * eb
        self._arena = torch.empty(cur, dtype=torch.uint8, device=self.device)
        h_off, hcur = {}, 0
        for layer in self.layers:
            h_off[layer] = hcur
            hcur += (
                -(-len(sel[layer][1]) * self.store.layers[layer].expert_bytes // 256)
                * 256
            )
        _, ext = self._mmvq
        self._host = ext.host_alloc_mapped(
            max(hcur, 256)
        )  # exact size (no power-of-two rounding), mapped
        hnp = self._host.numpy()
        hbase = int(ext.host_device_ptr(self._host))
        self._slot_of, self._staging0, self._host_dptr, self._static_sel = (
            {},
            {},
            {},
            sel,
        )
        self._n_staging = s_max
        for layer in self.layers:
            le = self.store.layers[layer]
            eb = le.expert_bytes
            res, nonres = sel[layer]
            self._pools[layer] = self._arena[offs[layer] : offs[layer] + r * eb]
            self._staging0[layer] = -(offs[layer] // eb)
            slot_of = np.empty(le.num_experts, dtype=np.int32)
            for i, e in enumerate(res):
                slot_of[e] = i
            for k, e in enumerate(nonres):
                slot_of[e] = -1 - k
                self._copy_expert(hnp, h_off[layer] + k * eb, le, e)
            self._slot_of[layer] = torch.from_numpy(slot_of).to(self.device)
            self._host_dptr[layer] = hbase + h_off[layer]
            self._maps[layer] = OrderedDict((e, i) for i, e in enumerate(res))
            self._free[layer] = []
            self._load_misses(le, self._pools[layer], list(zip(res, range(len(res)))))
        self._static_counters = torch.zeros(2, dtype=torch.int64, device=self.device)
        torch.cuda.synchronize(self.device)
        self.cache_bytes = self._arena.numel()
        logger.info(
            "pascal_gguf static residency: %d layers x %d resident experts, %d staging slots (device %.2f GiB), "
            "%.2f GiB host rows (profile: %s), set up in %.1f s",
            len(self.layers),
            r,
            s_max,
            self._arena.numel() / 2**30,
            hcur / 2**30,
            prof_path or "none: lowest ids",
            time.perf_counter() - t0,
        )

    def static_counters(self) -> dict:
        """Device counters of static residency (one sync): misses filled from host and unique routed experts."""
        if not self.static_resident:
            return {}
        m, u = (int(v) for v in self._static_counters.cpu())
        return dict(misses=m, unique_routed=u)

    def _device_expert(
        self,
        ext,
        pool,
        qt,
        eb,
        off_a,
        off_b,
        fused,
        x,
        nrows,
        tok,
        starts,
        y,
        grid,
        t,
        slots,
        *act,
    ):
        """Kernel choice of the device path from T only (per-expert counts are on the device; each count <= T). All
        choices are bit-identical (D3-7 unit gates)."""
        from . import mmvq_cuda as MV

        if t >= DEVICE_TILED_T and MV.tiled_min() is not None:
            ext.mmvq_f32_tiled(
                pool,
                qt,
                eb,
                off_a,
                off_b,
                fused,
                x,
                nrows,
                tok,
                starts,
                y,
                grid,
                slots,
                *act,
            )
        elif t <= 4 and MV.smallt_ok(x.device):
            ext.mmvq_f32_smallt(
                pool,
                qt,
                eb,
                off_a,
                off_b,
                fused,
                x,
                nrows,
                tok,
                starts,
                y,
                grid,
                MV.nt_for(t),
                slots,
                *act,
            )
        else:
            ext.mmvq_f32(
                pool,
                qt,
                eb,
                off_a,
                off_b,
                fused,
                x,
                nrows,
                tok,
                starts,
                y,
                grid,
                full_resident_nt(t),
                slots,
                *act,
            )

    def run_device(
        self,
        layer: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Full-residency MoE call entirely on the device (D3-5): dispatch kernel, the MMVQ kernels over the routed
        experts (slot = expert id), the slot-combine kernel. No host reads or syncs, sizes depend only on T, so it can
        be captured in a CUDA graph. Per (token, expert) pair and in the combine it computes exactly what the host path
        computes, so outputs are bit-identical to it. Ids outside [0, E) are unrouted; no host-side id/finite checks."""
        from . import mmvq_cuda as MV

        if not (self.full_resident or self.static_resident):
            raise RuntimeError(
                "run_device requires PASCAL_GGUF_FULL_RESIDENT=1 or PASCAL_GGUF_STATIC_RESIDENT=1"
            )
        le = self.store.layers[layer]
        t, h = x.shape
        _, ext = self._mmvq
        ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        uniq, starts, tok, pos = ext.moe_dispatch(ids, le.num_experts)
        n_pairs = max(t * ids.shape[1], 1)
        dev = x.device
        i_ = le.inter
        act = torch.empty(n_pairs, i_, dtype=torch.float32, device=dev)
        y = torch.empty(n_pairs, h, dtype=torch.float32, device=dev)
        ident = torch.arange(n_pairs, dtype=torch.int32, device=dev)
        xf = x.to(torch.float32).contiguous()
        grid = MV._grid(dev)
        eb, (o0, o1, o2) = le.expert_bytes, le.offsets
        pool = self._pools[layer]
        if self.static_resident:
            slots = ext.moe_static_slots(
                pool,
                eb,
                uniq,
                starts,
                self._slot_of[layer],
                self._host_dptr[layer],
                self._staging0[layer],
                self._n_staging,
                16,
                self._static_counters,
            )
        else:
            slots = uniq  # full residency: slot e = expert e
        self._device_expert(
            ext,
            pool,
            QTYPE_IDS_MV[le.gate.qtype],
            eb,
            o0,
            o1,
            True,
            xf,
            i_,
            tok,
            starts,
            act,
            grid,
            t,
            slots,
            *le.act.kernel_args(),
        )
        self._device_expert(
            ext,
            pool,
            QTYPE_IDS_MV[le.down.qtype],
            eb,
            o2,
            o2,
            False,
            act,
            h,
            ident,
            starts,
            y,
            grid,
            t,
            slots,
        )
        w32 = topk_weights.to(torch.float32).contiguous()
        out = torch.empty(t, h, dtype=torch.float32, device=dev)
        MV.load_combine().moe_combine_slot_f32(y, pos, w32, out)
        return out.to(x.dtype)

    def _a(self, key: str, t0: float) -> None:
        if self.attr:
            a = self.stats.attr
            a[key] = a.get(key, 0.0) + (time.perf_counter() - t0)

    def _copy_expert(
        self, dst: np.ndarray, base: int, le: LayerExperts, e: int
    ) -> None:
        for m, off in zip((le.gate, le.up, le.down), le.offsets):
            if self.copy_mode == "torch":
                torch.from_numpy(dst[base + off : base + off + m.per_expert]).copy_(
                    torch.from_numpy(np.asarray(m.raw[e]))
                )
            else:
                dst[base + off : base + off + m.per_expert] = m.raw[e]

    def _stage_chunk(
        self, le: LayerExperts, experts: list[int], buf: int, layer: int | None = None
    ) -> int:
        """Makes ``experts`` available in ``_dev_raw`` (compact bytes, executor layout); returns how many were streamed from the host.

        Experts already resident in the layer's cache are copied device-to-device from their slot (the cache is neither read-modified nor
        reordered); the rest go host -> pinned stage -> device, one copy per contiguous run. The bytes in ``_dev_raw`` are identical either way.
        """
        if self._swap:
            return self._stage_from_homes(le, experts, layer)  # type: ignore[arg-type]
        t0 = time.perf_counter()
        ev = self._events[buf]
        if ev is not None:
            ev.synchronize()
        self._a("evwait_s", t0)
        resident = self._maps[layer] if (layer is not None and self.cache_slots) else {}
        eb = le.expert_bytes
        dst = self._stage[buf].numpy()
        t1 = time.perf_counter()
        streamed = [j for j, e in enumerate(experts) if e not in resident]
        for j in streamed:
            self._copy_expert(dst, j * eb, le, experts[j])
        self._a("memcpy_s", t1)
        t2 = time.perf_counter()
        k = 0
        while k < len(streamed):
            r = k
            while r + 1 < len(streamed) and streamed[r + 1] == streamed[r] + 1:
                r += 1
            lo, hi = streamed[k] * eb, (streamed[r] + 1) * eb
            self._dev_raw[lo:hi].copy_(self._stage[buf][lo:hi], non_blocking=self._cuda)
            k = r + 1
        if resident:
            pool = self._pools[layer]  # type: ignore[index]
            for j, e in enumerate(experts):
                if e in resident:
                    s_ = resident[e]
                    self._dev_raw[j * eb : (j + 1) * eb].copy_(
                        pool[s_ * eb : (s_ + 1) * eb]
                    )
        self._a("h2d_enq_s", t2)
        if self._cuda:
            ev = torch.cuda.Event()
            ev.record()
            self._events[buf] = ev
        return len(streamed)

    def _stage_from_homes(
        self,
        le: LayerExperts,
        experts: list[int],
        layer: int,
        dst: torch.Tensor | None = None,
    ) -> int:
        """Swap residency's staging: host-homed experts go straight from their pinned homes to ``_dev_raw`` (no host
        copy, nothing for the host to wait on: only stream-ordered device copies ever touch the homes)."""
        t0 = time.perf_counter()
        eb, homes = le.expert_bytes, self._homes[layer]
        dst = self._dev_raw if dst is None else dst
        for j, e in enumerate(experts):
            dst[j * eb : (j + 1) * eb].copy_(
                homes.row(homes.slot[e]), non_blocking=self._cuda
            )
        self._a("h2d_enq_s", t0)
        return len(experts)

    def _stage_chunk_overlap(
        self, le: LayerExperts, experts: list[int], buf: int, layer: int | None
    ) -> tuple[torch.Tensor, int]:
        """Streamed-prefill staging on the copy stream: host copy into the pinned stage buffer (CPU), H2D (and resident D2D) into device buffer ``buf`` on the
        copy stream after the kernels that last read it, then the main stream waits for the copy. Returns (device buffer, streamed count).
        Hazards: the pinned buffer is reused only after its H2D event; a device buffer only after the kernel event that last read it."""
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(self.device)
            self._dev_raw2 = torch.empty_like(self._dev_raw)
        t0 = time.perf_counter()
        ev = self._events[buf]
        if ev is not None:
            ev.synchronize()
        self._a("evwait_s", t0)
        resident = self._maps[layer] if (layer is not None and self.cache_slots) else {}
        eb = le.expert_bytes
        dst = self._stage[buf].numpy()
        t1 = time.perf_counter()
        streamed = [j for j, e in enumerate(experts) if e not in resident]
        for j in streamed:
            self._copy_expert(dst, j * eb, le, experts[j])
        self._a("memcpy_s", t1)
        t2 = time.perf_counter()
        devbuf = self._dev_raw if buf == 0 else self._dev_raw2
        cs = self._copy_stream
        if resident:  # resident experts are read from the cache pool, which the main stream may still be writing
            m_ev = torch.cuda.Event()
            m_ev.record()
            cs.wait_event(m_ev)
        with torch.cuda.stream(cs):
            if self._k_events[buf] is not None:
                cs.wait_event(self._k_events[buf])
            k = 0
            while k < len(streamed):
                r = k
                while r + 1 < len(streamed) and streamed[r + 1] == streamed[r] + 1:
                    r += 1
                lo, hi = streamed[k] * eb, (streamed[r] + 1) * eb
                devbuf[lo:hi].copy_(self._stage[buf][lo:hi], non_blocking=True)  # type: ignore[index]
                k = r + 1
            if resident:
                pool = self._pools[layer]  # type: ignore[index]
                for j, e in enumerate(experts):
                    if e in resident:
                        s_ = resident[e]
                        devbuf[j * eb : (j + 1) * eb].copy_(  # type: ignore[index]
                            pool[s_ * eb : (s_ + 1) * eb]
                        )
            h_ev = torch.cuda.Event()
            h_ev.record(cs)
        self._a("h2d_enq_s", t2)
        self._events[buf] = h_ev
        torch.cuda.current_stream(self.device).wait_event(h_ev)
        return devbuf, len(streamed)

    def _expand_cuda(self, le: LayerExperts, n_experts: int) -> None:
        from . import expand_cuda

        h, i = self._shape
        jobs = (
            (le.gate, le.offsets[0], self._w13, 0, 2 * i * h, i, h),
            (le.up, le.offsets[1], self._w13, i * h, 2 * i * h, i, h),
            (le.down, le.offsets[2], self._w2, 0, h * i, h, i),
        )
        for m, off, out, out_off, out_stride, n, k in jobs:
            expand_cuda.expand(
                m.qtype,
                self._dev_raw,
                le.expert_bytes,
                off,
                out,
                out_off,
                out_stride,
                n_experts,
                n,
                k,
            )
            self.stats.cuda_expand_launches += 1

    def _expand(self, le: LayerExperts, n_experts: int) -> None:
        if self.expand_backend == "cuda":
            self._expand_cuda(le, n_experts)
            return
        h, i = self._shape
        for j in range(n_experts):
            base = j * le.expert_bytes
            for m, off, dst in zip(
                (le.gate, le.up, le.down),
                le.offsets,
                (
                    self._w13[j, :i],
                    self._w13[j, i:],
                    self._w2[j],
                ),
            ):
                raw = self._dev_raw[base + off : base + off + m.per_expert]
                fmt = FORMATS[m.qtype]
                blocks = raw.view(-1, fmt.type_size)
                dst.copy_(
                    dequantize(m.qtype, blocks, self.compute_dtype).view(m.n, m.k)
                )

    def _ensure_resident(
        self,
        layer: int,
        le: LayerExperts,
        chunk: list[int],
        protect: set[int] | None = None,
    ) -> list[int]:
        """Returns the cache slot of every expert in ``chunk``, loading misses (LRU eviction).

        ``protect`` (default: ``chunk``) is the set that must not be evicted; ``run`` passes every expert of the call so
        a later chunk's resident experts are not evicted by an earlier chunk's misses.
        """
        if self._swap:
            raise RuntimeError(
                "the cache loader would drop an expert's only copy: not usable under swap residency"
            )
        t_l = time.perf_counter()
        m, free, pool = self._maps[layer], self._free[layer], self._pools[layer]
        inchunk, misses, slots = (
            (protect if protect is not None else set(chunk)),
            [],
            [],
        )
        st = self.stats
        try:
            for e in chunk:
                if e in m:
                    m.move_to_end(e)
                    slots.append(m[e])
                    st.cache_hits += 1
                else:
                    if free:
                        slot = free.pop()
                    else:
                        victim = next((k for k in m if k not in inchunk), None)
                        if victim is None:
                            raise RuntimeError(
                                "no evictable expert: the protected set fills the layer's cache slots"
                            )
                        slot = m.pop(victim)
                        st.cache_evictions += 1
                    m[e] = slot
                    slots.append(slot)
                    misses.append((e, slot))
                    st.cache_misses += 1
            self._a("lookup_s", t_l)
            self._load_misses(le, pool, misses)
        except BaseException:
            # G3: a slot is committed to the map before its bytes are enqueued. On any failure give the
            # newly claimed slots back so no expert stays resident with another expert's (stale) bytes.
            for e, slot in reversed(misses):
                if m.get(e) == slot:
                    del m[e]
                free.append(slot)
            raise
        return slots

    def _load_misses(
        self, le: LayerExperts, pool: torch.Tensor, misses: list[tuple[int, int]]
    ) -> None:
        eb = le.expert_bytes
        src = self._pinned_src.get(id(le)) if self._pinned_src else None
        # one DMA per matrix from the registered mapping; same bytes as the staged path
        if src is not None:
            for e, slot in misses:
                base = slot * eb
                for t_, m, off in zip(src, (le.gate, le.up, le.down), le.offsets):
                    pool[base + off : base + off + m.per_expert].copy_(
                        t_[e], non_blocking=True
                    )
            self.stats.cache_h2d_bytes += len(misses) * eb
            return
        for g0 in range(0, len(misses), self.c):
            group = misses[g0 : g0 + self.c]
            self._stage_ctr = getattr(self, "_stage_ctr", 0) + 1
            buf = self._stage_ctr % 2
            t0 = time.perf_counter()
            # Ordering contract: the `_events[buf].synchronize()` before the host
            # write is the ONLY protection for `_stage[buf]` reuse if the
            # slot-list H2D copy ever becomes non-blocking; do not remove.
            ev = self._events[buf]
            if ev is not None:
                ev.synchronize()
            self._a("evwait_s", t0)
            dst = self._stage[buf].numpy()
            t1 = time.perf_counter()
            for j, (e, _) in enumerate(group):
                self._copy_expert(dst, j * eb, le, e)
            self._a("memcpy_s", t1)
            t2 = time.perf_counter()
            if self.attr and self._cuda and len(self._h2d_events) < 40000:
                e0 = torch.cuda.Event(enable_timing=True)
                e0.record()
            for j, (_, slot) in enumerate(group):
                pool[slot * eb : (slot + 1) * eb].copy_(
                    self._stage[buf][j * eb : (j + 1) * eb], non_blocking=True
                )
            if self._cuda:
                ev = torch.cuda.Event(enable_timing=self.attr)
                ev.record()
                self._events[buf] = ev
                if self.attr and len(self._h2d_events) < 40000:
                    self._h2d_events.append((e0, ev))
            self._a("h2d_enq_s", t2)
            self.stats.cache_h2d_bytes += len(group) * eb

    def finalize_attr(self) -> dict:
        """Sums the CUDA-event H2D time (synchronizes) and returns the attribution dict."""
        if self._cuda and self._h2d_events:
            torch.cuda.synchronize(self.device)
            self.stats.attr["h2d_gpu_s"] = (
                self.stats.attr.get("h2d_gpu_s", 0.0)
                + sum(a.elapsed_time(b) for a, b in self._h2d_events) / 1e3
            )
            self._h2d_events.clear()
        return dict(self.stats.attr)

    def _run_prefill(
        self, layer, le, xc, w, uniq, order, bounds, k, t, use_cache, call_set
    ):
        """Prefill expert call: experts with >= PASCAL_GGUF_PREFILL_GEMM_MIN_M assigned tokens run the tiled GEMM (when the backend is ``gemm``), the rest the A3
        MMVQ kernel; results land in call-level buffers and are combined once (fixed router-slot order). No per-chunk synchronization: the next chunk's host
        copy overlaps the GPU work already enqueued (pinned-buffer reuse is guarded by the stage events, device staging is stream ordered)."""
        from . import mmvq_cuda as MV

        _, ext = self._mmvq
        gext = MV.load_gemm()
        st = self.stats
        st.prefill_calls += 1
        if self.cache_slots and not use_cache:
            st.cache_bypassed_calls += 1
        counts = np.diff(bounds)
        if self._prefill_kernel == "gemm":
            large = counts >= self._prefill_gemm_min_m
            perm = np.concatenate([np.flatnonzero(large), np.flatnonzero(~large)])
        else:
            large = np.zeros(len(uniq), bool)
            perm = np.arange(len(uniq))
        uniq2 = [uniq[i] for i in perm]
        order2 = np.concatenate([order[bounds[i] : bounds[i + 1]] for i in perm])
        bounds2 = np.concatenate([[0], np.cumsum(counts[perm])]).astype(bounds.dtype)
        large2 = large[perm]
        disp = MV.make_dispatch(order2, bounds2, k, self.device, n_tokens=t)
        n_all = int(order2.size)
        act_all = torch.empty(n_all, le.inter, dtype=torch.float32, device=self.device)
        y_all = torch.empty(n_all, le.hidden, dtype=torch.float32, device=self.device)
        ident = torch.arange(n_all, dtype=torch.int32, device=self.device)
        w32 = (
            w
            if w.dtype == torch.float32 and w.is_contiguous()
            else w.float().contiguous()
        )
        xf = xc.float().contiguous()
        i, n_u, ci = 0, len(uniq2), 0
        while i < n_u:
            j = min(i + self.c, n_u)
            j2 = i + 1
            while j2 < j and large2[j2] == large2[i]:
                j2 += 1
            chunk, is_large = uniq2[i:j2], bool(large2[i])
            if use_cache:
                cs = torch.tensor(
                    self._ensure_resident(layer, le, chunk, protect=call_set),
                    dtype=torch.int32,
                    device=self.device,
                )
                raw = self._pools[layer]
            else:
                if self._prefill_overlap and self._cuda:
                    raw, n_streamed = self._stage_chunk_overlap(
                        le, chunk, ci % 2, layer if self.cache_slots else None
                    )
                    st.overlap_chunks += 1
                else:
                    n_streamed = self._stage_chunk(
                        le, chunk, ci % 2, layer if self.cache_slots else None
                    )
                    raw = self._dev_raw
                st.bypass_streamed_experts += n_streamed
                st.bypass_d2d_experts += len(chunk) - n_streamed
                st.bytes_staged += n_streamed * le.expert_bytes
                cs = None
            tm = (
                32
                if (
                    self._prefill_tm32_min_m
                    and is_large
                    and counts[perm[i:j2]].mean() >= self._prefill_tm32_min_m
                )
                else 16
            )
            MV.expert_call_chunk(
                ext,
                gext if is_large else None,
                le,
                raw,
                xf,
                disp,
                i,
                len(chunk),
                act_all,
                y_all,
                ident,
                cs,
                tm,
            )
            if self._prefill_overlap and self._cuda and not use_cache:
                k_ev = torch.cuda.Event()
                k_ev.record()
                self._k_events[ci % 2] = k_ev
            st.experts_staged += len(chunk)
            if is_large:
                st.gemm_experts += len(chunk)
                st.gemm_launches += 2
            else:
                st.mmvq_prefill_experts += len(chunk)
            i, ci = j2, ci + 1
        if self._slot_combine:
            return MV.combine_slot(MV.load_combine(), y_all, disp, w32, t, le.hidden)
        if self._prefill_combine == "legacy":
            # chunk id of every (token, slot) pair in the per-chunk executor: consecutive groups of `self.c` experts in ascending expert id
            cid = np.full(t * k, -1, np.int32)
            cid[order] = np.repeat(np.arange(len(uniq)), np.diff(bounds)) // self.c
            return MV.combine_legacy(
                MV.load_combine(),
                y_all,
                disp,
                w32,
                torch.from_numpy(cid).to(self.device),
                t,
                le.hidden,
            )
        return MV.combine(gext, y_all, disp, w32, t, le.hidden)

    def _run_bypass_fused(self, layer, le, xc, w, uniq, order, bounds, k, t, pf=None):
        """Cache-bypass call (more unique experts than slots) in one pass, no device syncs (D3-4 Fix 3).

        Resident experts are read in place from the pool through their slots (the cache is only read: no LRU update,
        no insertion, as in the chunked bypass loop); the others are staged host -> pinned -> ``_dev_raw`` in groups
        of ``workspace_experts`` (pinned reuse guarded by the stage events; device copies and kernels are
        stream-ordered). All (token, expert) pairs land in call-level buffers ordered resident-first; the slot-combine
        kernel reduces router slots. Each pair's result and the combine arithmetic are those of the chunked path, so
        the output is bit-identical to it.
        """
        from . import mmvq_cuda as MV

        _, ext = self._mmvq
        st = self.stats
        st.cache_bypassed_calls += 1
        dev = self.device
        resident = self._maps[layer]
        counts = np.diff(bounds)
        res_idx = [i for i, e in enumerate(uniq) if e in resident]
        # experts of the layer's finished prefetch (swap residency) are read in place from its buffer
        pf_rows = pf[1] if pf is not None else {}
        pf_idx = [i for i, e in enumerate(uniq) if e not in resident and e in pf_rows]
        str_idx = [
            i for i, e in enumerate(uniq) if e not in resident and e not in pf_rows
        ]
        perm = res_idx + pf_idx + str_idx
        order2 = np.concatenate([order[bounds[i] : bounds[i + 1]] for i in perm])
        bounds2 = np.concatenate([[0], np.cumsum(counts[perm])]).astype(np.int64)
        n_res, n_pf, n, nb = len(res_idx), len(pf_idx), int(order2.size), len(bounds2)
        inv = np.full(t * k, -1, np.int64)
        inv[order2] = np.arange(n)
        slots_res = np.asarray([resident[uniq[i]] for i in res_idx], np.int64)
        slots_pf = np.asarray(
            [pf[0] * self._pf_k + pf_rows[uniq[i]] for i in pf_idx], np.int64
        )
        buf = torch.from_numpy(
            np.concatenate([order2 // k, bounds2, inv, slots_res, slots_pf]).astype(
                np.int32
            )
        ).to(dev)
        tok, b_all = buf[:n], buf[n : n + nb]
        pos = buf[n + nb : n + nb + t * k]
        slots_t = buf[n + nb + t * k : n + nb + t * k + n_res]
        slots_p = buf[n + nb + t * k + n_res :]
        i_, h_ = le.inter, le.hidden
        act = torch.empty(n, i_, dtype=torch.float32, device=dev)
        y = torch.empty(n, h_, dtype=torch.float32, device=dev)
        ident = MV.ident(dev, n)
        x = xc.contiguous()
        qg, qd = QTYPE_IDS_MV[le.gate.qtype], QTYPE_IDS_MV[le.down.qtype]
        grid = MV._grid(dev)
        eb, (o0, o1, o2) = le.expert_bytes, le.offsets
        chunks = [str_idx[c0 : c0 + self.c] for c0 in range(0, len(str_idx), self.c)]
        overlap = (
            bool(chunks)
            and self._swap
            and self._swap_overlap
            and self._cuda
            and t >= self._swap_overlap_min_t
        )
        if overlap:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(dev)
            if self._dev_raw2 is None:
                self._dev_raw2 = torch.empty_like(self._dev_raw)
            bufs = (self._dev_raw, self._dev_raw2)
            main = torch.cuda.current_stream(dev)
            start = torch.cuda.Event()
            start.record(
                main
            )  # everything queued so far (earlier calls' kernels, exchanges) precedes the copies
            self._copy_stream.wait_event(start)
            staged = {}

            def issue(ci: int) -> None:
                """Copies chunk ``ci`` from the pinned homes into buffer ``ci % 2`` on the copy stream."""
                buf = ci % 2
                with torch.cuda.stream(self._copy_stream):
                    if self._k_events[buf] is not None:
                        self._copy_stream.wait_event(
                            self._k_events[buf]
                        )  # kernels that last read this buffer
                    self._stage_from_homes(
                        le, [uniq[i] for i in chunks[ci]], layer, bufs[buf]
                    )
                    done = torch.cuda.Event()
                    done.record(self._copy_stream)
                staged[ci] = done

            issue(0)
        if n_res:
            p = int(bounds2[n_res])
            mc = int(counts[res_idx].max())
            pool = self._pools[layer]  # type: ignore[index]
            MV.expert_f32(
                ext,
                pool,
                qg,
                eb,
                o0,
                o1,
                True,
                x,
                i_,
                tok[:p],
                b_all[: n_res + 1],
                act[:p],
                grid,
                mc,
                slots_t,
                *le.act.kernel_args(),
            )
            MV.expert_f32(
                ext,
                pool,
                qd,
                eb,
                o2,
                o2,
                False,
                act[:p],
                h_,
                ident[:p],
                b_all[: n_res + 1],
                y[:p],
                grid,
                mc,
                slots_t,
            )
            st.bypass_inplace_experts += n_res
        if n_pf:
            g0, g1 = n_res, n_res + n_pf
            lo, hi = int(bounds2[g0]), int(bounds2[g1])
            ts = b_all[g0 : g1 + 1] - lo
            mc = int(counts[pf_idx].max())
            MV.expert_f32(
                ext,
                self._pf_raw,
                qg,
                eb,
                o0,
                o1,
                True,
                x,
                i_,
                tok[lo:hi],
                ts,
                act[lo:hi],
                grid,
                mc,
                slots_p,
                *le.act.kernel_args(),
            )
            MV.expert_f32(
                ext,
                self._pf_raw,
                qd,
                eb,
                o2,
                o2,
                False,
                act[lo:hi],
                h_,
                ident[: hi - lo],
                ts,
                y[lo:hi],
                grid,
                mc,
                slots_p,
            )
            st.pf_used += n_pf
        for ci, chunk_i in enumerate(chunks):
            c0 = ci * self.c
            g0, g1 = n_res + n_pf + c0, n_res + n_pf + c0 + len(chunk_i)
            lo, hi = int(bounds2[g0]), int(bounds2[g1])
            if overlap:
                if ci + 1 < len(chunks):
                    issue(
                        ci + 1
                    )  # its buffer was last read by chunk ci - 1, whose kernels are already queued
                main.wait_event(staged.pop(ci))
                raw, n_streamed = bufs[ci % 2], len(chunk_i)
            else:
                n_streamed = self._stage_chunk(
                    le, [uniq[i] for i in chunk_i], ci % 2, layer
                )
                raw = self._dev_raw
            ts = b_all[g0 : g1 + 1] - lo
            mc = int(counts[chunk_i].max())
            MV.expert_f32(
                ext,
                raw,
                qg,
                eb,
                o0,
                o1,
                True,
                x,
                i_,
                tok[lo:hi],
                ts,
                act[lo:hi],
                grid,
                mc,
                None,
                *le.act.kernel_args(),
            )
            MV.expert_f32(
                ext,
                raw,
                qd,
                eb,
                o2,
                o2,
                False,
                act[lo:hi],
                h_,
                ident[: hi - lo],
                ts,
                y[lo:hi],
                grid,
                mc,
                None,
            )
            if overlap:
                k_ev = torch.cuda.Event()
                k_ev.record(main)
                self._k_events[ci % 2] = k_ev
            st.bypass_streamed_experts += n_streamed
            st.bytes_staged += n_streamed * eb
        st.experts_staged += len(uniq)
        st.fused_bypass_calls += 1
        out = torch.empty(t, h_, dtype=torch.float32, device=dev)
        MV.load_combine().moe_combine_slot_f32(
            y, pos, w if w.is_contiguous() else w.contiguous(), out
        )
        return out

    def _compute_chunk(self, le, chunk, c0, order, bounds, k, xc, w, out) -> None:
        for j, e in enumerate(chunk):
            sel = order[bounds[c0 + j] : bounds[c0 + j + 1]]
            rows = torch.from_numpy(sel // k).to(self.device)
            slots = torch.from_numpy(sel % k).to(self.device)
            xe = xc.index_select(0, rows)
            hh = xe @ self._w13[j].t()
            gate, up = hh[:, : le.inter], hh[:, le.inter :]
            y = le.act.apply(gate, up) @ self._w2[j].t()
            wt = w[rows, slots].unsqueeze(1)
            out.index_add_(0, rows, y.float() * wt)

    def _expand_slots(
        self, le: LayerExperts, pool: torch.Tensor, slots: torch.Tensor, n: int
    ) -> None:
        from . import expand_cuda

        h, i = self._shape
        jobs = (
            (le.gate, le.offsets[0], self._w13, 0, 2 * i * h, i, h),
            (le.up, le.offsets[1], self._w13, i * h, 2 * i * h, i, h),
            (le.down, le.offsets[2], self._w2, 0, h * i, h, i),
        )
        for m, off, out, out_off, out_stride, rows, k in jobs:
            expand_cuda.expand(
                m.qtype,
                pool,
                le.expert_bytes,
                off,
                out,
                out_off,
                out_stride,
                n,
                rows,
                k,
                slots,
            )
            self.stats.cuda_expand_launches += 1

    def run(
        self,
        layer: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Applies the selected experts of ``layer``.

        Args:
            layer: Decoder layer index.
            x: ``[T, H]`` activations.
            topk_ids: ``[T, k]`` expert ids from the router.
            topk_weights: ``[T, k]`` routing weights (already normalized).

        Returns:
            ``[T, H]`` weighted sum of expert outputs in ``x.dtype``.

        Raises:
            ValueError: On out-of-range ids, non-finite weights or shape errors.

        Ids equal to -1 follow vLLM's "not routed here" convention (e.g. the
        profiling dummy pass) and are counted in ``stats.skipped_ids``; callers
        validating a real run must assert that counter is zero.

        """
        if layer not in self._layer_set:
            raise ValueError(
                f"layer {layer} is not served by this executor (owns {self.layers[0]}..{self.layers[-1]})"
            )
        if (self.full_resident or self.static_resident) and not self.skip_experts:
            self.stats.calls += 1
            return self.run_device(layer, x, topk_ids, topk_weights)
        le = self.store.layers[layer]
        t, h = x.shape
        if self.skip_experts:
            self.stats.diag_skipped_calls += 1
            return torch.zeros_like(x)
        if h != le.hidden or topk_ids.shape != topk_weights.shape:
            raise ValueError("shape mismatch between x, topk_ids and topk_weights")
        t_rb = time.perf_counter()
        # one D2H for ids and weights (D3-4): int32 ids reinterpreted as fp32 bits next to the fp32 weights
        n_ids = topk_ids.numel()
        w_dev = topk_weights.detach().to(torch.float32)
        parts = [
            topk_ids.detach().to(torch.int32).reshape(-1).view(torch.float32),
            w_dev.reshape(-1),
        ]
        hint_buf = None
        if (
            self._pf_k
            and self._swap
            and t <= prefetch_hint.ROWS
            and layer + 1 in self._layer_set
        ):
            hint_buf = prefetch_hint.hint(layer + 1)
            if (
                hint_buf is not None
            ):  # the model's guess at the next layer's experts, in the same readback
                parts.append(hint_buf[:t].reshape(-1).view(torch.float32))
        packed = torch.cat(parts).cpu()
        ids = (
            packed[:n_ids]
            .view(torch.int32)
            .numpy()
            .astype(np.int64)
            .reshape(topk_ids.shape)
        )
        w_host = packed[n_ids : 2 * n_ids].numpy()
        hint = (
            packed[2 * n_ids :]
            .view(torch.int32)
            .numpy()
            .reshape(t, prefetch_hint.WIDTH)
            if hint_buf is not None
            else None
        )
        self._a("readback_s", t_rb)
        if ids.size and (ids.min() < -1 or ids.max() >= le.num_experts):
            raise ValueError(
                f"expert id out of [-1, {le.num_experts}) in layer {layer}: "
                f"min={ids.min()} max={ids.max()} shape={tuple(ids.shape)}"
            )
        w = w_dev
        t_fin = time.perf_counter()
        finite_ok = bool(
            np.isfinite(w_host).all()
        )  # host copy from the packed readback: no extra kernel or sync
        self._a("finite_s", t_fin)
        if not finite_ok:
            raise ValueError(f"non-finite routing weights in layer {layer}")
        st = self.stats
        if layer in self.trace_x_layers and t > 1 and (ids >= 0).any():
            self.trace_x[layer] = (
                x.detach().cpu(),
                ids.copy(),
                topk_weights.detach().float().cpu().numpy(),
            )
        if self.trace is not None and t > 1:
            self.trace.append((layer, ids.astype(np.int16), w.cpu().numpy()))
        st.calls += 1
        st.layer_calls[layer] = st.layer_calls.get(layer, 0) + 1
        xc = x.to(self.compute_dtype)
        t_sort = time.perf_counter()
        flat_ids = ids.reshape(-1)
        valid = np.flatnonzero(flat_ids >= 0)
        st.skipped_ids += flat_ids.size - valid.size
        order = valid[np.argsort(flat_ids[valid], kind="stable")]
        uniq, starts = np.unique(flat_ids[order], return_index=True)
        bounds = np.append(starts, order.size)
        k = ids.shape[1]
        uniq = uniq.tolist()
        if self.attr and uniq:
            counts = np.diff(bounds)
            st.tok_hist += np.bincount(np.minimum(counts, 257), minlength=258)
            st.uniq_log.append((layer, t, len(uniq), int(counts.max())))
        # every swap call takes the pending prefetch, even one routing no expert: a prefetch left for a later call
        # could be read after its buffer half was refilled with another layer's experts
        pf = self._take_prefetch(layer) if self._swap else None
        if self._swap and uniq:
            out = self._run_swap(layer, le, xc, w, uniq, order, bounds, k, t, pf)
            if (
                hint is not None
            ):  # after this call's own copies are queued: they must not wait behind speculative ones
                rows = np.flatnonzero(ids[:, 0] >= 0)
                if rows.size:
                    self._issue_prefetch(layer + 1, hint, rows)
            self._a("sort_dispatch_s", t_sort)
            st.peak_workspace_bytes = self.workspace_bytes
            return out.to(x.dtype)
        # scan-resistance: a call whose unique experts exceed the layer's slots (prefill) would flush the
        # decode-useful set, so it streams through staging and never touches the cache
        use_cache = bool(self.cache_slots) and len(uniq) <= self.cache_slots
        call_set = set(uniq) if use_cache else None
        if (
            self._prefill_kernel
            and t >= self._prefill_min_tokens
            and uniq
            and self._mmvq is not None
            and not self._legacy_dispatch
        ):
            out = self._run_prefill(
                layer, le, xc, w, uniq, order, bounds, k, t, use_cache, call_set
            )
            self._a("sort_dispatch_s", t_sort)
            st.peak_workspace_bytes = self.workspace_bytes
            return out.to(x.dtype)
        if (
            use_cache
            and self._fused
            and self._slot_combine
            and self._mmvq is not None
            and not self._legacy_dispatch
            and uniq
        ):
            t0 = time.perf_counter()
            slot_list = self._ensure_resident(layer, le, uniq, protect=call_set)
            t1 = time.perf_counter()
            mod, ext = self._mmvq
            w32 = w if w.is_contiguous() else w.contiguous()
            out = mod.resident_call(
                ext,
                le,
                self._pools[layer],
                xc.contiguous(),
                order,
                bounds,
                k,
                t,
                slot_list,
                w32,
                prec=self.act_prec,
            )
            self._a("sort_dispatch_s", t_sort)
            st.experts_staged += len(uniq)
            st.fused_calls += 1
            st.stage_s += t1 - t0
            st.compute_s += time.perf_counter() - t1
            st.peak_workspace_bytes = self.workspace_bytes
            return out.to(x.dtype)
        if (
            not use_cache
            and self.cache_slots
            and self._fused_bypass
            and self._slot_combine
            and self.act_prec == "f32"
            and self._mmvq is not None
            and not self._legacy_dispatch
            and uniq
        ):
            out = self._run_bypass_fused(layer, le, xc, w, uniq, order, bounds, k, t)
            self._a("sort_dispatch_s", t_sort)
            st.peak_workspace_bytes = self.workspace_bytes
            return out.to(x.dtype)
        # the chunked paths accumulate into it; the branches above return their own output (2026-12-04: allocated
        # here, not before them, so the resident decode call no longer launches a discarded zero fill)
        out = torch.zeros(t, h, dtype=torch.float32, device=self.device)
        disp = None
        if self._mmvq is not None and not self._legacy_dispatch and uniq:
            disp = self._mmvq[0].make_dispatch(order, bounds, k, self.device)
        self._a("sort_dispatch_s", t_sort)
        if self.cache_slots and not use_cache:
            st.cache_bypassed_calls += 1
        zbuf = (
            torch.zeros(t, k, h, dtype=torch.float32, device=self.device)
            if (self._slot_combine and self._mmvq is not None)
            else None
        )
        for c0 in range(0, len(uniq), self.c):
            chunk = uniq[c0 : c0 + self.c]
            t0 = time.perf_counter()
            if use_cache:
                slot_list = self._ensure_resident(layer, le, chunk, protect=call_set)
                slots_t = torch.tensor(slot_list, dtype=torch.int32, device=self.device)
                t1 = time.perf_counter()
                if self._mmvq is not None:
                    mod, ext = self._mmvq
                    part = mod.expert_chunk(
                        ext,
                        le,
                        self._pools[layer],
                        xc,
                        topk_ids,
                        w,
                        chunk,
                        cache_slots=slots_t,
                        disp=disp,
                        c0=c0,
                        prec=self.act_prec,
                        z_out=zbuf,
                    )
                    if zbuf is None:
                        out += part
                    if self._cuda and self.phase_timing:
                        torch.cuda.synchronize(self.device)
                    st.experts_staged += len(chunk)
                    st.stage_s += t1 - t0
                    st.compute_s += time.perf_counter() - t1
                    continue
                self._expand_slots(le, self._pools[layer], slots_t, len(chunk))
                if self._cuda and self.phase_timing:
                    torch.cuda.synchronize(self.device)
                t2 = time.perf_counter()
                self._compute_chunk(le, chunk, c0, order, bounds, k, xc, w, out)
                if self._cuda and self.phase_timing:
                    torch.cuda.synchronize(self.device)
                t3 = time.perf_counter()
                st.experts_staged += len(chunk)
                st.stage_s += t1 - t0
                st.decode_s += t2 - t1
                st.compute_s += t3 - t2
                continue
            buf = (c0 // self.c) % 2
            n_streamed = self._stage_chunk(
                le, chunk, buf, layer if self.cache_slots else None
            )
            st.bypass_streamed_experts += n_streamed
            st.bypass_d2d_experts += len(chunk) - n_streamed
            if self._cuda and self.phase_timing and self._events[buf] is not None:
                # attribute the async H2D wait to staging (it would otherwise land in expansion)
                self._events[buf].synchronize()
            t1 = time.perf_counter()
            if self._mmvq is not None:
                mod, ext = self._mmvq
                part = mod.expert_chunk(
                    ext,
                    le,
                    self._dev_raw,
                    xc,
                    topk_ids,
                    w,
                    chunk,
                    disp=disp,
                    c0=c0,
                    prec=self.act_prec,
                    z_out=zbuf,
                )
                if zbuf is None:
                    out += part
                if self._cuda:
                    torch.cuda.synchronize(self.device)
                t3 = time.perf_counter()
                st.experts_staged += len(chunk)
                st.bytes_staged += n_streamed * le.expert_bytes
                st.stage_s += t1 - t0
                st.compute_s += t3 - t1
                continue
            self._expand(le, len(chunk))
            if self._cuda:
                torch.cuda.synchronize(self.device)
            t2 = time.perf_counter()
            self._compute_chunk(le, chunk, c0, order, bounds, k, xc, w, out)
            if self._cuda:
                torch.cuda.synchronize(self.device)
            t3 = time.perf_counter()
            st.experts_staged += len(chunk)
            st.bytes_staged += n_streamed * le.expert_bytes
            st.stage_s += t1 - t0
            st.decode_s += t2 - t1
            st.compute_s += t3 - t2
        if zbuf is not None:
            out = zbuf[:, 0].clone()
            for s_ in range(1, k):
                out += zbuf[:, s_]  # fixed slot order; unrouted slots stay exactly 0
        st.peak_workspace_bytes = self.workspace_bytes
        return out.to(x.dtype)
