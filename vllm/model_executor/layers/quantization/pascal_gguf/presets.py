# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Named, opt-in configurations of the Pascal GGUF path (pure Pascal, sm_6x).

A preset is DATA: importing this module changes nothing, and nothing in vLLM
calls it. A user (or a launch script) asks for one explicitly::

    python -m vllm.model_executor.layers.quantization.pascal_gguf.presets \
        pascal_p40_pp2_exact            # prints `export` lines
    from ...presets import engine_kwargs, validate

No preset names a device index, UUID or topology: device selection stays with
the caller (``CUDA_VISIBLE_DEVICES``). Every preset needs a Pascal (compute
capability exactly (6, 1)) device; the capability-gated code paths refuse to run elsewhere.

Status vocabulary: ``reference`` (conservative, smallest surface), ``accepted``
(every component has independently registered passing evidence, prefill
bit-identical to the reference), ``accepted_opt_in`` (numerically accepted by the
independently registered study G as an opt-in performance path; NOT bit-identical
to the reference), ``experimental`` (a component's numerical acceptance is not
established; no preset is currently in this class).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

# Settings every preset needs on the validated two-/one-P40 path.
_COMMON = {
    "PASCAL_GGUF_A2_PREC": "f32",  # A3: fp32 activations x int8 weight codes
    "PASCAL_GGUF_COPY_MODE": "torch",
    "PASCAL_GGUF_SEGMENTED_GRAPH": "1",  # decode CUDA graph broken at host-driven MoE
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1",  # a side-stream fork cannot span a break
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "NCCL_P2P_DISABLE": "1",  # validated P40 communication path (host-staged)
}
_QSA_EXACT = {
    "PASCAL_QSA_PREFILL_KERNEL": "simt",
    "PASCAL_QSA_TOPK_TIEBREAK": "1",  # deterministic selection at k-th-logit ties
}
_PREFILL_MMVQ_EXACT = {
    "PASCAL_GGUF_PREFILL_KERNEL": "mmvq",
    "PASCAL_GGUF_PREFILL_COMBINE": "legacy",  # bit-exact A3 accumulation order
    "PASCAL_GGUF_PREFILL_OVERLAP": "1",
}


@dataclass(frozen=True)
class Preset:
    """One named configuration.

    Attributes:
        name: Preset name.
        status: ``reference``, ``accepted``, ``accepted_opt_in`` or ``experimental``.
        env: Environment variables the preset sets (and nothing else).
        pipeline_parallel_size: Pipeline stages (one device each).
        max_num_batched_tokens: Scheduler chunk, or None for vLLM's own default (upstream behaviour; 2026-11-18).
        max_num_seqs: Concurrency default, or None for vLLM's. 32 for this model on 24 GB per stage: the upstream
            default (256) fails upstream's Mamba-state guard (concurrency defaults study).
        gpu_memory_utilization: Engine memory fraction.
        description: One-line summary.
        requires_absent: Variables that must NOT be set (they would silently
            change the preset's meaning).

    """

    name: str
    status: str
    env: Mapping[str, str]
    pipeline_parallel_size: int
    max_num_batched_tokens: int | None
    max_num_seqs: int | None
    gpu_memory_utilization: float
    description: str
    requires_absent: tuple[str, ...] = field(default_factory=tuple)


def _p(**kw) -> Preset:
    kw["env"] = MappingProxyType(dict(kw["env"]))
    return Preset(**kw)


PRESETS: Mapping[str, Preset] = MappingProxyType(
    {
        p.name: p
        for p in (
            _p(
                name="pascal_p40_reference",
                status="reference",
                # Tiebreak only (not the SIMT prefill kernel of _QSA_EXACT): the configuration validated bit-reproducible
                # beyond 2,048 tokens (long-context reproducibility study, 2026-11-18); without it sparse top-k selection is not.
                # Slot combine: per-token MoE sum over router slots in fixed order, as upstream fused_moe does (moe_sum
                # over a [T, topk, H] buffer); the streamed executor's per-chunk accumulation otherwise couples a token's
                # output to other requests' routing. Configuration of the D2-C isolation test (LC-ISO PASS, 2026-11-18).
                env={
                    **_COMMON,
                    "PASCAL_GGUF_CACHE_SLOTS": "64",
                    "PASCAL_QSA_TOPK_TIEBREAK": "1",
                    "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
                },
                pipeline_parallel_size=1,
                max_num_batched_tokens=None,  # upstream default (operator decision 2026-11-18; was 512)
                max_num_seqs=32,  # upstream 256 fails the Mamba-state guard on 24 GB (2026-11-18)
                gpu_memory_utilization=0.83,
                description="One Pascal GPU, A3 experts, segmented decode graph; "
                "QSA prefill SIMT on sm_61 (default since D3-8) with deterministic top-k tiebreak, per-chunk expert prefill, "
                "slot-order MoE combine.",
                requires_absent=(
                    "PASCAL_QSA_PREFILL_KERNEL",
                    "PASCAL_GGUF_PREFILL_KERNEL",
                ),
            ),
            _p(
                name="pascal_p40_pp2_exact",
                status="accepted",
                env={
                    **_COMMON,
                    **_QSA_EXACT,
                    **_PREFILL_MMVQ_EXACT,
                    "PASCAL_GGUF_CACHE_SLOTS": "240",
                    # slot-order combine (upstream fused_moe semantics): decode via the executor's slot reduction, prefill via
                    # moe_combine_slot, which mirrors it bit for bit, so prefill stays bit-identical to the per-chunk path
                    "PASCAL_GGUF_MOE_SLOT_COMBINE": "1",
                },
                pipeline_parallel_size=2,
                # PP=2: 512-token chunks let one prompt's chunks overlap across the two stages (Qwen4 2k-token TTFT
                # 4.0 -> 2.5 s; operator decision 2026-12-04, superseding the 2026-11-18 upstream default)
                max_num_batched_tokens=512,
                max_num_seqs=32,  # upstream 256 fails the Mamba-state guard on 24 GB (2026-11-18)
                gpu_memory_utilization=0.83,
                description="Two Pascal GPUs (PP=2): SIMT QSA with deterministic "
                "tie-break, restructured MMVQ prefill with slot-order combine "
                "(bit-identical to the per-chunk path), copy overlap.",
                requires_absent=("PASCAL_GGUF_PREFILL_TM32_MIN_M",),
            ),
            _p(
                name="pascal_p40_pp2_gemm",
                status="accepted_opt_in",
                env={
                    **_COMMON,
                    **_QSA_EXACT,
                    "PASCAL_GGUF_PREFILL_KERNEL": "gemm",
                    "PASCAL_GGUF_PREFILL_OVERLAP": "1",
                    "PASCAL_GGUF_PREFILL_TM32_MIN_M": "24",
                    "PASCAL_GGUF_CACHE_SLOTS": "240",
                },
                pipeline_parallel_size=2,
                # PP=2: 512-token chunks let one prompt's chunks overlap across the two stages (Qwen4 2k-token TTFT
                # 4.0 -> 2.5 s; operator decision 2026-12-04, superseding the 2026-11-18 upstream default)
                max_num_batched_tokens=512,
                max_num_seqs=32,  # upstream 256 fails the Mamba-state guard on 24 GB (2026-11-18)
                gpu_memory_utilization=0.83,
                description="As pascal_p40_pp2_exact but with the grouped GEMM expert "
                "arithmetic (fp32 summation order differs from A3; numerically "
                "accepted opt-in performance path, not bit-identical to A3).",
            ),
        )
    }
)


def get(name: str) -> Preset:
    """Returns a preset by name.

    Raises:
        KeyError: With the list of known names.

    """
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; known: {sorted(PRESETS)}") from None


def env_for(name: str) -> dict[str, str]:
    """Returns a fresh dict of the variables the preset sets."""
    return dict(get(name).env)


def engine_kwargs(
    name: str, model: str, max_model_len: int, max_num_seqs: int | None = None
) -> dict:
    """Returns ``LLM(...)`` keyword arguments for the preset (no device choice).

    Concurrency follows upstream vLLM: ``max_num_seqs`` and ``max_num_batched_tokens`` are only passed when set (by the
    caller or the preset), otherwise vLLM's own memory-dependent defaults apply.
    """
    p = get(name)
    kw = dict(
        model=model,
        load_format="pascal_gguf",
        dtype="float16",
        enforce_eager=False,
        tensor_parallel_size=1,
        pipeline_parallel_size=p.pipeline_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=p.gpu_memory_utilization,
        enable_prefix_caching=False,
        language_model_only=True,
        compilation_config={"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    if p.max_num_batched_tokens is not None:
        kw["max_num_batched_tokens"] = p.max_num_batched_tokens
    seqs = max_num_seqs if max_num_seqs is not None else p.max_num_seqs
    if seqs is not None:
        kw["max_num_seqs"] = seqs
    return kw


def validate(name: str, environ: Mapping[str, str] | None = None) -> list[str]:
    """Checks an environment against a preset; returns the list of problems."""
    p, env = get(name), os.environ if environ is None else environ
    problems = [
        f"{k} must be {v!r}, is {env.get(k)!r}"
        for k, v in p.env.items()
        if env.get(k) != v
    ]
    problems += [
        f"{k} must not be set for {name} (is {env[k]!r})"
        for k in p.requires_absent
        if k in env
    ]
    return problems


def main(argv: list[str]) -> int:
    """Prints ``export`` lines for a preset (``--list`` lists the presets)."""
    if not argv or argv[0] == "--list":
        for p in PRESETS.values():
            print(f"{p.name}\t{p.status}\t{p.description}")
        return 0
    for k, v in env_for(argv[0]).items():
        print(f"export {k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
