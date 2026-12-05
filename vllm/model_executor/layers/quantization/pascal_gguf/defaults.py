# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Defaults of the Pascal GGUF path that depend on the checkpoint's architecture.

The settings below were measured as the best configuration for ERNIE 5.5 and for Qwen4 (``qwen4exp``) on Pascal
cards and are applied when the checkpoint has that architecture. They are *defaults*: a variable that is already set (in the
environment or on the launch line) is never changed, so every entry can be overridden or switched off. Other
architectures are untouched.

``describe()`` prints the table that the write-up documents (``python -m ...pascal_gguf.defaults``).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# name -> (default, what it does / when to change it)
ERNIE55: dict[str, tuple[str, str]] = {
    "PASCAL_GGUF_EXPAND": (
        "mmvq",
        "Experts are computed from their compact quantized bytes (no fp16 expansion).",
    ),
    "PASCAL_GGUF_A2_PREC": (
        "f32",
        "fp32 activations x int8 weight codes: exact reference arithmetic. q8 is faster but quantizes activations.",
    ),
    "PASCAL_GGUF_MOE_SLOT_COMBINE": (
        "1",
        "Per-token expert sum in fixed router-slot order: a token's output does not depend on other requests' routing.",
    ),
    "PASCAL_GGUF_COPY_MODE": (
        "torch",
        "Host-to-pinned expert copies through torch (faster than the numpy path).",
    ),
    "PASCAL_GGUF_SEGMENTED_GRAPH": (
        "1",
        "Decode CUDA graph broken at the host-driven expert call and the sparse attention.",
    ),
    "PASCAL_GGUF_RESIDENCY": (
        "swap",
        "Every expert lives once: in a device slot or a pinned host slot, moved by heat. 'host_backed' keeps all experts in the page cache and caches copies on the device (needs the whole checkpoint in RAM).",
    ),
    "PASCAL_GGUF_CACHE_SLOTS": (
        "auto",
        "Expert slots per layer on each card. 'auto' sizes them from the card's free memory; a number or 'a,b,c' (one per device) fixes them.",
    ),
    "PASCAL_GGUF_CACHE_PRELOAD": ("1", "Fill the slots at start-up."),
    "PASCAL_GGUF_SWAP_PROFILE": (
        "profiles/ernie5_5_routing_counts.json",
        "Routing counts that choose which experts start on the device (the packaged file is set automatically; own file: same format).",
    ),
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": (
        "1",
        "A side-stream fork cannot span a graph break.",
    ),
    "VLLM_USE_FLASHINFER_SAMPLER": ("0", "FlashInfer does not run on this hardware."),
}

# qwen4exp (Qwen4-35B-A3B; Qwen3.8-Flash-Next shares the architecture): the validated preset values, expert slots
# sized per card. Measured on P40s 2026-12-04.
QWEN4EXP: dict[str, tuple[str, str]] = {
    "PASCAL_GGUF_EXPAND": ERNIE55["PASCAL_GGUF_EXPAND"],
    "PASCAL_GGUF_A2_PREC": ERNIE55["PASCAL_GGUF_A2_PREC"],
    "PASCAL_GGUF_MOE_SLOT_COMBINE": ERNIE55["PASCAL_GGUF_MOE_SLOT_COMBINE"],
    "PASCAL_GGUF_COPY_MODE": ERNIE55["PASCAL_GGUF_COPY_MODE"],
    "PASCAL_GGUF_SEGMENTED_GRAPH": ERNIE55["PASCAL_GGUF_SEGMENTED_GRAPH"],
    "PASCAL_GGUF_CACHE_SLOTS": (
        "auto",
        "Expert slots per layer on each card. 'auto': every expert if they all fit (then the MoE runs inside the "
        "decode graph), else as many as fit up to PASCAL_GGUF_PARTIAL_SLOTS. A number or 'a,b' (one per device) fixes "
        "them: more slots = faster decode, less KV cache.",
    ),
    "PASCAL_GGUF_PARTIAL_SLOTS": (
        "96",
        "Cap of 'auto' when not every expert fits (one 24 GB card: 96 of 256 keeps ~6.9 GiB of KV cache; 128 is ~3% "
        "faster at one request with ~4.4 GiB).",
    ),
    "PASCAL_QSA_TOPK_TIEBREAK": (
        "1",
        "Deterministic sparse-attention top-k at equal scores (the validated reference configuration).",
    ),
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": ERNIE55["VLLM_DISABLE_SHARED_EXPERTS_STREAM"],
    "VLLM_USE_FLASHINFER_SAMPLER": ERNIE55["VLLM_USE_FLASHINFER_SAMPLER"],
}

# Fixed by the hardware or by the launch, not defaults of the executor (documented in the write-up).
LAUNCH_NOTES = {
    "NCCL_P2P_DISABLE=1": "Required with Pascal cards: peer-to-peer copies between P40s return zeros.",
    "CUDA_DEVICE_ORDER=PCI_BUS_ID": "Keeps CUDA_VISIBLE_DEVICES and nvidia-smi numbering equal on mixed-GPU hosts.",
    "VLLM_PP_LAYER_PARTITION=a,b,c": "Layers per pipeline stage; the default is vLLM's even split. Give fewer layers to a card on a slower slot.",
    "--max-num-batched-tokens 512": "Prefill chunk: 512 pipelines best on 3 stages (1024 and 2048 measured slower).",
    "--kv-cache-memory-bytes N": "Sizes the KV cache explicitly; slot auto-sizing leaves this much free (default 1.25 GiB, about 40k tokens).",
}


def _default_profile() -> str | None:
    from .expert_store import DEFAULT_SWAP_PROFILE

    return DEFAULT_SWAP_PROFILE if os.path.exists(DEFAULT_SWAP_PROFILE) else None


def architecture_of(gguf_path: str) -> str | None:
    """``general.architecture`` of the checkpoint, or None if it cannot be read."""
    try:
        from .gguf_file import GgufModel

        return GgufModel(gguf_path).meta.get("general.architecture")
    except Exception:  # a bad path is reported where the file is really opened
        return None


def apply(gguf_path: str, env=os.environ) -> list[str]:
    """Sets the architecture's defaults for every variable not already set; returns the names it set."""
    arch = architecture_of(gguf_path)
    if arch == "qwen4exp":
        applied = [k for k in QWEN4EXP if k not in env]
        for k in applied:
            env[k] = QWEN4EXP[k][0]
        if applied:
            logger.info(
                "pascal_gguf: qwen4exp defaults applied: %s",
                ", ".join(f"{k}={env[k]}" for k in applied),
            )
        return applied
    if arch != "ernie5_5":
        return []
    applied = [k for k in ERNIE55 if k not in env and k != "PASCAL_GGUF_SWAP_PROFILE"]
    for k in applied:
        env[k] = ERNIE55[k][0]
    profile = _default_profile()
    if profile and "PASCAL_GGUF_SWAP_PROFILE" not in env:
        env["PASCAL_GGUF_SWAP_PROFILE"] = profile
        applied.append("PASCAL_GGUF_SWAP_PROFILE")
    if applied:
        logger.info(
            "pascal_gguf: ernie5_5 defaults applied: %s",
            ", ".join(f"{k}={env[k]}" for k in applied),
        )
    return applied


def describe() -> str:
    rows = ["ernie5_5:"] + [f"{k}={v}\n    {doc}" for k, (v, doc) in ERNIE55.items()]
    rows += ["qwen4exp:"] + [f"{k}={v}\n    {doc}" for k, (v, doc) in QWEN4EXP.items()]
    rows += [f"{k}\n    {doc}" for k, doc in LAUNCH_NOTES.items()]
    return "\n".join(rows)


if __name__ == "__main__":
    print(describe())
