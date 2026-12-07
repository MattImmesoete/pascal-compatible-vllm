# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vision tower of a streamed GGUF, read from a separate ``mmproj`` projector file.

llama.cpp-style GGUF releases ship the language model without its vision tower; the tower
is a second GGUF (``general.architecture == "clip"``, ``clip.projector_type ==
"qwen3vl_merger"``). This module turns that file into

* the ``vision_config`` of the model config (:func:`vision_config_from_mmproj`), and
* a stream of ``(Hugging Face name, tensor)`` pairs for the model's own
  ``load_weights`` (:func:`iter_mmproj_weights`), so the tower loads through the same
  ``model.visual.*`` -> ``visual.*`` mapper as a safetensors checkpoint.

The tower stays unquantized. F16, BF16 and F32 tensors are supported. The compute dtype is
chosen by :func:`vision_dtype`: fp32 on sm_61 (fp16 runs at 1/64 rate there; F16/BF16 -> fp32 is
exact), else the model dtype. Narrowing to fp16 raises on a value outside the fp16 range
instead of saturating.
"""

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import regex as re
import torch

from .gguf_file import GgufModel, GgufTensor

_PROJECTOR_TYPE = "qwen3vl_merger"
_FP16_MAX = 65504.0
_PATCH_SLICES = ("v.patch_embd.weight", "v.patch_embd.weight.1")  # temporal slices 0, 1

_TOP_MAP = {
    "v.patch_embd.bias": "model.visual.patch_embed.proj.bias",
    "v.position_embd.weight": "model.visual.pos_embed.weight",
    "v.post_ln.weight": "model.visual.merger.norm.weight",
    "v.post_ln.bias": "model.visual.merger.norm.bias",
    "mm.0.weight": "model.visual.merger.linear_fc1.weight",
    "mm.0.bias": "model.visual.merger.linear_fc1.bias",
    "mm.2.weight": "model.visual.merger.linear_fc2.weight",
    "mm.2.bias": "model.visual.merger.linear_fc2.bias",
}
_BLOCK_MAP = {
    "ln1": "norm1",
    "ln2": "norm2",
    "attn_qkv": "attn.qkv",
    "attn_out": "attn.proj",
    "ffn_up": "mlp.linear_fc1",
    "ffn_down": "mlp.linear_fc2",
}
_BLOCK_RE = re.compile(r"v\.blk\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$")
_HF_PATCH_WEIGHT = "model.visual.patch_embed.proj.weight"


def open_mmproj(path: str) -> GgufModel:
    """Opens and validates a Qwen3-VL-style projector GGUF.

    Raises:
        ValueError: If the file is not a ``clip`` GGUF with the ``qwen3vl_merger`` projector,
            or the tower has deepstack layers (not supported by this mapper).

    """
    model = GgufModel(path)
    arch = model.meta.get("general.architecture")
    if arch != "clip":
        raise ValueError(
            f"{path}: not a projector GGUF (general.architecture={arch!r}, want 'clip')"
        )
    ptype = model.meta.get("clip.projector_type")
    if ptype != _PROJECTOR_TYPE:
        raise ValueError(
            f"{path}: unsupported projector {ptype!r}, only {_PROJECTOR_TYPE!r} is supported"
        )
    if any(model.meta.get("clip.vision.is_deepstack_layers") or []):
        raise ValueError(f"{path}: deepstack projector layers are not supported")
    return model


def vision_config_from_mmproj(model: GgufModel) -> dict[str, Any]:
    """``vision_config`` (Qwen3-VL vision config keys) from the projector metadata."""
    m = model.meta
    try:
        return {
            "depth": int(m["clip.vision.block_count"]),
            "hidden_size": int(m["clip.vision.embedding_length"]),
            "intermediate_size": int(m["clip.vision.feed_forward_length"]),
            "num_heads": int(m["clip.vision.attention.head_count"]),
            "patch_size": int(m["clip.vision.patch_size"]),
            "spatial_merge_size": int(m["clip.vision.spatial_merge_size"]),
            "out_hidden_size": int(m["clip.vision.projection_dim"]),
            "in_channels": 3,
            "temporal_patch_size": len(_PATCH_SLICES),
            "num_position_embeddings": int(
                model.tensors["v.position_embd.weight"].shape[0]
            ),
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
        }
    except KeyError as e:
        raise ValueError(f"{model.files[0]}: projector metadata lacks {e}") from e


def hf_name_map(model: GgufModel) -> dict[str, list[str]]:
    """Hugging Face tensor name -> GGUF tensor name(s) feeding it, for every tensor.

    Raises:
        ValueError: If a GGUF tensor has no mapping, or a mapped tensor is missing.

    """
    depth = int(model.meta["clip.vision.block_count"])
    out: dict[str, list[str]] = {_HF_PATCH_WEIGHT: list(_PATCH_SLICES)}
    unmapped = []
    for name in model.tensors:
        if name in _PATCH_SLICES:
            continue
        if name in _TOP_MAP:
            out[_TOP_MAP[name]] = [name]
            continue
        m = _BLOCK_RE.match(name)
        if m and int(m.group(1)) < depth and m.group(2) in _BLOCK_MAP:
            out[
                f"model.visual.blocks.{m.group(1)}.{_BLOCK_MAP[m.group(2)]}.{m.group(3)}"
            ] = [name]
            continue
        unmapped.append(name)
    if unmapped:
        raise ValueError(
            f"{len(unmapped)} projector tensors have no mapping, e.g. {unmapped[:5]}"
        )
    expected = 1 + len(_TOP_MAP) + depth * len(_BLOCK_MAP) * 2
    if len(out) != expected:
        raise ValueError(
            f"projector has {len(out)} mapped tensors, expected {expected} for {depth} blocks"
        )
    missing = [g for gs in out.values() for g in gs if g not in model.tensors]
    if missing:
        raise ValueError(f"projector lacks tensors {missing[:5]}")
    return out


def _to_torch(t: GgufTensor) -> torch.Tensor:
    """Copies a plain (F32/F16/BF16) GGUF tensor into a torch tensor of its stored dtype."""
    raw = np.array(t.raw())  # private copy: the mapping is read-only
    if t.qtype == "F32":
        out = torch.from_numpy(raw.view(np.float32))
    elif t.qtype == "F16":
        out = torch.from_numpy(raw.view(np.float16))
    elif t.qtype == "BF16":
        out = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
    else:
        raise ValueError(
            f"{t.name}: projector tensors must be F32/F16/BF16, not {t.qtype}"
        )
    return out.reshape(t.shape)


VISION_DTYPE_ENV = "PASCAL_GGUF_VISION_DTYPE"
_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def vision_dtype(model_dtype: torch.dtype) -> torch.dtype:
    """Compute/resident dtype of the vision tower.

    ``$PASCAL_GGUF_VISION_DTYPE``: ``float32`` | ``float16`` | ``bfloat16`` | ``auto`` (default). ``auto`` is
    fp32 on compute capability (6, 1) (P40: ~12 TFLOPS fp32 vs ~0.2 fp16) and the model dtype elsewhere.

    Raises:
        ValueError: On an unknown value.

    """
    value = os.environ.get(VISION_DTYPE_ENV, "auto").strip().lower()
    if value == "auto":
        from vllm.utils.pascal_capability import is_pascal_sm61

        return torch.float32 if is_pascal_sm61() else model_dtype
    if value not in _DTYPES:
        raise ValueError(
            f"{VISION_DTYPE_ENV}={value!r}: want auto, float32, float16 or bfloat16"
        )
    return _DTYPES[value]


def to_dtype(
    t: GgufTensor,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """One projector tensor as ``dtype``.

    Raises:
        ValueError: If a source value does not fit the fp16 range when narrowing to fp16, or the
            source has NaN/Inf.

    """
    src = _to_torch(t)
    if src.dtype != dtype and dtype == torch.float16:
        f = src.float()
        if not bool(torch.isfinite(f).all()):
            raise ValueError(f"{t.name}: non-finite values in the projector tensor")
        peak = float(f.abs().max()) if f.numel() else 0.0
        if peak > _FP16_MAX:
            raise ValueError(
                f"{t.name}: |value| {peak:.6g} exceeds the fp16 range; refusing to saturate"
            )
    return src.to(device=device, dtype=dtype)


def iter_mmproj_weights(
    model: GgufModel,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Streams ``(model.visual.* name, ``dtype`` tensor)`` pairs, one tensor at a time.

    The two temporal slices of the patch embedding are stacked into the Conv3d weight
    ``[hidden, 3, 2, patch, patch]``.
    """
    for hf, ggufs in hf_name_map(model).items():
        tensors = [model.tensors[g] for g in ggufs]
        if len(tensors) == 1:
            out = to_dtype(tensors[0], device, dtype)
        else:
            out = torch.stack([to_dtype(t, device, dtype) for t in tensors], dim=2)
        for t in tensors:
            t.release_pages()
        yield hf, out
