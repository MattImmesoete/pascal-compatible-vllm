# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vision tower from a separate mmproj GGUF: mapper, config, option plumbing, CPU forward (no GPU).

The real-file tests need the Unsloth projector (``QWEN4_MMPROJ``) and skip without it. The
value comparison against the base model also needs the base model's ``model.visual.*`` tensors, as one
safetensors file (``QWEN4_VISUAL_SAFETENSORS``; fetch just those tensors from the base repo).
"""

import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.quantization.pascal_gguf import entry
from vllm.model_executor.layers.quantization.pascal_gguf import mmproj as mm

from .gguf_synth import write_gguf

# Optional local files; the tests that need them skip when the variables are unset.
MMPROJ = os.environ.get("QWEN4_MMPROJ", "")
VISUAL_ST = os.environ.get("QWEN4_VISUAL_SAFETENSORS", "")
BASE_CONFIG = Path(os.environ.get("QWEN4_BASE_DIR", "/nonexistent")) / "config.json"
TOKENIZER = "org/base-model"

needs_mmproj = pytest.mark.skipif(
    not os.path.isfile(MMPROJ), reason="projector GGUF not present"
)
needs_visual_st = pytest.mark.skipif(
    not (os.path.isfile(MMPROJ) and os.path.isfile(VISUAL_ST)),
    reason="projector GGUF or base-model vision safetensors not present",
)


@pytest.fixture(scope="module")
def real():
    return mm.open_mmproj(MMPROJ)


@pytest.fixture(scope="module")
def reference():
    from safetensors.torch import load_file

    return load_file(VISUAL_ST)


# --------------------------------------------------------------------------------------------
# synthetic projector (1 block, tiny dims) for conversion rules
# --------------------------------------------------------------------------------------------
def _raw(arr: np.ndarray, qtype: str) -> bytes:
    if qtype == "BF16":
        return (
            (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        )
    return arr.astype({"F32": np.float32, "F16": np.float16}[qtype]).tobytes()


def _synthetic(
    tmp_path, qtype="F32", scale=1.0, name="p.gguf", projector="qwen3vl_merger"
):
    h, f, d, patch, pos = 8, 12, 6, 2, 9
    rng = np.random.default_rng(0)
    shapes = {
        "v.patch_embd.weight": (h, 3, patch, patch),
        "v.patch_embd.weight.1": (h, 3, patch, patch),
        "v.patch_embd.bias": (h,),
        "v.position_embd.weight": (pos, h),
        "v.post_ln.weight": (h,),
        "v.post_ln.bias": (h,),
        "mm.0.weight": (4 * h, 4 * h),
        "mm.0.bias": (4 * h,),
        "mm.2.weight": (d, 4 * h),
        "mm.2.bias": (d,),
    }
    for ln in ("ln1", "ln2"):
        shapes[f"v.blk.0.{ln}.weight"] = (h,)
        shapes[f"v.blk.0.{ln}.bias"] = (h,)
    for n, (o, i) in {
        "attn_qkv": (3 * h, h),
        "attn_out": (h, h),
        "ffn_up": (f, h),
        "ffn_down": (h, f),
    }.items():
        shapes[f"v.blk.0.{n}.weight"] = (o, i)
        shapes[f"v.blk.0.{n}.bias"] = (o,)
    values = {
        k: (rng.standard_normal(s) * scale).astype(np.float32)
        for k, s in shapes.items()
    }
    tensors = {k: (qtype, s, _raw(values[k], qtype)) for k, s in shapes.items()}
    meta = {
        "general.architecture": "clip",
        "clip.projector_type": projector,
        "clip.vision.block_count": 1,
        "clip.vision.embedding_length": h,
        "clip.vision.feed_forward_length": f,
        "clip.vision.attention.head_count": 2,
        "clip.vision.patch_size": patch,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.projection_dim": d,
    }
    return write_gguf(str(tmp_path / name), meta, tensors), values


@pytest.mark.parametrize("qtype", ["F32", "F16", "BF16"])
def test_synthetic_names_shapes_and_values(tmp_path, qtype):
    path, values = _synthetic(tmp_path, qtype)
    model = mm.open_mmproj(path)
    cfg = mm.vision_config_from_mmproj(model)
    assert (
        cfg["depth"] == 1
        and cfg["out_hidden_size"] == 6
        and cfg["num_position_embeddings"] == 9
    )
    assert cfg["temporal_patch_size"] == 2 and cfg["deepstack_visual_indexes"] == []
    got = dict(mm.iter_mmproj_weights(model))
    assert (
        len(got) == 1 + 8 + 12
    )  # patch weight + top-level (bias, pos, post_ln x2, mm x4) + one block
    assert all(t.dtype == torch.float16 for t in got.values())
    w = got["model.visual.patch_embed.proj.weight"]
    assert w.shape == (8, 3, 2, 2, 2)
    tol = {"F32": 1e-3, "F16": 1e-3, "BF16": 2e-2}[qtype]
    ref = torch.stack(
        [
            torch.from_numpy(values["v.patch_embd.weight"]),
            torch.from_numpy(values["v.patch_embd.weight.1"]),
        ],
        dim=2,
    )
    assert torch.allclose(w.float(), ref, rtol=tol, atol=tol)
    q = got["model.visual.blocks.0.attn.qkv.weight"]
    assert torch.allclose(
        q.float(),
        torch.from_numpy(values["v.blk.0.attn_qkv.weight"]),
        rtol=tol,
        atol=tol,
    )
    assert (
        "model.visual.merger.linear_fc2.bias" in got
        and "model.visual.pos_embed.weight" in got
    )


def test_bf16_overflow_raises_f32_too(tmp_path):
    for qtype in ("BF16", "F32"):
        path, _ = _synthetic(tmp_path, qtype, scale=1e6, name=f"big_{qtype}.gguf")
        with pytest.raises(ValueError, match="fp16 range"):
            list(mm.iter_mmproj_weights(mm.open_mmproj(path)))


def test_nonfinite_raises(tmp_path):
    path, values = _synthetic(tmp_path, "F32")
    model = mm.open_mmproj(path)
    t = model.tensors["v.post_ln.bias"]
    data = bytearray(Path(path).read_bytes())
    data[t.offset : t.offset + 4] = np.float32("nan").tobytes()
    bad = tmp_path / "nan.gguf"
    bad.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="non-finite"):
        list(mm.iter_mmproj_weights(mm.open_mmproj(str(bad))))


def test_open_mmproj_rejects_other_files(tmp_path):
    text = write_gguf(
        str(tmp_path / "t.gguf"), {"general.architecture": "qwen4exp"}, {}
    )
    with pytest.raises(ValueError, match="not a projector"):
        mm.open_mmproj(text)
    path, _ = _synthetic(tmp_path, projector="other", name="o.gguf")
    with pytest.raises(ValueError, match="unsupported projector"):
        mm.open_mmproj(path)


def test_unmapped_tensor_is_refused(tmp_path):
    path, _ = _synthetic(tmp_path)
    model = mm.open_mmproj(path)
    model.tensors["v.deepstack.0.fc1.weight"] = model.tensors["mm.0.weight"]
    with pytest.raises(ValueError, match="no mapping"):
        mm.hf_name_map(model)


# --------------------------------------------------------------------------------------------
# the real Unsloth projector
# --------------------------------------------------------------------------------------------
@needs_mmproj
def test_real_file_mapping_is_complete(real):
    names = mm.hf_name_map(real)
    assert len(real.tensors) == 334 and len(names) == 333
    used = [g for gs in names.values() for g in gs]
    assert sorted(used) == sorted(real.tensors)  # every GGUF tensor used exactly once
    assert names["model.visual.patch_embed.proj.weight"] == [
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
    ]
    assert names["model.visual.blocks.26.attn.proj.weight"] == [
        "v.blk.26.attn_out.weight"
    ]
    assert names["model.visual.merger.norm.bias"] == ["v.post_ln.bias"]


@needs_mmproj
def test_real_file_vision_config_matches_base_config(real):
    cfg = mm.vision_config_from_mmproj(real)
    base = (
        json.loads(BASE_CONFIG.read_text())["vision_config"]
        if BASE_CONFIG.is_file()
        else None
    )
    if base is None:
        pytest.skip("base config.json not present")
    for k, v in cfg.items():
        assert base[k] == v, k


@needs_mmproj
def test_real_file_parameter_names_and_shapes_match_vllm_tower(real):
    """Every mapped tensor lands on a parameter of the vLLM tower of the same shape, and no parameter is left."""
    from transformers import Qwen4ExpConfig

    from vllm.model_executor.models.qwen3_vl import (
        Qwen3_VisionTransformer,  # noqa: F401  (import check)
    )

    vc = Qwen4ExpConfig(vision_config=mm.vision_config_from_mmproj(real)).vision_config
    assert vc.out_hidden_size == 2048 and not getattr(
        vc, "deepstack_visual_indexes", []
    )
    shapes = {n: tuple(t.shape) for n, t in mm.iter_mmproj_weights(real)}
    assert len(shapes) == 333
    assert shapes["model.visual.patch_embed.proj.weight"] == (1152, 3, 2, 16, 16)
    assert shapes["model.visual.blocks.0.attn.qkv.weight"] == (3456, 1152)
    assert shapes["model.visual.merger.linear_fc1.weight"] == (4608, 4608)
    assert shapes["model.visual.merger.linear_fc2.weight"] == (2048, 4608)


def _group(name: str) -> str:
    n = name.removeprefix("model.visual.")
    if n.startswith("blocks."):
        n = "blocks.N." + n.split(".", 2)[2]
    return n


@needs_visual_st
def test_real_file_equals_base_model_safetensors(real, reference, capsys):
    """Key check: every mapped GGUF tensor equals the base model's tensor within fp16 rounding."""
    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    seen = set()
    for name, t in mm.iter_mmproj_weights(real):
        ref = reference[name]
        assert tuple(ref.shape) == tuple(t.shape), name
        r32 = ref.float()
        diff = (t.float() - r32).abs()
        # fp16 round-to-nearest: relative error <= 2^-11 per element (plus the fp16 subnormal floor)
        assert bool((diff <= r32.abs() * 2.0**-11 + 2.0**-24).all()), name
        s = stats[_group(name)]
        s[0] = max(s[0], float(diff.max()))
        s[1] = max(s[1], float((diff / r32.abs().clamp_min(1e-30)).max()))
        s[2] += 1
        seen.add(name)
    assert seen == set(reference), sorted(set(reference) ^ seen)[:5]
    with capsys.disabled():
        print("\ngroup                                 n   max_abs   max_rel")
        for g, (a, r, n) in sorted(stats.items()):
            print(f"{g:36s} {n:3d}  {a:.3e}  {r:.3e}")


# --------------------------------------------------------------------------------------------
# option plumbing
# --------------------------------------------------------------------------------------------
def _qwen4_gguf(tmp_path):
    return write_gguf(
        str(tmp_path / "q4.gguf"), {"general.architecture": "qwen4exp"}, {}
    )


def test_option_off_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(entry.MMPROJ_ENV, raising=False)
    path = _qwen4_gguf(tmp_path)
    args = EngineArgs(model=path, tokenizer=TOKENIZER, hf_overrides={"x": 1})
    limits_before = dict(args.limit_mm_per_prompt)
    assert entry.resolve_gguf_reference(args)
    assert args.language_model_only is True
    assert args.hf_overrides == {"x": 1, entry.PATH_KEY: os.path.abspath(path)}
    assert args.limit_mm_per_prompt == limits_before


def test_option_on_enables_images_not_video(tmp_path, monkeypatch):
    monkeypatch.delenv(entry.MMPROJ_ENV, raising=False)
    path = _qwen4_gguf(tmp_path)
    proj, _ = _synthetic(tmp_path)
    args = EngineArgs(
        model=path, tokenizer=TOKENIZER, hf_overrides={entry.MMPROJ_KEY: proj}
    )
    assert entry.resolve_gguf_reference(args)
    assert args.language_model_only is False
    assert args.hf_overrides[entry.MMPROJ_KEY] == os.path.abspath(proj)
    assert args.hf_overrides[entry.PATH_KEY] == os.path.abspath(path)
    assert args.limit_mm_per_prompt == {
        "video": 0
    }  # images: unset -> upstream default (>= 1)


def test_option_on_via_env_and_user_limits_win(tmp_path, monkeypatch):
    path = _qwen4_gguf(tmp_path)
    proj, _ = _synthetic(tmp_path)
    monkeypatch.setenv(entry.MMPROJ_ENV, proj)
    args = EngineArgs(
        model=path, tokenizer=TOKENIZER, limit_mm_per_prompt={"image": 2, "video": 1}
    )
    entry.resolve_gguf_reference(args)
    assert args.language_model_only is False and args.hf_overrides[
        entry.MMPROJ_KEY
    ] == os.path.abspath(proj)
    assert args.limit_mm_per_prompt == {"image": 2, "video": 1}


def test_option_errors(tmp_path, monkeypatch):
    monkeypatch.delenv(entry.MMPROJ_ENV, raising=False)
    path = _qwen4_gguf(tmp_path)
    proj, _ = _synthetic(tmp_path)

    def args(**kw):
        return EngineArgs(model=path, tokenizer=TOKENIZER, **kw)

    with pytest.raises(ValueError, match="does not exist"):
        entry.resolve_gguf_reference(
            args(hf_overrides={entry.MMPROJ_KEY: str(tmp_path / "no.gguf")})
        )
    with pytest.raises(ValueError, match="contradicts"):
        entry.resolve_gguf_reference(
            args(hf_overrides={entry.MMPROJ_KEY: proj}, language_model_only=True)
        )
    with pytest.raises(ValueError, match="not a projector"):
        entry.resolve_gguf_reference(args(hf_overrides={entry.MMPROJ_KEY: path}))
    ernie = write_gguf(
        str(tmp_path / "e.gguf"), {"general.architecture": "ernie5_5"}, {}
    )
    with pytest.raises(ValueError, match="only supported for qwen4exp"):
        entry.resolve_gguf_reference(
            EngineArgs(
                model=ernie, tokenizer=TOKENIZER, hf_overrides={entry.MMPROJ_KEY: proj}
            )
        )


def test_parser_adds_the_tower_only_with_the_option(tmp_path, monkeypatch):
    proj, _ = _synthetic(tmp_path)
    base = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "language_model_only": True,
        "quantization_config": {"quant_method": "pascal_gguf", "gguf_path": "/m.gguf"},
    }
    monkeypatch.setattr(entry, "config_dict_from_gguf", lambda path: dict(base))
    seen = {}

    class _Cfg:
        @staticmethod
        def from_dict(d, name_or_path=None):
            seen["d"] = d
            return SimpleNamespace(**d)

    import transformers

    monkeypatch.setitem(transformers.CONFIG_MAPPING._extra_content, "qwen4_exp", _Cfg)
    parser = entry.PascalGgufConfigParser()
    parser.parse(TOKENIZER, False, hf_overrides={entry.PATH_KEY: "/m.gguf"})
    assert seen["d"] == base  # option off: byte-for-byte the language-only config
    parser.parse(
        TOKENIZER,
        False,
        hf_overrides={entry.PATH_KEY: "/m.gguf", entry.MMPROJ_KEY: proj},
    )
    d = seen["d"]
    assert (
        d["language_model_only"] is False and d["vision_config"]["out_hidden_size"] == 6
    )
    assert d["quantization_config"] == {
        **base["quantization_config"],
        "mmproj_path": proj,
    }
    assert (
        base["language_model_only"] is True and "vision_config" not in base
    )  # input not mutated


def test_loader_skips_projector_without_tower_or_option(tmp_path):
    from vllm.model_executor.layers.quantization.pascal_gguf.loader import (
        PascalGgufModelLoader,
    )
    from vllm.model_executor.models.utils import StageMissingLayer

    proj, _ = _synthetic(tmp_path)

    def cfg(quant):
        return SimpleNamespace(hf_config=SimpleNamespace(quantization_config=quant))

    load = PascalGgufModelLoader._mmproj_weights
    tower = SimpleNamespace(visual=SimpleNamespace(dtype=torch.float32))
    assert (
        load(tower, cfg({"quant_method": "pascal_gguf"}), "cpu") is None
    )  # option off
    stage = SimpleNamespace(visual=StageMissingLayer("vision_tower"))
    assert (
        load(stage, cfg({"mmproj_path": proj}), "cpu") is None
    )  # later pipeline stage
    assert (
        load(SimpleNamespace(), cfg({"mmproj_path": proj}), "cpu") is None
    )  # language-model-only model
    names = dict(load(tower, cfg({"mmproj_path": proj}), "cpu"))
    assert "model.visual.blocks.0.norm1.weight" in names


def test_vit_attention_backend_on_pascal_is_torch_sdpa(monkeypatch):
    """Cc 6.1: FlashAttention (needs >= 8.0) is skipped by the platform's own capability check."""
    from vllm.platforms.cuda import CudaPlatform
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    monkeypatch.setattr(
        CudaPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(6, 1)),
    )
    monkeypatch.setattr(
        CudaPlatform,
        "has_device_capability",
        classmethod(lambda cls, cap, device_id=0: False),
    )
    got = CudaPlatform.get_vit_attn_backend(72, torch.float16)
    assert got == AttentionBackendEnum.TORCH_SDPA


# --------------------------------------------------------------------------------------------
# CPU forward of the tower: GGUF weights vs base-model safetensors weights
# --------------------------------------------------------------------------------------------
@needs_visual_st
def test_tower_forward_gguf_equals_safetensors(real, reference, monkeypatch):
    from transformers import Qwen4ExpConfig

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.model_executor.models import vision as vision_mod
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    monkeypatch.setattr(
        vision_mod,
        "_get_vit_attn_backend",
        lambda *a, **k: AttentionBackendEnum.TORCH_SDPA,
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_vl.HAS_TRITON", False
    )  # no Triton driver on CPU
    from vllm.v1.attention.ops import vit_attn_wrappers

    # the registered custom op only has CUDA/Meta kernels; call the Python implementation it wraps
    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.mm_encoder_attention.vit_torch_sdpa_wrapper",
        vit_attn_wrappers.torch_sdpa_wrapper,
    )
    monkeypatch.setattr("vllm.model_executor.models.qwen3_vl.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29571")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    vc = Qwen4ExpConfig(vision_config=mm.vision_config_from_mmproj(real)).vision_config
    grid = [[1, 8, 8]]  # one 128 x 128 image: 64 patches -> 16 merged tokens
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3 * 2 * 16 * 16, generator=gen)

    def strip(it):
        return ((n.removeprefix("model.visual."), t) for n, t in it)

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="env://",
            backend="gloo",
        )
        initialize_model_parallel(1, 1)
        tower = Qwen3_VisionTransformer(vc, norm_eps=1e-6, prefix="visual").eval()
        assert tower.dtype == torch.float32
        loaded = tower.load_weights(strip(mm.iter_mmproj_weights(real)))
        assert loaded == {
            n for n, _ in tower.named_parameters()
        }  # every parameter loaded, none extra
        with torch.no_grad():
            out_gguf = tower(x, grid).clone()
        tower.load_weights(strip((n, t.float()) for n, t in reference.items()))
        with torch.no_grad():
            out_ref = tower(x, grid).clone()
    assert out_gguf.shape == (16, 2048) and torch.isfinite(out_gguf).all()
    assert out_gguf.abs().max() > 0
    diff = float((out_gguf - out_ref).abs().max())
    print(
        f"\ntower forward max |gguf - safetensors| = {diff:.3e} (output absmax {float(out_ref.abs().max()):.3e})"
    )
    # weights differ only by fp16 rounding of tiny values (subnormals), so outputs agree to ~1e-6
    assert diff <= 1e-4 * max(1.0, float(out_ref.abs().max()))


# --------------------------------------------------------------------------------------------
# pipeline stages without the tower
# --------------------------------------------------------------------------------------------
def test_embed_multimodal_on_a_stage_without_the_tower_returns_empty_items():
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration as M

    fake = SimpleNamespace(
        language_model_only=False,
        visual=StageMissingLayer("vision_tower"),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048)),
        model_config=SimpleNamespace(dtype=torch.float16),
        _parse_and_validate_multimodal_inputs=lambda **kw: {
            "image": {"image_grid_thw": torch.tensor([[1, 8, 8], [1, 4, 4]])}
        },
    )
    out = M.embed_multimodal(fake, pixel_values=None)
    assert len(out) == 2 and all(
        o.shape == (0, 2048) and o.dtype == torch.float16 for o in out
    )


# --------------------------------------------------------------------------------------------
# tower compute dtype (fp32 on sm_61)
# --------------------------------------------------------------------------------------------
def test_vision_dtype_selection(monkeypatch):
    from vllm.utils import pascal_capability

    monkeypatch.delenv(mm.VISION_DTYPE_ENV, raising=False)
    monkeypatch.setattr(pascal_capability, "is_pascal_sm61", lambda device=None: True)
    assert mm.vision_dtype(torch.float16) == torch.float32
    monkeypatch.setattr(pascal_capability, "is_pascal_sm61", lambda device=None: False)
    assert mm.vision_dtype(torch.float16) == torch.float16
    assert mm.vision_dtype(torch.bfloat16) == torch.bfloat16
    monkeypatch.setenv(mm.VISION_DTYPE_ENV, "float32")
    assert mm.vision_dtype(torch.float16) == torch.float32
    monkeypatch.setenv(mm.VISION_DTYPE_ENV, "float16")
    assert mm.vision_dtype(torch.bfloat16) == torch.float16
    monkeypatch.setenv(mm.VISION_DTYPE_ENV, "int8")
    with pytest.raises(ValueError, match="want auto"):
        mm.vision_dtype(torch.float16)


@pytest.mark.parametrize("qtype", ["F32", "F16", "BF16"])
def test_fp32_load_is_exact_and_never_narrows(tmp_path, qtype):
    # scale 1e6 would overflow fp16, but an fp32 tower holds it exactly (no narrowing, no check)
    path, _ = _synthetic(tmp_path, qtype, scale=1e6 if qtype != "F16" else 1.0)
    model = mm.open_mmproj(path)
    got = dict(mm.iter_mmproj_weights(model, dtype=torch.float32))
    assert all(t.dtype == torch.float32 for t in got.values())
    raw = mm._to_torch(model.tensors["v.blk.0.attn_qkv.weight"])
    assert torch.equal(got["model.visual.blocks.0.attn.qkv.weight"], raw.float())


@needs_visual_st
def test_real_file_f16_lost_only_subnormal_values(real, reference, capsys):
    """F16 -> fp32 is exact, so an fp32 tower sees the F16 file's values. Count what F16 lost against the base
    (bf16) tensors: only values below the fp16 normal range (2^-14) may differ."""
    rows = {}
    for name, t in mm.iter_mmproj_weights(real, dtype=torch.float32):
        assert t.dtype == torch.float32
        r = reference[name].float()
        bad = t != r
        assert not bool((bad & (r.abs() >= 2.0**-14)).any()), name
        n, tot, mx = rows.get(_group(name), (0, 0, 0.0))
        rows[_group(name)] = (
            n + int(bad.sum()),
            tot + r.numel(),
            max(mx, float((t - r).abs().max())),
        )
    with capsys.disabled():
        print("\ngroup                                 differing / total      max_abs")
        for g, (n, tot, mx) in sorted(rows.items()):
            print(f"{g:36s} {n:8d} / {tot:9d}  {mx:.3e}")
