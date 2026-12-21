# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve a streamed-GGUF checkpoint by its file path, as upstream vLLM serves a GGUF.

    vllm serve /models/ERNIE-5.5-Flash-Preview-IQ3_XXS-00001-of-00005.gguf \\
        --tokenizer baidu/ERNIE-5.5-Flash-Preview -pp 3 --max-model-len 32768

This follows the convention of the out-of-tree ``vllm-gguf-plugin``: the weights come
from the GGUF, and the tokenizer, chat template and ``generation_config.json`` from the
base model given by ``--tokenizer`` (or ``--hf-config-path``). The streamed expert models build
their config from GGUF metadata. Dense Muse Glimmer uses the matching HF
architecture config and replaces its quantization settings with the GGUF path.
Unknown architectures are left untouched for other loaders.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.transformers_utils.config import register_config_parser
from vllm.transformers_utils.config_parser_base import ConfigParserBase

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.engine.arg_utils import EngineArgs

logger = logging.getLogger(__name__)

FORMAT = "pascal_gguf"

# GGUF ``general.architecture`` values whose adapter implements build_outer_config.
CONFIG_FROM_GGUF = ("ernie5_5", "qwen4exp")

# Flat hf_overrides key that carries the GGUF path to the config parser (nested dict
# overrides are applied after parsing, so they cannot carry it).
PATH_KEY = "pascal_gguf_path"
# Same mechanism for the optional vision projector GGUF (``--hf-overrides '{"pascal_gguf_mmproj": "<file>"}'``);
# ``$PASCAL_GGUF_MMPROJ`` names it too. Absent: the language-model-only path is unchanged.
MMPROJ_KEY = "pascal_gguf_mmproj"
MMPROJ_ENV = "PASCAL_GGUF_MMPROJ"


class DraftConfigOverride:
    """``hf_overrides`` of the speculative (MTP) draft of a GGUF served by path.

    Upstream passes only callable overrides on to the draft ``ModelConfig``, so the dict
    that carries the GGUF path to :meth:`PascalGgufConfigParser.parse` would be dropped
    and the draft config could not be read. This callable carries the path and applies the
    draft transform; it stays picklable (the draft config is sent to the engine processes).
    """

    def __init__(self, gguf_path: str):
        setattr(self, PATH_KEY, gguf_path)

    def __call__(self, hf_config):
        from vllm.config.speculative import SpeculativeConfig

        return SpeculativeConfig.hf_config_override(hf_config)


# Engine arguments the reference launch needs, applied when the user left them unset.
#   prefix caching: off by default. Opt-in is checked for Qwen4 (docs/features/pascal_gguf_qwen4.md), but with
#     it an exhausted KV cache preempts far more often; not checked for ERNIE or with speculative decoding.
#   512-token prefill chunks: chunks of one prompt overlap across pipeline stages
#     (ERNIE on three stages and Qwen4 on two measured fastest at 512) and fit the
#     activation peak of a 24 GB card. Qwen4 on one card keeps vLLM's own default
#     (no second stage to overlap with; smaller chunks only lower tokens per expert).
#   no torch.compile, CUDA graphs for decode only: the decode graph is broken at the
#     host-driven expert call (segmented graph), which torch.compile cannot trace.
PREFIX_CACHING = False
MAX_NUM_BATCHED_TOKENS = 512
COMPILATION_MODE = "NONE"
CUDAGRAPH_MODE = "FULL_DECODE_ONLY"


def gguf_architecture(path: Any) -> str | None:
    """``general.architecture`` of a local ``.gguf`` file, or None for anything else."""
    if not isinstance(path, (str, Path)) or not str(path).endswith(".gguf"):
        return None
    if not os.path.isfile(path):
        return None
    from .gguf_file import read_metadata_key

    try:
        arch = read_metadata_key(str(path), "general.architecture")
    except (OSError, ValueError):
        return None
    return arch if isinstance(arch, str) else None


@functools.lru_cache(maxsize=2)
def config_dict_from_gguf(gguf_path: str) -> dict[str, Any]:
    """The ``config.json`` contents that serve ``gguf_path`` (cached per process)."""
    from .arch import get_arch
    from .gguf_file import GgufModel

    model = GgufModel(gguf_path)
    arch = get_arch(model)
    if not hasattr(arch, "build_outer_config"):
        raise ValueError(
            f"{gguf_path}: architecture {model.meta.get('general.architecture')!r} "
            "cannot build its config from the GGUF; pass a model directory instead"
        )
    return arch.build_outer_config(model, gguf_path)


@register_config_parser(FORMAT)
class PascalGgufConfigParser(ConfigParserBase):
    """Model config built from GGUF metadata.

    The GGUF path travels in ``hf_overrides[PATH_KEY]`` (set by
    :func:`resolve_gguf_reference`), because ``model`` is the base repository that also
    provides the tokenizer and generation config.
    """

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, Any]:
        overrides = kwargs.get("hf_overrides")
        if isinstance(overrides, dict):
            gguf_path = overrides.get(PATH_KEY)
        else:  # the speculative draft's callable override (DraftConfigOverride)
            gguf_path = getattr(overrides, PATH_KEY, None)
        if not gguf_path:
            # OSError: try_get_generation_config treats it as "no config here"
            raise FileNotFoundError(
                f"config_format={FORMAT!r} needs the GGUF path; serve the .gguf file "
                "directly (vllm serve <file>.gguf --tokenizer <base model>)"
            )
        from vllm.transformers_utils.config import _CONFIG_REGISTRY

        config_dict = dict(config_dict_from_gguf(gguf_path))
        mmproj = overrides.get(MMPROJ_KEY) if isinstance(overrides, dict) else None
        if mmproj:
            config_dict = _with_vision_tower(config_dict, str(mmproj))
        model_type = config_dict["model_type"]
        if model_type in _CONFIG_REGISTRY:
            config_cls = _CONFIG_REGISTRY[model_type]
        else:  # a model type transformers ships (qwen4_exp)
            from transformers import CONFIG_MAPPING

            config_cls = CONFIG_MAPPING[model_type]
        config = config_cls.from_dict(config_dict, name_or_path=str(model))
        return config_dict, config


def _with_vision_tower(config_dict: dict[str, Any], mmproj: str) -> dict[str, Any]:
    """``config_dict`` extended with the vision tower described by the projector GGUF."""
    from .mmproj import open_mmproj, vision_config_from_mmproj

    config_dict = dict(config_dict)
    config_dict["vision_config"] = vision_config_from_mmproj(open_mmproj(mmproj))
    config_dict["language_model_only"] = False
    config_dict["quantization_config"] = {
        **config_dict["quantization_config"],
        "mmproj_path": mmproj,
    }
    return config_dict


def resolve_gguf_reference(args: EngineArgs) -> bool:
    """Rewrites engine args that name a supported ``.gguf`` file; returns whether it did.

    ``model`` becomes the base repository (``--hf-config-path``, else ``--tokenizer``),
    ``model_weights`` the GGUF; ``load_format`` and ``config_format`` become
    ``pascal_gguf`` if they were ``auto``; the served name stays the path the user gave.
    Idempotent: a second call sees a non-GGUF ``model`` and returns False.

    Raises:
        ValueError: If no base repository is given, or an explicit load or config
            format other than ``pascal_gguf`` was requested for this file.

    """
    arch = gguf_architecture(args.model)
    if arch != "muse-glimmer" and arch not in CONFIG_FROM_GGUF:
        return False
    gguf_path = os.path.abspath(str(args.model))
    source = args.hf_config_path or args.tokenizer
    if not source or gguf_architecture(source) is not None:
        raise ValueError(
            f"{args.model} is a {arch} GGUF: also pass --tokenizer with the base model "
            "(a Hugging Face repo id or a directory holding its tokenizer.json, chat "
            "template and generation_config.json)"
        )
    if arch == "muse-glimmer":
        if args.load_format not in ("auto", FORMAT) or args.config_format != "auto":
            raise ValueError(
                "Muse Glimmer GGUF needs automatic config and load formats"
            )
        if callable(args.hf_overrides) or args.model_weights:
            raise ValueError("Use a single GGUF source with dictionary overrides")
        args.load_format = FORMAT
        args.model_weights = gguf_path
        args.hf_overrides = {
            **(args.hf_overrides or {}),
            "quantization_config": {"quant_method": FORMAT, "gguf_path": gguf_path},
        }
        args.language_model_only = True
        args.served_model_name = args.served_model_name or str(args.model)
        args.tokenizer = args.tokenizer or source
        args.model = source
        args.hf_config_path = None
        logger.info("Loading Muse Glimmer GGUF %s with HF config %s", gguf_path, source)
        return True
    for name in ("load_format", "config_format"):
        value = getattr(args, name)
        if value == "auto":
            setattr(args, name, FORMAT)
        elif value != FORMAT:
            raise ValueError(
                f"{args.model}: --{name.replace('_', '-')} {value} cannot load a {arch} GGUF; leave it at auto"
            )
    overrides = args.hf_overrides
    if callable(overrides):
        raise ValueError(f"{args.model}: hf_overrides must be a dict for a GGUF file")
    args.hf_overrides = {**(overrides or {}), PATH_KEY: gguf_path}
    mmproj = _resolve_mmproj(args, arch)
    if not args.served_model_name:
        args.served_model_name = str(args.model)
    args.model_weights = args.model_weights or gguf_path
    if arch == "qwen4exp" and not mmproj and not args.language_model_only:
        # the GGUF holds the language model only (the vision tower ships as a separate mmproj file)
        args.language_model_only = True
    if not args.tokenizer:
        args.tokenizer = source
    args.model = source
    args.hf_config_path = None
    logger.info(
        "Serving %s GGUF %s with config/tokenizer from %s", arch, gguf_path, source
    )
    return True


def _resolve_mmproj(args: EngineArgs, arch: str) -> str | None:
    """Validates the projector GGUF named by ``hf_overrides`` or ``$PASCAL_GGUF_MMPROJ`` and records its
    absolute path in ``args.hf_overrides``; returns it (None when the option is off).

    Image input is then enabled (the language-model-only default is not applied) and video stays disabled
    unless ``--limit-mm-per-prompt`` names it.

    Raises:
        ValueError: If the architecture has no vision support, the file is missing or not a supported
            projector, or ``--language-model-only`` contradicts it.

    """
    from .mmproj import open_mmproj

    overrides = args.hf_overrides if isinstance(args.hf_overrides, dict) else {}
    path = overrides.get(MMPROJ_KEY) or os.environ.get(MMPROJ_ENV)
    if not path:
        return None
    if arch != "qwen4exp":
        raise ValueError(
            f"a vision projector is only supported for qwen4exp GGUFs, not {arch}"
        )
    if args.language_model_only:
        raise ValueError(
            "--language-model-only contradicts a vision projector (pascal_gguf_mmproj)"
        )
    path = os.path.abspath(str(path))
    if not os.path.isfile(path):
        raise ValueError(f"vision projector {path} does not exist")
    open_mmproj(path)
    args.hf_overrides = {**args.hf_overrides, MMPROJ_KEY: path}
    limits = dict(args.limit_mm_per_prompt or {})
    limits.setdefault("video", 0)
    args.limit_mm_per_prompt = limits
    logger.info(
        "Vision projector %s enabled (images only unless --limit-mm-per-prompt says otherwise)",
        path,
    )
    return path


def _gguf_path(model_config: ModelConfig) -> str | None:
    quant = getattr(model_config.hf_config, "quantization_config", None)
    if isinstance(quant, dict) and quant.get("quant_method") == FORMAT:
        return quant.get("gguf_path")
    return None


def apply_engine_defaults(args: EngineArgs, model_config: ModelConfig) -> list[str]:
    """Fills the engine arguments the streamed-GGUF path needs where the user left them unset.

    Applies to checkpoints whose architecture is in :data:`CONFIG_FROM_GGUF` (whether
    served by file path or by a model directory). Returns the names it set.
    """
    gguf_path = _gguf_path(model_config)
    if gguf_path is None or gguf_architecture(gguf_path) not in CONFIG_FROM_GGUF:
        return []
    applied: list[str] = []
    if args.enable_prefix_caching is None:
        args.enable_prefix_caching = PREFIX_CACHING
        applied.append("enable_prefix_caching=False")
    elif args.enable_prefix_caching:
        logger.warning(
            "Prefix caching is experimental on the streamed-GGUF path (checked for Qwen4 without "
            "speculative decoding). When the KV cache runs out it preempts far more often; "
            "see docs/features/pascal_gguf_qwen4.md"
        )
    arch = gguf_architecture(gguf_path)
    if args.max_num_batched_tokens is None and (
        arch != "qwen4exp" or args.pipeline_parallel_size > 1
    ):
        args.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS
        applied.append(f"max_num_batched_tokens={args.max_num_batched_tokens}")
    applied += _apply_compilation_defaults(args)
    applied += _apply_nccl_defaults(args)
    if applied:
        logger.info(
            "Streamed-GGUF engine defaults (override on the command line): %s",
            ", ".join(applied),
        )
    return applied


def _apply_compilation_defaults(args: EngineArgs) -> list[str]:
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )

    cc = args.compilation_config
    if isinstance(cc, dict):
        cc = args.compilation_config = CompilationConfig(**cc)
    applied: list[str] = []
    if cc.mode is None:
        cc.mode = CompilationMode[COMPILATION_MODE]
        applied.append(f"compilation mode={COMPILATION_MODE}")
    if cc.cudagraph_mode is None:
        cc.cudagraph_mode = CUDAGraphMode[CUDAGRAPH_MODE]
        applied.append(f"cudagraph_mode={CUDAGRAPH_MODE}")
    return applied


def _apply_nccl_defaults(args: EngineArgs) -> list[str]:
    """NCCL_P2P_DISABLE=1 for multi-GPU runs with a Pascal card, if unset.

    Peer-to-peer copies between Tesla P40s return zeros; NCCL then goes through host
    memory. Workers are started after this, so they inherit the variable.
    """
    if "NCCL_P2P_DISABLE" in os.environ:
        return []
    if args.pipeline_parallel_size * args.tensor_parallel_size <= 1:
        return []
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return []
    try:
        caps = [
            current_platform.get_device_capability(i)
            for i in range(current_platform.device_count())
        ]
    except (
        Exception
    ):  # capability unknown: leave NCCL alone, the doc names the variable
        return []
    if not any(c is not None and c.major == 6 for c in caps):
        return []
    os.environ["NCCL_P2P_DISABLE"] = "1"
    return ["NCCL_P2P_DISABLE=1"]
