# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``load_format="pascal_gguf"``: bounded-memory loader from GGUF.

Dense tensors are decoded in row chunks, inverse-transformed to the Hugging Face
layout and handed to the model's own ``load_weights`` (so qkv fusion, shared
experts, HC and the QSA indexer use the exact production code path). Routed
experts and the PLE n-gram table are NOT loaded: they stay memory-mapped in the
GGUF and are read on demand (:mod:`.expert_store`, :mod:`.runtime`).

Nothing is silently skipped: every GGUF tensor must be classified, and every model
parameter must be either loaded or in :data:`VIRTUAL_PARAM_SUFFIXES`.
"""

import itertools
import json
import os

import torch
from torch import nn

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

from .quant_config import PascalGgufConfig

logger = init_logger(__name__)


def _check_dense_quant_applied(rt, keep: frozenset[str]) -> None:
    """Refuses a load in which dense quantization is on, the checkpoint has Q8_0 decoder matrices, and no module kept
    any of them quantized (a name-mapping mismatch would otherwise only double the dense weights' memory).

    Raises:
        ValueError: In that case.

    """
    from .dense_quant import dense_quant_enabled

    if keep or not dense_quant_enabled():
        return
    eligible = [
        n
        for n, t in rt.model.tensors.items()
        if t.qtype == "Q8_0"
        and n.startswith("blk.")
        and len(t.shape) == 2
        and "_exps" not in n
    ]
    if eligible:
        raise ValueError(
            f"dense quantization is enabled and the GGUF has {len(eligible)} Q8_0 decoder matrices (e.g. "
            f"{eligible[0]}), but no module of the model kept any quantized; fix the name mapping or set "
            "PASCAL_GGUF_DENSE_QUANT=0"
        )


def _kept_quantized(model: nn.Module) -> frozenset[str]:
    """GGUF tensor names the model's dense-quant modules (linear layers, LM head) keep as codes + scales."""
    from .dense_quant import PascalGgufDenseLinearMethod

    return frozenset(
        g
        for mod in model.modules()
        if isinstance(getattr(mod, "quant_method", None), PascalGgufDenseLinearMethod)
        for g in mod.quant_method.gguf_names
    )


def _is_mtp_draft(model: nn.Module) -> bool:
    """The speculative MTP draft model (its predictor exposes ``mtp_start_layer_idx``)."""
    return hasattr(getattr(model, "model", None), "mtp_start_layer_idx")


@register_model_loader("pascal_gguf")
class PascalGgufModelLoader(BaseModelLoader):
    """Loads a GGUF checkpoint of a supported architecture without materializing expert weights."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        self.report: dict = {}

    def download_model(self, model_config: ModelConfig) -> None:
        return

    @staticmethod
    def _quant_config(model_config: ModelConfig) -> PascalGgufConfig:
        qc = getattr(model_config.hf_config, "quantization_config", None)
        if not isinstance(qc, dict):
            raise ValueError("pascal_gguf needs config.json quantization_config")
        return PascalGgufConfig.from_config(qc)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        qc = self._quant_config(model_config)
        if qc.is_glimmer:
            from .glimmer import load_glimmer

            load_glimmer(model, qc.gguf_path, model_config.hf_text_config)
            return
        rt = qc.runtime()
        arch = rt.arch
        text_cfg = arch.check_config(rt.model, model_config.hf_text_config)
        if _is_mtp_draft(model):
            self._load_mtp_draft(model, rt, text_cfg)
            return
        ledger = arch.classify(rt.model, text_cfg["num_hidden_layers"])
        device = next(model.parameters()).device
        before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        keep = _kept_quantized(model)
        _check_dense_quant_applied(rt, keep)
        if keep:
            from .dense_quant import QTYPE_GROUP

            fp16_bytes = sum(rt.model.tensors[g].n_elements * 2 for g in keep)
            q_bytes = sum(
                rt.model.tensors[g].n_elements
                * (
                    1
                    + (2 if QTYPE_GROUP[rt.model.tensors[g].qtype] == 32 else 4)
                    / QTYPE_GROUP[rt.model.tensors[g].qtype]
                )
                for g in keep
            )
            logger.info(
                "pascal_gguf dense quant: %d tensors kept as int8+scale on this rank; "
                "predicted weight saving %.3f GiB (%.3f -> %.3f GiB)",
                len(keep),
                (fp16_bytes - q_bytes) / 2**30,
                fp16_bytes / 2**30,
                q_bytes / 2**30,
            )
        weights = arch.iter_dense(
            rt.model, text_cfg, device, ledger, keep_quantized=keep
        )
        mmproj = self._mmproj_weights(model, model_config, device)
        if mmproj is not None:
            weights = itertools.chain(weights, mmproj)
        loaded = model.load_weights(weights)
        if loaded is None:
            raise RuntimeError("model.load_weights did not report loaded parameters")
        params = {n for n, _ in model.named_parameters()}
        if keep:  # dense quant on: the Q8_0 token embedding stays quantized too (bit-identical lookup; D3-4 item 4a)
            from .dense_quant import quantize_token_embedding

            freed = quantize_token_embedding(model, rt.model, device)
            if freed:
                logger.info(
                    "pascal_gguf dense quant: token embedding kept as int8+scale (%.3f GiB freed)",
                    freed,
                )
        missing = sorted(
            n
            for n in params - set(loaded)
            if not (
                arch.virtual_param_suffixes and n.endswith(arch.virtual_param_suffixes)
            )
        )
        if missing:
            raise ValueError(
                f"{len(missing)} model parameters were not loaded from the GGUF, "
                f"e.g. {missing[:5]}"
            )
        self.report = {
            "gguf": rt.path,
            "tensors_total": ledger.total(),
            "dense_loaded": len(ledger.dense),
            "dense_kept_quantized": len(keep),
            "expert_tensors_backing_store": len(ledger.expert),
            "ple_table": ledger.ple_table,
            "ignored": ledger.ignored,
            "model_params": len(params),
            "virtual_params": sorted(
                n
                for n in params
                if arch.virtual_param_suffixes
                and n.endswith(arch.virtual_param_suffixes)
            ),
            "expert_compact_bytes": rt.store.compact_bytes(),
            "device_bytes_after_load": (
                torch.cuda.memory_allocated(device) - before
                if device.type == "cuda"
                else None
            ),
        }
        logger.info("pascal_gguf load report: %s", json.dumps(self.report))
        path = os.environ.get("PASCAL_GGUF_LEDGER")
        if path:
            with open(path, "w") as f:
                json.dump(self.report, f, indent=1)

    @staticmethod
    def _mmproj_weights(model: nn.Module, model_config: ModelConfig, device):
        """The vision tower's weights from the projector GGUF, or None when none are to be loaded: the option is
        off, or this pipeline stage holds no tower (it lives on the first stage, where the encoder runs)."""
        quant = getattr(model_config.hf_config, "quantization_config", None)
        path = quant.get("mmproj_path") if isinstance(quant, dict) else None
        if not path:
            return None
        from vllm.model_executor.models.utils import StageMissingLayer

        visual = getattr(model, "visual", None)
        if visual is None or isinstance(visual, StageMissingLayer):
            logger.info(
                "pascal_gguf: no vision tower on this rank; projector %s not loaded",
                path,
            )
            return None
        from .mmproj import iter_mmproj_weights, open_mmproj

        dtype = (
            visual.dtype
        )  # the tower's resident dtype (fp32 on sm_61, see vision_dtype)
        logger.info("pascal_gguf: loading the vision tower (%s) from %s", dtype, path)
        return iter_mmproj_weights(open_mmproj(path), device, dtype)

    def _load_mtp_draft(self, model: nn.Module, rt, text_cfg: dict) -> None:
        """Loads the MTP head stored in the GGUF into the draft model; its routed experts stay in the expert store."""
        arch = rt.arch
        if not hasattr(arch, "iter_mtp"):
            raise ValueError(
                f"{arch.name}: this GGUF architecture has no MTP draft support"
            )
        device = next(model.parameters()).device
        loaded = model.load_weights(
            arch.iter_mtp(
                rt.model, text_cfg, device, keep_quantized=_kept_quantized(model)
            )
        )
        if loaded is None:
            raise RuntimeError("model.load_weights did not report loaded parameters")
        params = {n for n, _ in model.named_parameters()}
        missing = sorted(params - set(loaded))
        if missing:
            raise ValueError(
                f"{len(missing)} MTP draft parameters were not loaded from the GGUF, e.g. {missing[:5]}"
            )
        self.report = {"gguf": rt.path, "mtp_draft_params": len(params)}
        logger.info("pascal_gguf MTP draft load report: %s", json.dumps(self.report))
