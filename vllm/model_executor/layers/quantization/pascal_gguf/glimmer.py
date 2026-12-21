# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load dense Muse Glimmer GGUF tensors directly into local TP shards."""

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearMethodBase

from . import mmvq_cuda, quants
from .gguf_file import GgufModel

logger = init_logger(__name__)


class CompactLinear(LinearMethodBase):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **kwargs,
    ):
        self.k = input_size_per_partition
        self.sizes = list(output_partition_sizes)
        self.parts = []

    def apply(self, layer, x, bias=None):
        outputs = [
            mmvq_cuda.dense_dp4a(getattr(layer, name), qt, x) for name, qt in self.parts
        ]
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        if bias is not None:
            out = out + bias
        return out.to(x.dtype)


def _neox(rows, head_dim):
    """Restore HF split-half Q/K order from GGML interleaved head rows."""
    return (
        rows.reshape(-1, head_dim // 2, 2, rows.shape[1])
        .transpose(1, 2)
        .reshape_as(rows)
    )


def _raw(t, device, start, n, col, k):
    rows, width = t.shape[-2:]
    if t.qtype not in mmvq_cuda.QTYPE_IDS:
        raise ValueError(f"Unsupported compact type {t.qtype}")
    fmt = quants.FORMATS[t.qtype]
    if (
        k % fmt.block_size
        or col % fmt.block_size
        or col + k > width
        or start + n > rows
    ):
        raise ValueError(f"Invalid block partition for {t.name}")
    off = quants.tensor_bytes(t.qtype, col)
    size = quants.tensor_bytes(t.qtype, k)
    src = t.raw().reshape(rows, -1)[start : start + n, off : off + size]
    return torch.from_numpy(np.array(src, copy=True, order="C")).to(device)


@torch.no_grad()
def load_glimmer(model, path, cfg):
    gg = GgufModel(path)
    tensors = gg.tensors
    device = model.model.norm.weight.device
    expected = {
        "block_count": cfg.num_hidden_layers,
        "embedding_length": cfg.hidden_size,
        "feed_forward_length": cfg.intermediate_size,
        "attention.head_count": cfg.num_attention_heads,
        "attention.head_count_kv": cfg.num_key_value_heads,
        "attention.key_length": cfg.head_dim,
        "attention.sliding_window": cfg.sliding_window,
    }
    for key, value in expected.items():
        if gg.meta.get("muse-glimmer." + key, value) != value:
            raise ValueError(f"GGUF and Hugging Face config disagree on {key}")

    def linear(layer, names, *, row=False, vocab=False):
        method = layer.quant_method
        rank = layer.tp_rank
        if len(names) != len(method.sizes):
            raise ValueError(f"Wrong output partitions for {names}: {method.sizes}")
        for idx, (name, n) in enumerate(zip(names, method.sizes)):
            t = tensors[name + ".weight"]
            rows, width = t.shape[-2:]
            k = method.k
            col = rank * k if row else 0
            start = 0 if row else rank * n
            count = n
            if vocab:
                start = layer.shard_indices.org_vocab_start_index
                count = layer.shard_indices.num_org_elements
                if rows != cfg.vocab_size:
                    raise ValueError("Incorrect output vocabulary size")
            elif rows != n * (1 if row else layer.tp_size):
                raise ValueError(f"Unexpected row count for {name}: {rows}, {n}")
            if width != k * (layer.tp_size if row else 1):
                raise ValueError(f"Unexpected width for {name}")
            raw = _raw(t, device, start, count, col, k)
            if name.endswith((".attn_q", ".attn_k")):
                raw = _neox(raw, cfg.head_dim)
            if count != n:
                raw = torch.nn.functional.pad(raw, (0, 0, 0, n - count))
            key = f"gguf_part_{idx}"
            layer.register_buffer(key, raw, persistent=False)
            method.parts.append((key, t.qtype))

    def norm(layer, name):
        t = tensors[name + ".weight"]
        if t.qtype != "F32":
            raise ValueError(f"Unsupported norm format {t.qtype}")
        w = torch.from_numpy(t.raw().view(np.float32).copy())
        # GGUF stores the effective scale including the sandwich norm offset.
        layer.weight.copy_(w - layer.weight_offset)

    emb = model.model.embed_tokens
    t = tensors["token_embd.weight"]
    if tuple(t.shape[-2:]) != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError("Incorrect embedding shape")
    fmt = quants.FORMATS[t.qtype]
    emb.weight.zero_()
    shard = emb.shard_indices
    for i in range(0, shard.num_org_elements, 1024):
        n = min(1024, shard.num_org_elements - i)
        raw = _raw(t, device, shard.org_vocab_start_index + i, n, 0, cfg.hidden_size)
        emb.weight[i : i + n].copy_(
            quants.dequantize(t.qtype, raw.view(-1, fmt.type_size)).view(n, -1)
        )
    norm(model.model.norm, "output_norm")
    linear(model.lm_head, ["output"], vocab=True)
    for i in range(model.model.start_layer, model.model.end_layer):
        block = model.model.layers[i]
        base = f"blk.{i}."
        for attr, key in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "post_attention_norm"),
            ("pre_feedforward_layernorm", "ffn_norm"),
            ("post_feedforward_layernorm", "post_ffw_norm"),
        ]:
            norm(getattr(block, attr), base + key)
        attn = block.self_attn
        # llama.cpp encodes the scaleless QK norms and query multiplier as
        # constant vectors. The HF module applies these operations itself.
        for kind, scale in (("q", attn.scale_query_by), ("k", 1.0)):
            t = tensors.get(base + f"attn_{kind}_norm.weight")
            if t is not None and (
                t.qtype != "F32"
                or t.n_elements != cfg.head_dim
                or not np.allclose(t.raw().view(np.float32), scale, rtol=1e-4)
            ):
                raise ValueError(f"Unsupported QK normalization in {t.name}")
        linear(attn.qkv_proj, [base + "attn_" + x for x in "qkv"])
        linear(attn.o_proj, [base + "attn_output"], row=True)
        linear(attn.output_gate_proj, [base + "attn_gate"])
        linear(block.mlp.gate_up_proj, [base + "ffn_gate", base + "ffn_up"])
        linear(block.mlp.down_proj, [base + "ffn_down"], row=True)
    logger.info("Loaded Muse Glimmer GGUF rank %d from %s", emb.tp_rank, path)
