# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF -> Hugging Face tensor mapping for Qwen4Exp (inverse of llama.cpp's converter).

Every transform below inverts a step of ``llama.cpp/conversion/qwen4exp.py`` /
``qwen.py``: GDN V-head reordering, ``A_log -> -exp``, norm ``+1``, conv1d
squeeze, indexer q/k split. Every GGUF tensor is classified exactly once as
``dense`` (emitted under an HF name), ``expert`` (routed-expert backing store),
``ple_table`` (host PLE table) or ``ignored`` (with a reason); anything else raises.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import regex as re
import torch

from .gguf_file import GgufModel, GgufTensor
from .quants import FORMATS, dequantize

LM = "model.language_model."
_ROW_CHUNK_BYTES = 64 << 20

# (gguf suffix after "blk.N.") -> (hf suffix after "layers.N.", transform)
_LAYER_MAP = {
    "attn_qkv.weight": ("linear_attn.in_proj_qkv.weight", "qkv"),
    "attn_gate.weight": ("linear_attn.in_proj_z.weight", "v_rows_d"),
    "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "v_rows_1"),
    "ssm_beta.weight": ("linear_attn.in_proj_b.weight", "v_rows_1"),
    "ssm_conv1d.weight": ("linear_attn.conv1d.weight", "conv"),
    "ssm_a": ("linear_attn.A_log", "a_log"),
    "ssm_dt.bias": ("linear_attn.dt_bias", "v_vec"),
    "ssm_norm.weight": ("linear_attn.norm.weight", "id"),
    "ssm_out.weight": ("linear_attn.out_proj.weight", "out_cols"),
    "attn_q.weight": ("self_attn.q_proj.weight", "id"),
    "attn_k.weight": ("self_attn.k_proj.weight", "id"),
    "attn_v.weight": ("self_attn.v_proj.weight", "id"),
    "attn_output.weight": ("self_attn.o_proj.weight", "id"),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", "norm"),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", "norm"),
    "indexer.q_norm.weight": ("self_attn.indexer.q_layernorm.weight", "norm"),
    "indexer.k_norm.weight": ("self_attn.indexer.k_layernorm.weight", "norm"),
    "ffn_gate_inp.weight": ("mlp.gate.weight", "id"),
    "ffn_gate_inp_shexp.weight": ("mlp.shared_expert_gate.weight", "gate_row"),
    "ffn_gate_shexp.weight": ("mlp.shared_expert.gate_proj.weight", "id"),
    "ffn_up_shexp.weight": ("mlp.shared_expert.up_proj.weight", "id"),
    "ffn_down_shexp.weight": ("mlp.shared_expert.down_proj.weight", "id"),
    "hc_attn_norm.weight": ("attn_hyper_connection.hc_norm.weight", "norm"),
    "hc_attn_down.weight": ("attn_hyper_connection.input_mix_weight_down.weight", "id"),
    "hc_attn_up.weight": ("attn_hyper_connection.input_mix_weight_up.weight", "id"),
    "hc_attn_inject.weight": ("attn_hyper_connection.block_inject_weight.weight", "id"),
    "hc_ffn_norm.weight": ("mlp_hyper_connection.hc_norm.weight", "norm"),
    "hc_ffn_down.weight": ("mlp_hyper_connection.input_mix_weight_down.weight", "id"),
    "hc_ffn_up.weight": ("mlp_hyper_connection.input_mix_weight_up.weight", "id"),
    "hc_ffn_inject.weight": ("mlp_hyper_connection.block_inject_weight.weight", "id"),
    "ple_key.weight": ("ple.key_proj.weight", "id"),
    "ple_value.weight": ("ple.value_proj.weight", "id"),
    "ple_conv1d.weight": ("ple.conv1d.weight", "ple_conv"),
    "ple_norm_key.weight": ("ple.norm_key.weight", "norm"),
    "ple_norm_query.weight": ("ple.norm_query.weight", "norm"),
    "ple_norm_conv.weight": ("ple.norm_conv.weight", "norm"),
}
_TOP_MAP = {
    "token_embd.weight": (LM + "embed_tokens.weight", "id"),
    "output.weight": ("lm_head.weight", "id"),
    "output_hc_norm.weight": (LM + "hyper_connection_mixer.hc_norm.weight", "norm"),
    "output_hc_down.weight": (
        LM + "hyper_connection_mixer.input_mix_weight_down.weight",
        "id",
    ),
    "output_hc_up.weight": (
        LM + "hyper_connection_mixer.input_mix_weight_up.weight",
        "id",
    ),
}
# Shared-input merges of newer converters (llama.cpp conversion/qwen4exp.py _SHARED_INPUT_MERGES, the Qwen4
# release GGUFs): one weight [a | b] written after each part's own transform. Merged suffix -> (a, b, metadata
# key giving b's row count; an int is a fixed count). Split back into the two tensors the map above knows.
_MERGED = {
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight", "ssm.inner_size"),
    "ssm_beta_alpha.weight": (
        "ssm_beta.weight",
        "ssm_alpha.weight",
        "ssm.time_step_rank",
    ),
    "hc_attn_down_inject.weight": (
        "hc_attn_down.weight",
        "hc_attn_inject.weight",
        "hyper_connection.count",
    ),
    "hc_ffn_down_inject.weight": (
        "hc_ffn_down.weight",
        "hc_ffn_inject.weight",
        "hyper_connection.count",
    ),
}
_EXPERT_RE = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
_LAYER_RE = re.compile(r"blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class Gdn:
    """Gated-delta-net head geometry needed to undo the V-head reorder."""

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int

    @property
    def v_per_k(self) -> int:
        return self.num_v_heads // self.num_k_heads


def gdn_from_config(text_cfg: dict) -> Gdn:
    """Builds :class:`Gdn` from a synthesized text config."""
    return Gdn(
        text_cfg["linear_num_key_heads"],
        text_cfg["linear_num_value_heads"],
        text_cfg["linear_key_head_dim"],
        text_cfg["linear_value_head_dim"],
    )


def reorder_v(t: torch.Tensor, dim: int, g: Gdn, d: int) -> torch.Tensor:
    """HF (grouped by K head) -> GGUF (tiled). Test oracle for :func:`unreorder_v`."""
    shape = list(t.shape)
    new = shape[:dim] + [g.num_k_heads, g.v_per_k, d] + shape[dim + 1 :]
    return t.reshape(new).transpose(dim, dim + 1).contiguous().reshape(shape)


def unreorder_v(t: torch.Tensor, dim: int, g: Gdn, d: int) -> torch.Tensor:
    """GGUF (tiled) -> HF (grouped by K head)."""
    shape = list(t.shape)
    new = shape[:dim] + [g.v_per_k, g.num_k_heads, d] + shape[dim + 1 :]
    return t.reshape(new).transpose(dim, dim + 1).contiguous().reshape(shape)


def load_tensor(
    t: GgufTensor, device: torch.device, out_dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """Decodes a stored tensor to ``out_dtype`` in bounded row chunks.

    Unquantized F32/BF16/F16 tensors are returned as float32 (the parameter's own
    copy performs the single narrowing); quantized tensors are decoded in fp32 and
    rounded once to ``out_dtype``.
    """
    fmt = FORMATS[t.qtype]
    raw = t.raw()
    if fmt.plain_dtype is not None:
        blocks = torch.from_numpy(raw.copy()).reshape(-1, fmt.type_size)
        return dequantize(t.qtype, blocks).reshape(t.shape).to(device)
    shape = t.shape
    k = shape[-1]
    rows = t.n_elements // k
    row_bytes = k // fmt.block_size * fmt.type_size
    step = max(1, _ROW_CHUNK_BYTES // row_bytes)
    out = torch.empty(rows, k, dtype=out_dtype, device=device)
    mat = raw.reshape(rows, row_bytes)
    for r0 in range(0, rows, step):
        chunk = torch.from_numpy(mat[r0 : r0 + step].copy()).to(device)
        blocks = chunk.reshape(-1, fmt.type_size)
        out[r0 : r0 + step] = dequantize(t.qtype, blocks, out_dtype).reshape(-1, k)
    return out.reshape(shape)


def _apply(
    kind: str, x: torch.Tensor, g: Gdn, n_indexer_q_rows: int = 0
) -> torch.Tensor:
    if kind == "id":
        return x
    if kind == "norm":
        return x.float() - 1.0
    if kind == "qkv":
        qk = 2 * g.num_k_heads * g.head_k_dim
        return torch.cat([x[:qk], unreorder_v(x[qk:], 0, g, g.head_v_dim)], 0)
    if kind == "v_rows_d":
        return unreorder_v(x, 0, g, g.head_v_dim)
    if kind == "v_rows_1":
        return unreorder_v(x, 0, g, 1)
    if kind == "v_vec":
        return unreorder_v(x.unsqueeze(-1), 0, g, 1).squeeze(-1)
    if kind == "a_log":
        return torch.log(-unreorder_v(x.unsqueeze(-1), 0, g, 1).squeeze(-1))
    if kind == "conv":
        qk = 2 * g.num_k_heads * g.head_k_dim
        c = torch.cat([x[:qk], unreorder_v(x[qk:], 0, g, g.head_v_dim)], 0)
        return c.unsqueeze(1)
    if kind == "out_cols":
        return unreorder_v(x, 1, g, g.head_v_dim)
    if kind == "gate_row":
        return x.reshape(1, -1)
    if kind == "ple_conv":
        return x.unsqueeze(1)
    raise ValueError(kind)


@dataclass
class Ledger:
    """Accounting of every GGUF tensor: how it was used."""

    dense: dict[str, str]
    expert: list[str]
    ple_table: list[str]
    ignored: dict[str, str]

    def total(self) -> int:
        return (
            len(self.dense) + len(self.expert) + len(self.ple_table) + len(self.ignored)
        )


def split_merged(model: GgufModel) -> list[str]:
    """Replaces every shared-input merged tensor by its two parts, as views of the same bytes (in place, idempotent).

    Rows of a GGUF tensor are whole blocks, so the parts are the first ``rows - n_b`` rows and the last ``n_b``.

    Returns:
        The merged names that were split.

    Raises:
        ValueError: If a merged tensor's geometry does not allow the split.

    """
    done = []
    merged = [
        (n, m)
        for n in model.tensors
        if (m := _LAYER_RE.match(n)) and m.group(2) in _MERGED
    ]
    for name, m in merged:
        t = model.tensors[name]
        suffix = m.group(2)
        prefix = name[: -len(suffix)]
        a, b, key = _MERGED[suffix]
        n_b = int(model.meta[f"qwen4exp.{key}"])
        rows = t.shape[0]
        if len(t.shape) != 2 or not 0 < n_b < rows or t.nbytes % rows:
            raise ValueError(
                f"{name}: cannot split {t.shape} into {rows - n_b} + {n_b} rows"
            )
        row_bytes = t.nbytes // rows
        for part, r0, nr in ((a, 0, rows - n_b), (b, rows - n_b, n_b)):
            pname = prefix + part
            if pname in model.tensors:
                raise ValueError(f"{name}: {pname} exists as well")
            model.tensors[pname] = GgufTensor(
                pname,
                (nr, t.shape[1]),
                t.qtype,
                nr * row_bytes,
                t.file,
                t.offset + r0 * row_bytes,
                t._model,
            )
        del model.tensors[name]
        done.append(name)
    return done


def classify(model: GgufModel, num_layers: int) -> Ledger:
    """Classifies every tensor of the checkpoint; raises on any unknown one.

    Args:
        model: Opened GGUF.
        num_layers: Decoder layers of the model.

    Returns:
        The ledger. ``dense`` maps GGUF name -> HF name.

    Raises:
        ValueError: If a tensor is not understood (never silently dropped).

    """
    split_merged(model)
    led = Ledger({}, [], [], {})
    ple_layers = {int(i) for i in (model.meta.get("qwen4exp.ple.layers") or [])}
    for name in model.tensors:
        lm = _LAYER_RE.match(name)
        if lm and int(lm.group(1)) >= num_layers:
            # the MTP block (blk.<num_layers>, incl. its experts and nextn.* tensors): not served by this path
            led.ignored[name] = f"layer {lm.group(1)} >= num_layers (MTP/extra block)"
        elif name in _TOP_MAP:
            led.dense[name] = _TOP_MAP[name][0]
        elif name == "per_layer_token_embd.weight":
            led.ple_table.append(name)
        elif _EXPERT_RE.match(name):
            led.expert.append(name)
        elif (m := _LAYER_RE.match(name)) and m.group(2) in _LAYER_MAP:
            n = int(m.group(1))
            if n >= num_layers:
                led.ignored[name] = f"layer {n} >= num_layers (MTP/extra block)"
            elif m.group(2).startswith("ple_") and n not in ple_layers:
                raise ValueError(f"{name}: PLE tensor on a non-PLE layer")
            else:
                led.dense[name] = f"{LM}layers.{n}.{_LAYER_MAP[m.group(2)][0]}"
        elif (m := _LAYER_RE.match(name)) and m.group(2) in (
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
        ):
            n = int(m.group(1))
            led.dense[name] = f"{LM}layers.{n}.self_attn.indexer.index_qk_proj.weight"
        else:
            raise ValueError(f"unaccounted GGUF tensor {name}")
    return led


def iter_dense(
    model: GgufModel,
    text_cfg: dict,
    device: torch.device,
    ledger: Ledger | None = None,
    keep_quantized: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yields ``(hf_name, tensor)`` for every dense tensor, inverse-transformed.

    The indexer q/k halves are concatenated into ``index_qk_proj`` (q first). GGUF tensors named in
    ``keep_quantized`` are yielded as packed quantized rows (:func:`.dense_quant.load_packed`) for layers whose
    linear method keeps them quantized.
    """
    g = gdn_from_config(text_cfg)
    led = ledger or classify(model, text_cfg["num_hidden_layers"])
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for gname, hf in led.dense.items():
        t = model.tensors[gname]
        if gname in keep_quantized:
            from .dense_quant import load_packed

            m = _LAYER_RE.match(gname)
            kind = (
                _LAYER_MAP[m.group(2)][1]
                if m and m.group(2) in _LAYER_MAP
                else _TOP_MAP[gname][1]
            )
            yield hf, load_packed(t, kind, g, device)
            continue
        x = load_tensor(t, device)
        if gname.endswith(("indexer.q_proj.weight", "indexer.k_proj.weight")):
            half = "q" if gname.endswith("q_proj.weight") else "k"
            slot = pending.setdefault(hf, {})
            slot[half] = x
            if len(slot) == 2:
                yield hf, torch.cat([slot["q"], slot["k"]], 0)
                del pending[hf]
            continue
        m = _LAYER_RE.match(gname)
        kind = (
            _LAYER_MAP[m.group(2)][1]
            if m and m.group(2) in _LAYER_MAP
            else _TOP_MAP[gname][1]
        )
        yield hf, _apply(kind, x, g)
    if pending:
        raise ValueError(f"unpaired indexer halves: {sorted(pending)}")


# MTP head of the Qwen4 release GGUFs (blk.<num_layers>, llama.cpp conversion/qwen.py _QwenMtpMixin +
# conversion/qwen4exp.py): nextn.* suffix -> (HF checkpoint name, transform). eh_proj is handled separately.
_MTP_MAP = {
    "nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", "norm"),
    "nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", "norm"),
    "nextn.hc_head_norm.weight": ("mtp.hyper_connection_mixer.hc_norm.weight", "norm"),
    "nextn.hc_head_down.weight": (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "id",
    ),
    "nextn.hc_head_up.weight": (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "id",
    ),
}


def mtp_layers(model: GgufModel) -> list[int]:
    """Block indices of the MTP head(s) stored in the GGUF (empty when the file has none)."""
    n = int(model.meta.get("qwen4exp.nextn_predict_layers", 0) or 0)
    total = int(model.meta["qwen4exp.block_count"])
    return [
        i
        for i in range(total - n, total)
        if f"blk.{i}.nextn.eh_proj.weight" in model.tensors
    ]


def iter_mtp(
    model: GgufModel,
    text_cfg: dict,
    device: torch.device,
    keep_quantized: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yields ``(hf_checkpoint_name, tensor)`` for the MTP draft model (``Qwen4ExpMTP.load_weights`` names).

    The MTP block's decoder layer (a QSA layer: attention, indexer, shared expert, router, HC) goes through the same
    inverse transforms as the trunk's layers, under ``mtp.layers.<k>``; ``nextn.eh_proj`` = [fc_embedding | fc_hidden]
    along the input dimension (the converter's ``torch.cat(..., dim=1)``) is split back; the draft's own token
    embedding and LM head come from ``token_embd`` / ``output``. Routed experts stay in the expert store.

    Raises:
        ValueError: If the GGUF has no MTP head or one of its tensors is not understood.

    """
    split_merged(model)
    g = gdn_from_config(text_cfg)
    blocks = mtp_layers(model)
    if not blocks:
        raise ValueError(
            "the GGUF has no MTP head (blk.N.nextn.*); speculative method 'mtp' needs one"
        )
    yield (
        "model.language_model.embed_tokens.weight",
        load_tensor(model.tensors["token_embd.weight"], device),
    )
    if (
        "output.weight" in keep_quantized
    ):  # the draft's LM head keeps the GGUF codes (dense_quant)
        from .dense_quant import load_packed

        yield (
            "lm_head.weight",
            load_packed(model.tensors["output.weight"], "id", g, device),
        )
    else:
        yield "lm_head.weight", load_tensor(model.tensors["output.weight"], device)
    hidden = text_cfg["hidden_size"]
    for k, blk in enumerate(blocks):
        prefix = f"blk.{blk}."
        pending: dict[str, torch.Tensor] = {}
        for name in sorted(n for n in model.tensors if n.startswith(prefix)):
            suffix = name[len(prefix) :]
            if _EXPERT_RE.match(name):
                continue  # routed experts: expert store
            t = model.tensors[name]
            if suffix == "nextn.eh_proj.weight":
                x = load_tensor(t, device)
                if x.shape[1] != 2 * hidden:
                    raise ValueError(f"{name}: expected [H, 2H], got {tuple(x.shape)}")
                yield "mtp.fc_embedding.weight", x[:, :hidden].contiguous()
                yield "mtp.fc_hidden.weight", x[:, hidden:].contiguous()
            elif suffix in _MTP_MAP:
                hf, kind = _MTP_MAP[suffix]
                yield hf, _apply(kind, load_tensor(t, device), g)
            elif suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
                pending[suffix[8]] = load_tensor(t, device)  # "q" / "k"
                if len(pending) == 2:
                    yield (
                        f"mtp.layers.{k}.self_attn.indexer.index_qk_proj.weight",
                        torch.cat([pending.pop("q"), pending.pop("k")], 0),
                    )
            elif suffix in _LAYER_MAP:
                hf, kind = _LAYER_MAP[suffix]
                if suffix.startswith("ple_"):
                    raise ValueError(f"{name}: PLE tensor in the MTP block")
                yield f"mtp.layers.{k}.{hf}", _apply(kind, load_tensor(t, device), g)
            else:
                raise ValueError(f"unaccounted MTP tensor {name}")
        if pending:
            raise ValueError(f"blk.{blk}: unpaired indexer halves {sorted(pending)}")
