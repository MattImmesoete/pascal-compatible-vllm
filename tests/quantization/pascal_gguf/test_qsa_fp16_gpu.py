# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP16 QSA on the Pascal path: the fused prepare kernel and the SIMT output gate.

Set ``PASCAL_GGUF_GPU_TESTS=1``. The prepare checks compare against independent
paths (``fused_qk_rmsnorm_rope_gate`` + ``reshape_and_cache_flash`` for the main
attention; a PyTorch RMSNorm plus the unfused compression kernels for the
indexer). A kernel that rounds FP16 values through BF16 cannot pass: copied V
rows must be exact and the normalised outputs must be within FP16 rounding.
"""

import importlib.util
import os
import subprocess
import sys
import types

import pytest
import torch

from vllm.models.qwen4_exp.common.qsa_cache import (
    canonical_qsa_rope_positions,
    circular_qsa_slot_mapping,
    compressed_qsa_slot_mapping,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("PASCAL_GGUF_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="PASCAL_GGUF_GPU_TESTS=1 and a CUDA GPU required",
)

HQ, D, CR = 4, 128, 4
SECTION = (11, 11, 10)
EPS = 1e-6
COMP_PAGE = 4
POS_OFFSET = D
MAIN_HQ, MAIN_HK, MAIN_D, MAIN_PAGE = 6, 2, 256, 16
BATCH = ([260, 259, 138], [1, 1, 37], [8, 8, 8])  # seq, query, history lengths
UPSTREAM = "v0.32.0"
PREPARE = "vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py"


def _rope(mrope: bool, dtype: torch.dtype):
    from vllm.model_executor.layers.rotary_embedding import get_rope

    params = {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    }
    if mrope:
        params.update(mrope_interleaved=True, mrope_section=list(SECTION))
    with torch.device("cuda"):
        return get_rope(
            head_size=256, max_position=32768, rope_parameters=params, dtype=dtype
        )


def _table(counts):
    perm = torch.randperm(sum(counts))
    table = torch.full((len(counts), max(counts)), -1, dtype=torch.int32)
    start = 0
    for request, count in enumerate(counts):
        table[request, :count] = perm[start : start + count]
        start += count
    return table.cuda(), sum(counts)


def _inputs(dtype, mrope, two_d, cached_pos, state_size, batch):
    """Everything both paths need; side caches are returned in two identical copies."""
    torch.manual_seed(17)
    torch.cuda.manual_seed(17)
    seq, query, history = batch
    t2r = torch.cat(
        [torch.full((n,), r, dtype=torch.int32) for r, n in enumerate(query)]
    ).cuda()
    logical = torch.cat([torch.arange(s - n, s) for s, n in zip(seq, query)]).cuda()
    tokens = logical.numel()
    qsl = torch.tensor([0, *torch.tensor(query).cumsum(0).tolist()]).int().cuda()
    positions = (
        torch.stack([logical, logical // 7 + 3, logical // 13 + 11])
        if two_d
        else logical
    )
    rows = (
        canonical_qsa_rope_positions(positions)
        if cached_pos
        else logical.view(-1, 1, 1).expand(-1, 1, 3)
    )
    raw_table, n_raw = _table([1] * len(seq))
    comp_table, n_comp = _table([(s // CR + COMP_PAGE - 1) // COMP_PAGE for s in seq])
    raw_slots = circular_qsa_slot_mapping(raw_table, t2r, logical, state_size, qsl)
    comp_slots = compressed_qsa_slot_mapping(comp_table, t2r, logical, COMP_PAGE, CR)
    groups = torch.tensor(
        [s // CR - (s - n) // CR for s, n in zip(seq, query)], dtype=torch.int32
    ).cuda()
    work = torch.maximum(groups, torch.ones_like(groups))
    start = torch.cat([work.new_zeros(1), work.cumsum(0)])
    req = torch.repeat_interleave(torch.arange(len(query)).int().cuda(), work)
    local = torch.arange(int(start[-1])).int().cuda() - torch.repeat_interleave(
        start[:-1], work
    )
    metadata = torch.full(
        ((tokens + (CR - 1) * len(query)) // CR, 2), -1, dtype=torch.int32
    ).cuda()
    metadata[: req.numel()] = torch.stack((req, local), dim=1)

    width = D + 12 if cached_pos else D  # 12 two-byte elements hold 3 int64
    page = state_size * width
    raw_storage = torch.zeros(n_raw, page + 16, dtype=dtype, device="cuda")
    raw = torch.as_strided(
        raw_storage, (n_raw, state_size, 1, width), (page + 16, width, width, 1)
    )
    for r, kept in enumerate(history):
        end = seq[r] - query[r]
        for position in range(end - kept, end):
            row = raw[int(raw_table[r, 0]), position % state_size, 0]
            row[:D] = torch.randn(D, dtype=dtype, device="cuda")
            if cached_pos:
                row[POS_OFFSET:].view(torch.int64).copy_(
                    torch.tensor(
                        [position, position // 7 + 3, position // 13 + 11]
                    ).cuda()
                )
    comp_storage = torch.zeros(n_comp, COMP_PAGE * D + 16, dtype=dtype, device="cuda")
    comp = torch.as_strided(
        comp_storage, (n_comp, COMP_PAGE, 1, D), (COMP_PAGE * D + 16, D, D, 1)
    )

    blocks = tokens // MAIN_PAGE + 2
    cache = torch.zeros(
        blocks, MAIN_HK, MAIN_PAGE, 2 * MAIN_D, dtype=dtype, device="cuda"
    ).transpose(1, 2)
    slots = torch.randperm(blocks * MAIN_PAGE, device="cuda")[:tokens]
    slots[-1] = -1
    qkv_width = 2 * (MAIN_HQ + MAIN_HK) * MAIN_D
    qkv = torch.randn(tokens, qkv_width + (HQ + 1) * D, dtype=dtype, device="cuda")[
        :, :qkv_width
    ]
    main_norm = torch.randn(2, MAIN_D, dtype=dtype, device="cuda") * 0.2
    qk = torch.randn(tokens, 3584 + (HQ + 1) * D, dtype=dtype, device="cuda")[:, 3584:]
    q_w = torch.randn(D, dtype=dtype, device="cuda") * 0.2
    k_w = torch.randn(D, dtype=dtype, device="cuda") * 0.2
    return types.SimpleNamespace(
        dtype=dtype, mrope=mrope, positions=positions, rows=rows, t2r=t2r,
        logical=logical, tokens=tokens, qsl=qsl, raw_table=raw_table,
        raw_slots=raw_slots, comp_slots=comp_slots, metadata=metadata,
        cached_pos=cached_pos, raw=raw, comp=comp, cache=cache, slots=slots,
        qkv=qkv, main_norm=main_norm, qk=qk, q_w=q_w, k_w=k_w,
    )  # fmt: skip


def _run_fused(module, c, rope, raw, comp, cache):
    query = torch.empty(c.tokens, HQ, D, dtype=c.dtype, device="cuda")
    main_q, gate = module.qsa_prepare(
        c.qk[:, : HQ * D], c.qk[:, HQ * D :], c.positions, rope.cos_sin_cache,
        c.q_w, c.k_w, EPS, query, raw, c.raw_slots, c.raw_table, c.qsl, c.logical,
        comp, c.comp_slots, c.metadata, compress_ratio=CR,
        mrope_section=SECTION if c.mrope else None,
        rope_pos_offset=POS_OFFSET if c.cached_pos else None,
        main_qkv=c.qkv, main_q_norm_weight=c.main_norm[0],
        main_k_norm_weight=c.main_norm[1], main_eps=EPS, main_kv_cache=cache,
        main_slot_mapping=c.slots, main_k_scale=1.0, main_v_scale=1.0,
    )  # fmt: skip
    torch.cuda.synchronize()
    return query, main_q, gate


CASES = [
    pytest.param(True, True, True, 4, BATCH, id="mrope"),
    pytest.param(False, False, False, 4, BATCH, id="text"),
    pytest.param(True, False, True, 8, BATCH, id="mrope-model-1d"),
    pytest.param(True, True, False, 4, BATCH, id="mrope-no-position-cache"),
    pytest.param(True, True, True, 4, ([37], [37], [0]), id="fresh"),
    pytest.param(True, True, True, 4, ([4097], [4097], [0]), id="tiled"),
]


def _rmsnorm(x, weight):
    x32 = x.float()
    inv = torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)
    return (x32 * inv * (weight.float() + 1.0)).to(x.dtype)


def _fp16_close(actual, expected, rotated=False):
    """Within FP16 rounding of a few operations; BF16 rounding exceeds it.

    ``rotated``: RoPE subtracts FP16 products, so the error of every element
    scales with the largest value of its row, not with the element itself: each
    of the two compared paths rounds such products (half an ULP, 2^-11 of the
    value), hence 2^-10 of the row maximum.
    """
    a, e = actual.float(), expected.float()
    if rotated:
        scale = e.abs().amax(-1, keepdim=True).clamp_min(1.0)
        bound = 2.0**-10 * scale + 2.0**-11
    else:
        bound = 2.0**-10 * e.abs().clamp_min(0.5) + 2.0**-11
    worst = ((a - e).abs() / bound).max().item()
    assert worst <= 1.0, f"max error is {worst:.2f} x the FP16 rounding bound"


@pytest.mark.parametrize("mrope,two_d,cached_pos,state_size,batch", CASES)
def test_fused_prepare_fp16_matches_unfused(
    mrope, two_d, cached_pos, state_size, batch
):
    from vllm._custom_ops import reshape_and_cache_flash
    from vllm.model_executor.layers.fused_qk_norm_rope import (
        fused_qk_rmsnorm_rope_gate,
    )
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope
    from vllm.models.qwen4_exp.nvidia.ops import qsa_prepare as module
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        qsa_compress_groups_with_ratio,
        qsa_store_cache_rows,
    )

    dtype = torch.float16
    c = _inputs(dtype, mrope, two_d, cached_pos, state_size, batch)
    rope = _rope(mrope, dtype)
    raw_ref, comp_ref = c.raw.clone(), c.comp.clone()
    query, main_q, gate = _run_fused(module, c, rope, c.raw, c.comp, c.cache)

    # main attention
    q_gate, k, v = c.qkv.split(
        [2 * MAIN_HQ * MAIN_D, MAIN_HK * MAIN_D, MAIN_HK * MAIN_D], dim=-1
    )
    ref_q, ref_k, ref_gate = fused_qk_rmsnorm_rope_gate(
        q_gate, k, c.main_norm[0], c.main_norm[1], rope.cos_sin_cache, c.positions,
        EPS, MAIN_HQ, MAIN_HK, MAIN_D, rope.rotary_dim,
        mrope_section=SECTION if c.positions.ndim == 2 else None, norm_beta=1.0,
    )  # fmt: skip
    ref_cache = torch.zeros_like(c.cache)
    key_cache, value_cache = ref_cache.split(MAIN_D, dim=-1)
    reshape_and_cache_flash(
        ref_k.view(-1, MAIN_HK, MAIN_D), v.view(-1, MAIN_HK, MAIN_D), key_cache,
        value_cache, c.slots, "auto",
        torch.tensor(1.0, device="cuda"), torch.tensor(1.0, device="cuda"),
    )  # fmt: skip
    assert torch.equal(gate.flatten(1), ref_gate), "the gate is a copy"
    assert torch.equal(c.cache[..., MAIN_D:], ref_cache[..., MAIN_D:]), "V is a copy"
    assert float(c.cache[..., MAIN_D:].abs().sum()) > 0
    _fp16_close(main_q.flatten(1), ref_q)
    _fp16_close(c.cache[..., :MAIN_D], ref_cache[..., :MAIN_D])

    # indexer
    ref_query = _rmsnorm(c.qk[:, : HQ * D].reshape(c.tokens, HQ, D), c.q_w)
    ref_query = apply_qsa_rope(rope, c.positions, ref_query)
    keys = raw_ref[..., :D]
    key_positions = raw_ref[..., POS_OFFSET:].view(torch.int64) if cached_pos else None
    pooled, first = qsa_compress_groups_with_ratio(
        c.qk[:, HQ * D :].reshape(-1, 1, D), c.rows, keys, c.raw_table, c.t2r,
        c.qsl, c.logical, c.comp_slots, CR, key_positions,
    )  # fmt: skip
    compressed = _rmsnorm(pooled.reshape(-1, D), c.k_w).reshape(-1, 1, D)
    compressed = apply_qsa_rope(
        rope, first.transpose(0, 1) if mrope else first[:, 0], compressed
    )
    qsa_store_cache_rows(comp_ref, c.comp_slots, compressed)
    qsa_store_cache_rows(keys, c.raw_slots, c.qk[:, HQ * D :])
    if key_positions is not None:
        qsa_store_cache_rows(key_positions, c.raw_slots, c.rows)
    torch.cuda.synchronize()
    assert torch.equal(c.raw.view(torch.int16), raw_ref.view(torch.int16))
    _fp16_close(query, ref_query, rotated=True)
    _fp16_close(c.comp, comp_ref, rotated=True)
    # control: the bounds reject values that went through BF16
    for actual, rotated in ((ref_query, True), (ref_q, False)):
        with pytest.raises(AssertionError, match="rounding bound"):
            _fp16_close(actual.bfloat16().half(), actual, rotated=rotated)
    assert float(c.comp.abs().sum()) > 0


@pytest.fixture(autouse=True)
def _engine_config():
    """The custom ops used by the reference paths read the current vLLM config."""
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


def _upstream_prepare(tmp_path):
    import vllm

    root = os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))
    r = subprocess.run(
        ["git", "-C", root, "show", f"{UPSTREAM}:{PREPARE}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        pytest.skip(f"{UPSTREAM} is not available in this checkout")
    path = tmp_path / "upstream_qsa_prepare.py"  # triton.jit needs a source file
    path.write_text(r.stdout)
    spec = importlib.util.spec_from_file_location("_upstream_qsa_prepare", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_upstream_kernel_loses_fp16_precision(tmp_path):
    """Positive control: the unmodified release kernel fails the FP16 V-copy check."""
    c = _inputs(torch.float16, True, True, True, 4, BATCH)
    _run_fused(
        _upstream_prepare(tmp_path), c, _rope(True, torch.float16), c.raw, c.comp,
        c.cache,
    )  # fmt: skip
    written = c.slots[c.slots >= 0]
    flat = c.cache.reshape(-1, MAIN_HK, 2 * MAIN_D)[written][..., MAIN_D:]
    source = c.qkv[c.slots >= 0, -MAIN_HK * MAIN_D :].view(-1, MAIN_HK, MAIN_D)
    assert not torch.equal(flat, source)


@pytest.mark.parametrize("mrope,two_d,cached_pos,state_size,batch", CASES)
def test_bf16_prepare_is_unchanged_from_upstream(
    tmp_path, mrope, two_d, cached_pos, state_size, batch
):
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("BF16 requires sm_80")
    from vllm.models.qwen4_exp.nvidia.ops import qsa_prepare as module

    results = []
    for implementation in (module, _upstream_prepare(tmp_path)):
        c = _inputs(torch.bfloat16, mrope, two_d, cached_pos, state_size, batch)
        outputs = _run_fused(
            implementation, c, _rope(mrope, torch.bfloat16), c.raw, c.comp, c.cache
        )
        results.append([*outputs, c.raw, c.comp, c.cache])
    for ours, theirs in zip(*results):
        assert torch.equal(ours.view(torch.int16), theirs.view(torch.int16))


# ---------------------------------------------------------------- SIMT output gate


def _attention_inputs(rows, kv_heads, topk, seed, group=12):
    g = torch.Generator("cuda").manual_seed(seed)
    blocks, page, heads, dim = 6, 64, group * kv_heads, 256
    cache = torch.randn(
        blocks, page, kv_heads, 2 * dim, generator=g, device="cuda"
    ).half()
    k, v = cache.split(dim, dim=-1)
    q = (torch.randn(rows, heads, dim, generator=g, device="cuda") * 1.5).half()
    gate = (torch.randn(rows, heads, dim, generator=g, device="cuda") * 3).half()
    table = torch.arange(blocks, dtype=torch.int32, device="cuda").view(1, -1)
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    idx = torch.randint(
        0, blocks * page, (rows, topk + 1), generator=g, device="cuda"
    ).int()
    idx[:, topk] = torch.randint(1, topk + 1, (rows,), generator=g, device="cuda").int()
    idx[0, topk] = 0  # a row without keys must stay zero
    # the packed selection is -1 padded past each row's count: the Triton kernel
    # relies on it inside its last tile
    columns = torch.arange(topk, device="cuda")[None, :]
    idx[:, :topk].masked_fill_(columns >= idx[:, topk:], -1)
    return q, k, v, idx, table, t2r, gate


def _pascal_only():
    if torch.cuda.get_device_capability() != (6, 1):
        pytest.skip("the SIMT kernel is the sm_61 path")


@pytest.mark.parametrize(
    "group", [12, 8]
)  # Qwen3.8-Flash-Next 24/2, Qwen4-35B-A3B 16/2 query heads per kv head
@pytest.mark.parametrize("rows,kv_heads,topk,seed", [(13, 1, 40, 0), (64, 2, 133, 1)])
def test_simt_gate_is_attention_times_sigmoid(rows, kv_heads, topk, seed, group):
    _pascal_only()
    from vllm.models.qwen4_exp.nvidia.ops.qsa_pascal import (
        qsa_sparse_paged_attention_simt as simt,
    )

    q, k, v, idx, table, t2r, gate = _attention_inputs(
        rows, kv_heads, topk, seed, group
    )
    plain = simt(q, k, v, idx, table, t2r)
    gated = simt(q, k, v, idx, table, t2r, output_gate=gate)
    torch.cuda.synchronize()
    expected = (plain.float() * torch.sigmoid(gate.float())).half()
    ulps = (gated.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
    assert int(ulps.max()) <= 1, int(ulps.max())
    assert not torch.equal(gated, plain)
    assert torch.count_nonzero(gated[0]) == 0


@pytest.mark.parametrize("group", [12, 8])
@pytest.mark.parametrize("rows,kv_heads,topk,seed", [(16, 1, 40, 2), (48, 2, 133, 3)])
def test_simt_gate_matches_the_triton_kernel(
    monkeypatch, rows, kv_heads, topk, seed, group
):
    _pascal_only()
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    q, k, v, idx, table, t2r, gate = _attention_inputs(
        rows, kv_heads, topk, seed, group
    )
    out = {}
    for mode in ("triton", "simt"):
        monkeypatch.setenv("PASCAL_QSA_PREFILL_KERNEL", mode)
        before = dict(qsa.DISPATCH_COUNTS)
        out[mode] = qsa.qsa_sparse_paged_attention(
            q, k, v, idx, table, t2r, True, output_gate=gate
        ).float()
        assert qsa.DISPATCH_COUNTS[mode] == before[mode] + 1
    torch.cuda.synchronize()
    error = (out["simt"] - out["triton"]).norm() / out["triton"].norm()
    assert error < 2e-3, float(error)
    ungated = out["triton"] / torch.sigmoid(gate.float()).clamp_min(1e-3)
    assert (out["simt"] - ungated).norm() / ungated.norm() > 0.1, "gate had no effect"
