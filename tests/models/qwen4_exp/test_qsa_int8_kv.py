# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""int8_per_token_head K/V cache of the Qwen4 QSA attention (needs a CUDA device)."""

from types import SimpleNamespace

import pytest
import torch

# model first: importing .qsa on its own is circular
import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    DISPATCH_COUNTS,
    qsa_sparse_paged_attention,
)
from vllm.models.qwen4_exp.nvidia.qsa import (
    Qwen4ExpQSAFlashAttentionBackend,
    Qwen4ExpQSAFlashAttentionImpl,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BLOCKS, PAGE, KV_HEADS, GROUP, DIM = 16, 64, 2, 8, 256


def _write(seed):
    g = torch.Generator("cuda").manual_seed(seed)
    n = BLOCKS * PAGE
    key = torch.randn(n, KV_HEADS, DIM, device="cuda", generator=g).half()
    value = torch.randn(n, KV_HEADS, DIM, device="cuda", generator=g).half() * 3
    cache = torch.zeros(BLOCKS, KV_HEADS, PAGE, 2 * (DIM + 4), dtype=torch.int8).cuda()
    impl = SimpleNamespace(
        kv_cache_dtype="int8_per_token_head",
        head_size=DIM,
        _k_scale_cache=None,
        _v_scale_cache=None,
    )
    impl._int8_caches = lambda c: Qwen4ExpQSAFlashAttentionImpl._int8_caches(impl, c)
    slots = torch.randperm(n, device="cuda", generator=g).int()
    Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update(
        impl, None, key, value, cache, slots
    )
    return impl, cache, key, value, slots


def _dequantized(impl, cache):
    k8, v8 = impl._int8_caches(cache)
    k = (k8.float() * impl._k_scale_cache.unsqueeze(-1)).half()
    v = (v8.float() * impl._v_scale_cache.unsqueeze(-1)).half()
    return k8, v8, k, v


def test_page_layout():
    spec = FullAttentionSpec(
        block_size=PAGE,
        num_kv_heads=KV_HEADS,
        head_size=DIM,
        head_size_v=DIM,
        dtype=torch.int8,
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
    spec = Qwen4ExpQSAFlashAttentionBackend.customize_spec(spec)
    assert spec.state_content_size_bytes == 2 * (DIM + 4)


def test_write_roundtrip():
    impl, cache, key, value, slots = _write(0)
    _, _, k, v = _dequantized(impl, cache)
    blk, off = slots.long() // PAGE, slots.long() % PAGE
    for got, want in ((k[blk, off], key), (v[blk, off], value)):
        step = want.float().abs().amax(-1, keepdim=True) / 127
        assert ((got.float() - want.float()).abs() <= 0.5 * step + 5e-3).all()


@pytest.mark.parametrize("rows,prefill", [(1, False), (4, False), (600, True)])
def test_attention_matches_dequantized_fp16(rows, prefill):
    impl, cache, *_ = _write(1)
    k8, v8, k16, v16 = _dequantized(impl, cache)
    g = torch.Generator("cuda").manual_seed(2)
    width = 192
    n = BLOCKS * PAGE
    q = torch.randn(rows, KV_HEADS * GROUP, DIM, device="cuda", generator=g).half()
    gate = torch.randn_like(q)
    indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        count = width - (r % 3) * 17
        picked = torch.randperm(n, device="cuda", generator=g)[:count]
        indices[r, :count] = picked.sort().values.int()
        indices[r, width] = count
    table = torch.arange(BLOCKS, dtype=torch.int32, device="cuda").flip(0)[None]
    owner = torch.zeros(rows, dtype=torch.int32, device="cuda")

    def run(k, v):
        return qsa_sparse_paged_attention(
            q, k, v, indices, table, owner, prefill, output_gate=gate
        ).float()

    before = dict(DISPATCH_COUNTS)
    got, want = run(k8, v8), run(k16, v16)
    if prefill and torch.cuda.get_device_capability() == (6, 1):
        # both caches take the Pascal SIMT prefill kernel
        assert DISPATCH_COUNTS["simt"] == before["simt"] + 2
    assert torch.isfinite(got).all() and want.abs().max() > 0
    assert (got - want).abs().max() <= 2e-3 * want.abs().max()
    # the comparison sees the scales: dropping them must not pass
    impl._k_scale_cache.fill_(1.0)
    assert (run(k8, v8) - want).abs().max() > 2e-2 * want.abs().max()
