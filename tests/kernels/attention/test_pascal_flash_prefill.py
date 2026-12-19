# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lean flash-style prefill kernel against a plain torch attention."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.pascal_flash_prefill import (
    flash_prefill,
    flash_prefill_supported,
)

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.has_device_capability(61)
        and not current_platform.has_device_capability(80)
    ),
    reason="the SIMT prefill kernel targets compute capability 6.1 up to 8.0",
)

BLOCK = 16


def make_case(seq_specs, kv_heads, g, d, quant, seed=0, padded=False):
    torch.manual_seed(seed)
    dev = "cuda"
    q_lens = [s[0] for s in seq_specs]
    seq_lens = [s[0] + s[1] for s in seq_specs]
    blocks_per_seq = [(n + BLOCK - 1) // BLOCK for n in seq_lens]
    nblocks = sum(blocks_per_seq) + 3
    perm = torch.randperm(nblocks, device=dev)
    table = torch.zeros(
        len(seq_specs), max(blocks_per_seq), dtype=torch.int32, device=dev
    )
    off = 0
    for i, nb in enumerate(blocks_per_seq):
        table[i, :nb] = perm[off : off + nb].int()
        off += nb
    q = torch.randn(sum(q_lens), kv_heads * g, d, device=dev).half()
    kf = torch.randn(nblocks, BLOCK, kv_heads, d, device=dev)
    vf = torch.randn(nblocks, BLOCK, kv_heads, d, device=dev)
    if quant:
        ks = kf.abs().amax(-1).clamp_min(1e-3) / 127
        vs = vf.abs().amax(-1).clamp_min(1e-3) / 127
        k = torch.round(kf / ks[..., None]).clamp(-127, 127).to(torch.int8)
        v = torch.round(vf / vs[..., None]).clamp(-127, 127).to(torch.int8)
        k_deq, v_deq = k.float() * ks[..., None], v.float() * vs[..., None]
        if padded:
            # The engine's cache: K and V side by side in one buffer whose rows are
            # padded by 4 bytes, so the head rows are only 4-byte aligned.
            pad = d + 4
            buf = torch.zeros(
                nblocks, BLOCK, kv_heads, 2 * pad, dtype=torch.int8, device=dev
            )
            buf[..., :d] = k
            buf[..., pad : pad + d] = v
            k, v = buf[..., :d], buf[..., pad : pad + d]
    else:
        k, v = kf.half(), vf.half()
        ks = vs = None
        k_deq, v_deq = k.float(), v.float()
    cu = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=dev
    )
    return (
        q,
        k,
        v,
        ks,
        vs,
        k_deq,
        v_deq,
        table,
        cu,
        torch.tensor(seq_lens, dtype=torch.int32, device=dev),
        q_lens,
        seq_lens,
    )


def reference(q, k_deq, v_deq, table, q_lens, seq_lens, g, window, scale):
    out = torch.zeros_like(q, dtype=torch.float32)
    start = 0
    for i, (ql, sl) in enumerate(zip(q_lens, seq_lens)):
        nb = (sl + BLOCK - 1) // BLOCK
        idx = table[i, :nb].long()
        kk = k_deq[idx].reshape(nb * BLOCK, -1, q.shape[-1])[:sl]  # [sl, Hkv, D]
        vv = v_deq[idx].reshape(nb * BLOCK, -1, q.shape[-1])[:sl]
        kk = kk.repeat_interleave(g, dim=1)
        vv = vv.repeat_interleave(g, dim=1)
        qi = q[start : start + ql].float()  # [ql, H, D]
        s = torch.einsum("qhd,khd->hqk", qi, kk) * scale
        qpos = (sl - ql + torch.arange(ql, device=q.device))[:, None]
        kpos = torch.arange(sl, device=q.device)[None, :]
        mask = kpos <= qpos
        if window:
            mask &= kpos > qpos - window
        s = s.masked_fill(~mask[None], float("-inf"))
        out[start : start + ql] = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv)
        start += ql
    return out


@pytest.mark.parametrize("quant,padded", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("window", [0, 48, 130])
@pytest.mark.parametrize("g", [4, 8, 16])
def test_matches_reference(quant, padded, window, g):
    d = 128
    specs = [(37, 0), (5, 100), (64, 300), (1, 20), (130, 0)]
    kv_heads = 2
    q, k, v, ks, vs, kd, vd, table, cu, seqlens, q_lens, seq_lens = make_case(
        specs, kv_heads, g, d, quant, padded=padded
    )
    scale = d**-0.5
    out = torch.empty_like(q)
    flash_prefill(
        q,
        k,
        v,
        out,
        cu,
        seqlens,
        scale,
        (window - 1 if window else -1, 0),
        table,
        ks,
        vs,
    )
    ref = reference(q, kd, vd, table, q_lens, seq_lens, g, window, scale)
    torch.testing.assert_close(out.float(), ref, rtol=2e-3, atol=2e-3)


def test_support_check_is_conservative():
    q = torch.empty(4, 32, 128, device="cuda", dtype=torch.float16)
    k = torch.empty(2, 16, 2, 128, device="cuda", dtype=torch.float16)
    base = dict(
        quant_int8=False,
        softcap=0.0,
        sinks=None,
        alibi_slopes=None,
        qq_bias=None,
        mm_prefix_range=None,
        rswa_prefix_lens=None,
        chunk_lookback=-1,
        use_td=False,
        use_causal=True,
        use_per_seq_causal=False,
        output_scale=None,
        mm_prefix_clamp_sliding_window=False,
    )
    assert flash_prefill_supported(q, k, k, **base)
    for key, bad in [
        ("softcap", 30.0),
        ("sinks", torch.zeros(32)),
        ("use_causal", False),
        ("chunk_lookback", 1),
        ("output_scale", torch.ones(1)),
    ]:
        assert not flash_prefill_supported(q, k, k, **{**base, key: bad})
    assert not flash_prefill_supported(q.float(), k.float(), k.float(), **base)
    assert not flash_prefill_supported(q, k.to(torch.int8), k.to(torch.int8), **base)
