# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `_TIEBREAK_BAD` retention cap (D2 gap G5).

A long-lived server appends one device scalar per QSA layer per prefill chunk
to `_TIEBREAK_BAD`; the list was unbounded. Retention is capped with
drop-oldest and `_TIEBREAK_BAD_TOTAL` counts every append so the diagnostic
rate stays observable. Diagnostics only — no numeric behavior may change.
"""

import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer


def _call_once(count_bad: bool = True) -> None:
    rows, width, k = 2, 8, 3
    logits = torch.randn(rows, width)
    visible = torch.full((rows,), width, dtype=torch.int32)
    block_indices = torch.topk(logits, k, dim=1).indices.to(torch.int32)
    qsa_indexer.deterministic_topk_order(
        logits=logits,
        visible_blocks=visible,
        block_indices=block_indices,
        count_bad=count_bad,
    )


def test_cap_and_total_counter() -> None:
    before_total = qsa_indexer._TIEBREAK_BAD_TOTAL[0]
    before_calls = qsa_indexer.TIEBREAK_CALLS[0]
    # Sentinel history so drop-oldest order is observable: the retained set
    # must be the LAST cap appends, not an arbitrary subset.
    sentinel = torch.tensor([123456], dtype=torch.int32)
    for _ in range(3):
        qsa_indexer._TIEBREAK_BAD.append(sentinel)
    calls = qsa_indexer._TIEBREAK_BAD_CAP + 10
    for _ in range(calls):
        _call_once()
    assert len(qsa_indexer._TIEBREAK_BAD) == qsa_indexer._TIEBREAK_BAD_CAP
    assert qsa_indexer._TIEBREAK_BAD_TOTAL[0] == before_total + calls
    assert qsa_indexer.TIEBREAK_CALLS[0] == before_calls + calls
    # Drop-oldest: the sentinels were evicted first, and the retained entries
    # are exactly the last cap appends (none is a sentinel).
    assert not any(t is sentinel for t in qsa_indexer._TIEBREAK_BAD)
    retained = qsa_indexer.tiebreak_bad_rows()
    assert retained <= calls and len(qsa_indexer._TIEBREAK_BAD) == 0
    assert qsa_indexer._TIEBREAK_BAD_TOTAL[0] == before_total + calls


def test_decode_path_does_not_grow() -> None:
    before = len(qsa_indexer._TIEBREAK_BAD)
    _call_once(count_bad=False)
    assert len(qsa_indexer._TIEBREAK_BAD) == before


def test_selection_unaffected_by_the_cap() -> None:
    """The cap must not change the numeric output of the helper."""
    torch.manual_seed(0)
    rows, width, k = 4, 16, 3
    logits = torch.randn(rows, width)
    visible = torch.randint(1, width + 1, (rows,), dtype=torch.int32)
    out_capped = torch.topk(logits, k, dim=1).indices.to(torch.int32)
    out_uncapped = out_capped.clone()
    qsa_indexer._TIEBREAK_BAD.clear()
    qsa_indexer.deterministic_topk_order(
        logits=logits,
        visible_blocks=visible,
        block_indices=out_capped,
        count_bad=True,
    )
    # Fill the list to the cap: further appends must drop oldest only.
    for _ in range(qsa_indexer._TIEBREAK_BAD_CAP):
        _call_once()
    qsa_indexer.deterministic_topk_order(
        logits=logits,
        visible_blocks=visible,
        block_indices=out_uncapped,
        count_bad=True,
    )
    assert torch.equal(out_capped, out_uncapped)


def test_tiebreak_row_slicing_is_identical(monkeypatch):
    """Slicing bounds the repair's temporaries (long-context OOM) without changing it."""
    import torch

    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as m

    torch.manual_seed(0)
    rows, width, k = 37, 300, 16
    logits = torch.randint(0, 6, (rows, width)).float()  # many ties
    vis = torch.randint(1, width + 1, (rows,), dtype=torch.int32)
    base = torch.full((rows, k), -1, dtype=torch.int32)
    for r in range(rows):
        v = int(vis[r])
        n = min(k, v)
        base[r, :n] = torch.topk(logits[r, :v], n).indices.int()
    whole, sliced = base.clone(), base.clone()
    m.deterministic_topk_order(logits, vis, whole)
    monkeypatch.setattr(m, "_TIEBREAK_SLICE_BYTES", width * 4 * 5)
    m.deterministic_topk_order(logits, vis, sliced)
    assert torch.equal(whole, sliced)
