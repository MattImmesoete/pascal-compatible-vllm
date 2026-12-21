# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU checks for the peer-free Pascal TP2 backend."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, path: str):
    from vllm.distributed.device_communicators.pascal_host_reduce import (
        create_host_reduce,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=180),
    )
    stream = torch.cuda.Stream()
    try:
        with torch.cuda.stream(stream):
            ar = create_host_reduce(dist.group.WORLD, torch.device("cuda", rank))
            assert ar is not None
            try:
                _check_sums(ar, rank, stream)
            finally:
                ar.close()
    finally:
        dist.destroy_process_group()


def _check_sums(ar, rank, stream):
    for count, dtype in [
        (0, torch.half),
        (7, torch.half),
        (8, torch.float32),
        (ar.capacity // 2 + 8, torch.half),
    ]:
        assert ar.try_reduce(torch.empty(count, device="cuda", dtype=dtype)) is None

    # Opposite ranks deliberately have different storage offsets.
    for size in (8, 520, 65536, ar.capacity // 2):
        x = torch.empty(size + rank, device="cuda", dtype=torch.half)[rank:]
        index = torch.arange(size, device="cuda")
        a = ((index % 257 - 128) / 107).half()
        b = ((index % 137 - 32) / 81).half()
        x.copy_(b if rank else a)
        assert torch.equal(ar.try_reduce(x), a + b)
        assert torch.equal(x, b if rank else a)

    x = torch.zeros(32768, device="cuda", dtype=torch.half)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        first = ar.try_reduce(x)
        second = ar.try_reduce(first)
    for i in range(16):
        x.fill_(i + rank)
        graph.replay()
        assert torch.equal(first, torch.full_like(x, 2 * i + 1))
        assert torch.equal(second, torch.full_like(x, 4 * i + 2))
    del graph


@pytest.mark.skipif(
    torch.cuda.device_count() != 2
    or any(torch.cuda.get_device_capability(i) != (6, 1) for i in (0, 1)),
    reason="requires exactly two visible sm_61 devices",
)
def test_pascal_host_reduce(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
