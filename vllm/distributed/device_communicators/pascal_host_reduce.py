# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node TP2 FP16 sum for Pascal pairs without working peer copies."""

import ctypes
import mmap
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.utils.pascal_jit import load_pascal_cuda_extension


class PascalHostReduce:
    """One ordered stream of TP collectives, including CUDA graph replays."""

    capacity = 8 << 20

    def __init__(self, group, device):
        self.device = torch.device(device)
        if dist.get_world_size(group) != 2:
            raise ValueError("Pascal host reduction requires two ranks")
        self.rank = dist.get_rank(group)
        self.ext = load_pascal_cuda_extension(
            "pascal_host_reduce", [str(Path(__file__).with_suffix(".cu"))]
        )
        size = 4096 + 2 * self.capacity
        with torch.cuda.device(device):
            self.seq = torch.zeros(1, device=device, dtype=torch.int32)
            # Keep the file linked until both ranks have mapped it. Exchange
            # failures as well so one rank cannot enter a different backend.
            with ExitStack() as files:
                paths = [None, None]
                path = None
                if self.rank == 0:
                    try:
                        tmp = files.enter_context(
                            tempfile.NamedTemporaryFile(dir="/dev/shm")
                        )
                        os.posix_fallocate(tmp.fileno(), 0, size)
                        path = tmp.name
                    except OSError:
                        pass
                dist.all_gather_object(paths, path, group=group)
                if paths[0] is None:
                    raise RuntimeError("Pascal TP2 could not allocate /dev/shm")
                self.mapping = 0
                self.mem = None
                try:
                    with open(paths[0], "r+b") as f:
                        self.mem = mmap.mmap(f.fileno(), size)
                    self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mem))
                    self.mapping = self.ext.pin(self.addr, size)
                except (OSError, RuntimeError, ValueError):
                    pass
                ready = [False, False]
                dist.all_gather_object(ready, bool(self.mapping), group=group)
                if not all(ready):
                    self.close()
                    raise RuntimeError("Pascal TP2 could not pin shared memory")

    def try_reduce(self, x):
        if (
            x.dtype != torch.float16
            or x.device != self.seq.device
            or x.numel() % 8
            or not 0 < x.nbytes <= self.capacity
        ):
            return None
        with torch.cuda.device(self.device):
            # Layout can differ by rank. Never select a different collective
            # based on local alignment.
            x = x.contiguous()
            if x.data_ptr() % 16:
                x = x.clone()
            out = torch.empty_like(x)
            self.ext.reduce(
                x.data_ptr(),
                out.data_ptr(),
                self.seq.data_ptr(),
                self.mapping,
                self.addr,
                self.rank,
                x.nbytes // 16,
                self.capacity // 16,
                torch.cuda.current_stream().cuda_stream,
            )
            return out

    def close(self):
        if self.mapping:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                self.ext.unpin(self.addr)
                self.mapping = 0
        if self.mem is not None:
            self.mem.close()
            self.mem = None


def create_host_reduce(group, device):
    from vllm.distributed.parallel_state import in_the_same_node_as

    # Mixed-generation and multi-node groups must select NCCL on both ranks.
    if not all(in_the_same_node_as(group, source_rank=0)):
        return None
    caps = [None, None]
    dist.all_gather_object(caps, torch.cuda.get_device_capability(device), group=group)
    if not all(cap == (6, 1) for cap in caps):
        return None
    return PascalHostReduce(group, device)
