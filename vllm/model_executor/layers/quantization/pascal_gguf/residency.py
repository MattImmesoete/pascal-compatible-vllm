# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-home expert residency (``PASCAL_GGUF_RESIDENCY=swap``).

Every routed expert has exactly one home: a slot of its layer's device pool or a
slot of the layer's pinned host pool. A routed expert whose home is the host is
copied to the device for the call (into a staging buffer, or into a device slot
if the admission policy promotes it, which writes a victim back to the host).
The checkpoint file is only read while the pools are filled.

The policies here decide which experts move. They hold no tensors.
"""

from collections.abc import Iterator, Mapping

import numpy as np
import torch

# Calls routed to more distinct experts than this move nothing (prompt chunks):
# their experts say little about what the following decode steps will need.
MAX_MOVING_CALL = 64


class LruAdmission:
    """Promotes every miss, evicting the least recently used resident."""

    def __init__(self, num_experts: int, slots: int, counts=None):
        self.slots = slots

    def plan(self, resident: Mapping[int, int], uniq: list[int]) -> Iterator[tuple]:
        """Yields ``(expert, victim)``; the caller applies each before the next.

        Args:
            resident: Live ``expert -> device slot`` map, oldest use first
                (``OrderedDict``); this method refreshes the order of the hits.
            uniq: Distinct experts of the call.

        """
        if len(uniq) > min(self.slots, MAX_MOVING_CALL):
            return
        wanted = set(uniq)
        for e in uniq:
            if e in resident:
                resident.move_to_end(e)  # type: ignore[attr-defined]
        for e in [e for e in uniq if e not in resident]:
            victim = next((v for v in resident if v not in wanted), None)
            if victim is None:
                return
            yield e, victim


class HeatAdmission:
    """Promotes a miss only if it is used more than the coldest resident.

    The heat of an expert is the number of calls that routed to it, halved every
    ``HALF_LIFE`` calls of the layer. A miss displaces the coldest resident not
    needed by the call when its heat exceeds that resident's by ``MARGIN``, so
    one-off experts are only staged and cost no write-back.
    """

    HALF_LIFE = 64
    MARGIN = 1.0

    def __init__(self, num_experts: int, slots: int, counts=None):
        self.slots = slots
        self.heat = np.zeros(num_experts)
        if counts is not None:
            # A routing profile seeds the heat, scaled down to a short history
            # so that the live traffic can overtake it.
            c = np.asarray(counts, np.float64)
            self.heat = c * min(1.0, self.HALF_LIFE / max(c.max(), 1.0))
        self.calls = 0

    def plan(self, resident: Mapping[int, int], uniq: list[int]) -> Iterator[tuple]:
        """Yields ``(expert, victim)``, hottest miss against coldest resident."""
        self.calls += 1
        if self.calls % self.HALF_LIFE == 0:
            self.heat *= 0.5
        self.heat[uniq] += 1.0
        if len(uniq) > min(self.slots, MAX_MOVING_CALL):
            return
        miss = [e for e in uniq if e not in resident]
        if not miss:
            return
        wanted = set(uniq)
        spare = np.fromiter((v for v in resident if v not in wanted), np.int64)
        if not spare.size:
            return
        victims = spare[np.argsort(self.heat[spare], kind="stable")[: len(miss)]]
        miss.sort(key=lambda e: -self.heat[e])
        for e, victim in zip(miss, victims.tolist()):
            # Misses only get colder and victims warmer from here on.
            if not self.heat[e] > self.heat[victim] + self.MARGIN:
                return
            yield e, victim


POLICIES = {"heat": HeatAdmission, "lru": LruAdmission}


class HostHomes:
    """Pinned host slots of one layer's experts that are not on the device.

    There is one slot more than there are host-homed experts, so that :func:`swap`
    can write a victim back before the incoming expert's slot is given up. The
    host never reads or writes the buffer after it is filled: only device copies
    do, ordered by streams and events.
    """

    def __init__(self, experts: list[int], expert_bytes: int, pin: bool):
        self.expert_bytes = expert_bytes
        self.buffer = torch.empty(
            (len(experts) + 1) * expert_bytes, dtype=torch.uint8, pin_memory=pin
        )
        self.slot = {e: i for i, e in enumerate(experts)}
        self.free = len(experts)

    def row(self, index: int) -> torch.Tensor:
        return self.buffer[index * self.expert_bytes : (index + 1) * self.expert_bytes]


def promote(
    pool: torch.Tensor,
    resident: dict,
    homes: HostHomes,
    expert: int,
    victim: int,
    spare: int,
) -> tuple[int, int]:
    """First half of a deferred exchange: ``expert`` is copied into the free device
    slot ``spare`` and takes over; ``victim`` is homed in the host slot ``expert``
    leaves, which it does not occupy until :func:`write_back` has run.

    Returns the ``(device slot, host slot)`` that :func:`write_back` must copy. The
    caller must order that copy after this one, and every later use of either slot
    after that copy.
    """
    eb = homes.expert_bytes
    host_slot, device_slot = homes.slot.pop(expert), resident.pop(victim)
    pool[spare * eb : (spare + 1) * eb].copy_(homes.row(host_slot), non_blocking=True)
    resident[expert] = spare
    homes.slot[victim] = host_slot
    return device_slot, host_slot


def write_back(pool: torch.Tensor, homes: HostHomes, pending: list[tuple]) -> None:
    """Enqueues the victims' device-to-host copies on the current stream."""
    eb = homes.expert_bytes
    for device_slot, host_slot in pending:
        row = pool[device_slot * eb : (device_slot + 1) * eb]
        homes.row(host_slot).copy_(row, non_blocking=True)


def swap(
    pool: torch.Tensor, resident: dict, homes: HostHomes, expert: int, victim: int
) -> None:
    """Exchanges the homes of host-homed ``expert`` and device-homed ``victim``.

    Both copies are enqueued on the current stream: the victim leaves its device
    slot before the incoming expert overwrites it, and the host slot the incoming
    expert is read from is only written by a later exchange.
    """
    eb = homes.expert_bytes
    device_slot = resident[victim]
    row = pool[device_slot * eb : (device_slot + 1) * eb]
    incoming, outgoing = homes.slot[expert], homes.free
    homes.row(outgoing).copy_(row, non_blocking=True)
    row.copy_(homes.row(incoming), non_blocking=True)
    del resident[victim], homes.slot[expert]
    resident[expert] = device_slot
    homes.slot[victim] = outgoing
    homes.free = incoming
