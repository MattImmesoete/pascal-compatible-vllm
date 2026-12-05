# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-home expert residency: admission policies and the host/device exchange (CPU)."""

from collections import OrderedDict

import numpy as np
import torch

from vllm.model_executor.layers.quantization.pascal_gguf import residency as R


def resident_map(experts):
    return OrderedDict((e, i) for i, e in enumerate(experts))


def apply(plan, resident):
    done = []
    for expert, victim in plan:
        resident[expert] = resident.pop(victim)
        done.append((expert, victim))
    return done


def test_lru_promotes_every_miss_over_the_oldest_unused_resident():
    resident = resident_map([0, 1, 2])
    policy = R.LruAdmission(8, 3)
    assert apply(policy.plan(resident, [0, 5]), resident) == [(5, 1)]
    assert list(resident) == [2, 0, 5]
    assert apply(policy.plan(resident, [6, 7]), resident) == [(6, 2), (7, 0)]


def test_lru_leaves_a_call_larger_than_the_slots_alone():
    resident = resident_map([0, 1])
    assert not apply(R.LruAdmission(8, 2).plan(resident, [2, 3, 4]), resident)
    assert list(resident) == [0, 1]


def test_heat_needs_more_use_than_the_coldest_resident():
    resident = resident_map([0, 1])
    policy = R.HeatAdmission(8, 2)
    assert not apply(policy.plan(resident, [0]), resident)
    # first use: heat 1, not above resident 1 (heat 0) by the margin
    assert not apply(policy.plan(resident, [5]), resident)
    assert apply(policy.plan(resident, [5]), resident) == [(5, 1)]


def test_heat_pairs_the_hottest_miss_with_the_coldest_resident():
    counts = [50, 3, 20, 0, 0, 0, 0, 0]
    resident = resident_map([0, 1, 2])
    policy = R.HeatAdmission(8, 3, counts)
    policy.heat[[4, 5]] = [30.0, 10.0]
    # 4 (31) displaces 1 (3); 5 (11) does not displace 2 (20), nor does 6 (1)
    assert apply(policy.plan(resident, [4, 5, 6]), resident) == [(4, 1)]


def test_heat_never_evicts_an_expert_of_the_call():
    resident = resident_map([0, 1])
    policy = R.HeatAdmission(8, 2)
    policy.heat[5] = 10.0
    assert apply(policy.plan(resident, [0, 5]), resident) == [(5, 1)]
    assert not apply(policy.plan(resident, [5, 0, 6]), resident), (
        "call needs more experts than slots"
    )


def test_heat_halves_every_half_life():
    policy, resident = R.HeatAdmission(4, 2), resident_map([0, 1])
    for _ in range(policy.HALF_LIFE):
        apply(policy.plan(resident, [0]), resident)
    assert policy.heat[0] == (policy.HALF_LIFE - 1) / 2 + 1


def test_large_calls_do_not_move_experts():
    n = 2 * R.MAX_MOVING_CALL
    for cls in R.POLICIES.values():
        resident = resident_map(range(n))
        policy = cls(4 * n, n)
        miss = list(range(n, n + R.MAX_MOVING_CALL + 1))
        for _ in range(3):
            assert not apply(policy.plan(resident, miss), resident), cls.__name__  # type: ignore[attr-defined]


def test_exchanges_keep_one_home_per_expert_and_its_bytes():
    num_experts, slots, eb = 7, 3, 16
    rows = torch.arange(num_experts * eb, dtype=torch.uint8).reshape(num_experts, eb)
    pool = rows[:slots].clone().reshape(-1)
    resident = resident_map(range(slots))
    homes = R.HostHomes(list(range(slots, num_experts)), eb, pin=False)
    for e, i in homes.slot.items():
        homes.row(i).copy_(rows[e])
    assert homes.buffer.numel() == (num_experts - slots + 1) * eb
    rng = np.random.default_rng(0)
    for _ in range(200):
        expert = int(rng.choice(sorted(homes.slot)))
        victim = int(rng.choice(sorted(resident)))
        R.swap(pool, resident, homes, expert, victim)
        assert set(resident) | set(homes.slot) == set(range(num_experts))
        assert not set(resident) & set(homes.slot)
        assert homes.free not in homes.slot.values()
        for e, s in resident.items():
            assert torch.equal(pool[s * eb : (s + 1) * eb], rows[e])
        for e, i in homes.slot.items():
            assert torch.equal(homes.row(i), rows[e])


def test_deferred_exchanges_keep_bytes_when_the_write_back_runs_late():
    num_experts, slots, spares, eb = 7, 4, 2, 16
    rows = torch.arange(num_experts * eb, dtype=torch.uint8).reshape(num_experts, eb)
    pool = rows[:slots].clone().reshape(-1)
    resident = resident_map(range(slots - spares))
    free = list(range(slots - spares, slots))
    homes = R.HostHomes(list(range(slots - spares, num_experts)), eb, pin=False)
    for e, i in homes.slot.items():
        homes.row(i).copy_(rows[e])
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(1, spares + 1))
        incoming = rng.choice(sorted(homes.slot), n, replace=False).tolist()
        victims = rng.choice(sorted(resident), n, replace=False).tolist()
        pending = [
            R.promote(pool, resident, homes, e, v, free[i])
            for i, (e, v) in enumerate(zip(incoming, victims))
        ]
        free = free[n:] + [d for d, _ in pending]
        for (
            e,
            s,
        ) in resident.items():  # usable before the victims have been written back
            assert torch.equal(pool[s * eb : (s + 1) * eb], rows[e])
        R.write_back(pool, homes, pending)
        assert set(resident) | set(homes.slot) == set(range(num_experts))
        assert not set(resident) & set(homes.slot)
        assert sorted([*resident.values(), *free]) == list(range(slots))
        for e, i in homes.slot.items():
            assert torch.equal(homes.row(i), rows[e])
