# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

import numpy as np
import pytest
import torch

from vllm.config.offload import OffloadConfig
from vllm.model_executor.offloader import expert_cache
from vllm.model_executor.offloader.expert_cache import (
    ExpertCacheOffloader,
    ExpertGates,
    ExpertSlots,
)

pytestmark = pytest.mark.skip_global_cleanup


def check(slots: ExpertSlots) -> None:
    """Every expert on the GPU has its own slot, and the slot says so."""
    layers, experts = np.nonzero(slots.slot_of >= 0)
    held = slots.slot_of[layers, experts]
    assert len(set(held.tolist())) == len(held)
    assert (slots._owner[held] == layers * slots.num_experts + experts).all()
    assert len(slots._heap) == slots.num_slots
    assert sorted(s for _, s in slots._heap) == list(range(slots.num_slots))


@pytest.mark.parametrize("num_slots", [8, 13, 100, 4 * 32])
def test_assign_keeps_the_table_consistent(num_slots: int) -> None:
    rng = np.random.default_rng(0)
    slots = ExpertSlots(num_layers=4, num_experts=32, num_slots=num_slots)
    held: dict[int, tuple[int, int]] = {}  # what a copy engine would have written
    for _ in range(300):
        slots.begin_step()
        for layer in range(4):
            experts = np.sort(rng.choice(32, size=rng.integers(1, 9), replace=False))
            missing, chosen = slots.assign(layer, experts)
            for expert, slot in zip(missing.tolist(), chosen.tolist()):
                held[slot] = (layer, expert)
            for expert in experts.tolist():
                assert held[int(slots.slot_of[layer, expert])] == (layer, expert)
            check(slots)


def test_keeps_frequent_experts_through_cyclic_layers() -> None:
    """A recency policy would miss every time here: each layer's experts are the
    least recently used ones when their turn comes."""
    rng = np.random.default_rng(1)
    slots = ExpertSlots(num_layers=10, num_experts=64, num_slots=50)
    for step in range(200):
        if step == 100:
            slots.hits = slots.misses = 0
        slots.begin_step()
        for layer in range(10):
            # Four experts every step, two at random.
            rare = rng.choice(np.arange(4, 64), size=2, replace=False)
            slots.assign(layer, np.sort(np.concatenate([np.arange(4), rare])))
    assert slots.hits / (slots.hits + slots.misses) > 0.6


def test_a_long_prompt_does_not_flush_the_frequent_experts() -> None:
    slots = ExpertSlots(num_layers=4, num_experts=64, num_slots=96)
    common = np.arange(6)
    for _ in range(50):
        slots.begin_step()
        for layer in range(4):
            slots.assign(layer, common)
    slots.begin_step()
    for layer in range(4):
        slots.assign(layer, np.arange(64))
    assert (slots.slot_of[:, :6] >= 0).all()


def test_follows_a_change_of_topic() -> None:
    slots = ExpertSlots(num_layers=2, num_experts=64, num_slots=16)
    for start in (0, 32):
        for _ in range(400):
            slots.begin_step()
            for layer in range(2):
                slots.assign(layer, np.arange(start, start + 8))
    assert (slots.slot_of[:, 32:40] >= 0).all()


def test_counts_do_not_overflow() -> None:
    slots = ExpertSlots(num_layers=1, num_experts=16, num_slots=8, decay=1e-30)
    for step in range(100):
        slots.begin_step()
        slots.assign(0, np.array([step % 16]))
        check(slots)
    assert np.isfinite(slots._uses).all()


def test_guesses_leave_the_running_layer_alone() -> None:
    slots = ExpertSlots(num_layers=2, num_experts=16, num_slots=8)
    slots.begin_step()
    running = np.arange(5)
    slots.assign(0, running)
    missing, chosen = slots.guess(1, np.array([9, 3, 9, 7, 2]), running, limit=4)
    # Room for three beside the five that are running; the best guesses get it.
    assert missing.tolist() == [9, 3, 7]
    assert not set(chosen) & set(slots.slot_of[0][running])
    check(slots)
    again, _ = slots.assign(1, np.array([3, 4]))
    assert again.tolist() == [4]
    check(slots)


def test_load_from_files(tmp_path) -> None:
    offloader = ExpertCacheOffloader(0, str(tmp_path))
    source = {
        "weight": torch.randn(16, 3, 2048),
        "codes": torch.randint(0, 255, (16, 5), dtype=torch.uint8),
        # One number per expert.
        "scale": torch.randn(16),
    }
    offloader._host = [{n: offloader.empty_host_like(t) for n, t in source.items()}]
    for name, tensor in source.items():
        offloader._host[0][name].copy_(tensor)
    assert not list(tmp_path.iterdir())
    offloader._pool = {n: torch.zeros_like(t[:8]) for n, t in source.items()}
    offloader._staging = {n: torch.empty_like(t[:8]) for n, t in source.items()}
    offloader._renames = torch.empty((4, 17), dtype=torch.int32)
    offloader._next_rename = 0
    offloader._gpu_slot_of = torch.zeros((1, 17), dtype=torch.int32)
    offloader._batch_copy = offloader._copy_stream = None
    offloader.slots = ExpertSlots(num_layers=1, num_experts=16, num_slots=8)
    experts, slots = offloader.slots.assign(0, np.array([1, 6, 15]))
    offloader._copy(0, experts, slots, offloader._tables({0}))
    for name, tensor in source.items():
        assert torch.equal(offloader._pool[name][slots], tensor[experts])
    table = offloader._gpu_slot_of[0].numpy()
    assert (table[experts] == slots).all() and (np.delete(table, experts) == -1).all()


def test_look_up_reports_whether_all_experts_have_slots() -> None:
    slot_of = torch.tensor([5, -1, 0, 7, -1])  # four experts, and "no expert"
    found = ExpertGates.look_up(torch.tensor([[0, 2], [3, 0]]), slot_of)
    assert found.tolist() == [1, 0, 2, 3, 0]
    assert ExpertGates.look_up(torch.tensor([[0, 1]]), slot_of).tolist() == [0, 0, 1]
    # An id that stands for no expert needs no slot.
    assert ExpertGates.look_up(torch.tensor([[2, 4]]), slot_of).tolist() == [1, 2, 4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gates_hold_the_gpu_until_opened() -> None:
    wait = expert_cache._load_wait_value()
    if wait is None:
        assert not torch.version.hip
        pytest.skip("not on CUDA: see _load_wait_value")
    device = torch.device("cuda")
    gates = ExpertGates(num_layers=2, max_ids=4, device=device, wait=wait)
    slot_of = torch.tensor([[5, -1, 0, 7, -1], [1, 2, 3, 4, -1]], device=device)
    weights = torch.zeros(1, device=device)
    # Made here: while a gate is shut, a blocking copy to the GPU never ends.
    routed = [torch.tensor(ids, device=device) for ids in ([0, 1, 3], [3, 0, 2])]
    copies = torch.cuda.Stream(priority=-1)
    # Every kernel once, before a gate shuts.
    for layer in range(2):
        gates.look_up(routed[layer], slot_of[layer])
    weights.clone().fill_(0)
    torch.add(weights, weights, alpha=2, out=weights)
    torch.accelerator.synchronize()

    def report() -> tuple[int, np.ndarray, bool]:
        deadline = time.monotonic() + 10
        while (found := gates.oldest()) is None:
            assert time.monotonic() < deadline, "the GPU reported nothing"
        return found

    for number in range(1, 50):
        # Layer 0 misses expert 1; layer 1 has all it needs.
        seen = []
        for layer, ids in enumerate(routed):
            gates.enter(layer, gates.look_up(ids, slot_of[layer]))
            seen.append(weights.clone())
        layer, ids, found = report()
        assert (layer, ids.tolist(), found) == (0, [0, 1, 3], False)
        assert gates.oldest() is None
        with torch.cuda.stream(copies):
            weights.fill_(number)
        copies.synchronize()
        gates.open(0)
        layer, ids, found = report()
        assert (layer, ids.tolist(), found) == (1, [3, 0, 2], True)
        assert [int(x) for x in seen] == [number, number]
    assert not gates.queued


def test_config() -> None:
    assert OffloadConfig().experts.expert_cache_gb == 0
    assert OffloadConfig(experts={"expert_cache_gb": 2}).experts.expert_cache_gb == 2
    with pytest.raises(ValueError, match="cannot be combined"):
        OffloadConfig(experts={"expert_cache_gb": 2}, uva={"cpu_offload_gb": 1})
    with pytest.raises(ValueError, match="needs expert_cache_gb"):
        OffloadConfig(experts={"expert_offload_dir": "/tmp"})
