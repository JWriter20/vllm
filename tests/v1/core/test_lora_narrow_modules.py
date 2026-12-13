# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_LORA_NARROW_MODULES: a batch whose adapters only have weights on the
narrow layers skips LoRA on the others, under its own CUDA graph key."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from vllm.config import CompilationConfig, CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.lora.model_manager import (
    DEFAULT_LANGUAGE_WRAPPER_KEY,
    AdapterLRUCache,
    LRUCacheLoRAModelManager,
)
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

DIM, RANK, SLOTS = 4, 2, 2
NARROW_REGEX = r"layers[.][23][.]proj"


class _Punica:
    """Torch version of the decode path: one row per request."""

    lora_narrow = False

    def __init__(self):
        self.token_mapping_meta = SimpleNamespace(no_lora_flag_cpu=torch.tensor([True]))
        self.slots = torch.empty(0, dtype=torch.long)
        self.calls = 0

    def set_slots(self, slots: list[int]) -> None:
        self.slots = torch.tensor(slots)
        self.token_mapping_meta.no_lora_flag_cpu[0] = all(s < 0 for s in slots)

    def add_lora_linear(self, y, x, a, b, scale, output_slices, **kwargs):
        self.calls += 1
        for row, slot in enumerate(self.slots.tolist()):
            if slot >= 0:
                y[row] += b[0][slot, 0] @ (a[0][slot, 0] @ x[row])
        return y


class _Linear(BaseLinearLayerWithLoRA):
    def __init__(self, punica: _Punica):
        nn.Module.__init__(self)
        self.base_layer = nn.Linear(DIM, DIM, bias=False)
        self.tp_size = self.n_slices = 1
        self.output_slices = (DIM,)
        self.punica_wrapper = punica
        self.lora_a_stacked = (torch.zeros(SLOTS, 1, RANK, DIM),)
        self.lora_b_stacked = (torch.zeros(SLOTS, 1, DIM, RANK),)

    def forward(self, x):
        return self._apply_base_forward(x)


@pytest.fixture
def stack(monkeypatch):
    """Four wrapped layers under a real LRU adapter manager; layers 2-3 narrow."""
    monkeypatch.setenv("VLLM_LORA_NARROW_MODULES", NARROW_REGEX)
    torch.manual_seed(0)
    punica = _Punica()
    layers = [_Linear(punica) for _ in range(4)]
    m = LRUCacheLoRAModelManager.__new__(LRUCacheLoRAModelManager)
    m.lora_config = LoRAConfig(max_lora_rank=8, max_loras=SLOTS, max_cpu_loras=4)
    m.modules = {f"layers.{i}.proj": layer for i, layer in enumerate(layers)}
    m.supports_mm = False
    m.punica_wrapper_mapping = {DEFAULT_LANGUAGE_WRAPPER_KEY: punica}
    m._registered_adapters = AdapterLRUCache(4, m.deactivate_adapter)
    m._active_adapters = AdapterLRUCache(SLOTS, m._deactivate_adapter)
    m.lora_index_to_id = [None] * SLOTS
    m._get_lora_layer_weights = lambda lora, name: lora.loras.get(name)
    m._add_adapter = lambda lora: m._registered_adapters.__setitem__(lora.id, lora)
    m._mark_narrow_modules()
    return SimpleNamespace(manager=m, layers=layers, punica=punica)


def _adapter(lora_id: int, layers) -> LoRAModel:
    return LoRAModel(
        lora_id,
        RANK,
        {
            f"layers.{i}.proj": LoRALayerWeights(
                f"layers.{i}.proj",
                RANK,
                RANK,
                torch.rand(RANK, DIM),
                torch.rand(DIM, RANK),
            )
            for i in layers
        },
    )


def _load(stack, lora_id: int, layers) -> None:
    stack.manager.add_adapter(_adapter(lora_id, layers))
    stack.manager.activate_adapter(lora_id)


def _run(stack, ids: list[int], x: torch.Tensor, narrow: bool | None = None):
    """One batch, a row per id (0: no adapter). Returns (output, LoRA calls)."""
    m = stack.manager
    if narrow is None:
        narrow = m.is_narrow({i for i in ids if i})
    m.set_lora_narrow(narrow)
    stack.punica.set_slots([m.lora_index_to_id.index(i) if i else -1 for i in ids])
    stack.punica.calls = 0
    with torch.no_grad():
        for layer in stack.layers:
            x = layer(x)
    return x, stack.punica.calls


def test_marks_layers_outside_the_regex(stack):
    assert [m.outside_narrow_modules for m in stack.layers] == [
        True,
        True,
        False,
        False,
    ]
    assert stack.manager.has_narrow_modules


def test_regex_matching_nothing_is_an_error(stack, monkeypatch):
    monkeypatch.setenv("VLLM_LORA_NARROW_MODULES", "layers[.]9[.]proj")
    with pytest.raises(ValueError, match="matches no LoRA linear"):
        stack.manager._mark_narrow_modules()


def test_narrow_then_wide_batch_matches_all_layers(stack):
    _load(stack, 1, (2, 3))
    _load(stack, 2, range(4))  # like `decision`: weights on every layer
    x = torch.rand(2, DIM)

    narrow_out, calls = _run(stack, [1, 1], x)
    assert calls == 2
    assert torch.equal(narrow_out, _run(stack, [1, 1], x, narrow=False)[0])

    # The wide adapter right after a narrow batch keeps every layer's delta.
    wide_out, calls = _run(stack, [2, 2], x)
    assert calls == 4
    assert torch.equal(wide_out, _run(stack, [2, 2], x, narrow=False)[0])
    assert not torch.allclose(wide_out, _run(stack, [2, 2], x, narrow=True)[0])


def test_wide_adapter_in_a_mixed_batch_equals_it_alone(stack):
    _load(stack, 1, (2, 3))
    _load(stack, 2, range(4))
    x = torch.rand(3, DIM)
    mixed, calls = _run(stack, [1, 2, 0], x)
    assert calls == 4
    for row, lora_id in enumerate([1, 2, 0]):
        alone, _ = _run(stack, [lora_id], x[row : row + 1])
        torch.testing.assert_close(mixed[row], alone[0])


def test_no_adapter_skips_every_layer(stack):
    _load(stack, 2, range(4))
    assert _run(stack, [0, 0], torch.rand(2, DIM))[1] == 0


def test_coverage_follows_slot_reuse(stack):
    m = stack.manager
    _load(stack, 1, (2, 3))
    _load(stack, 2, (2, 3))
    assert m.is_narrow({1, 2})
    _load(stack, 3, range(4))  # evicts 1 and takes its slot
    assert m.lora_index_to_id == [3, 2]
    assert not m.is_narrow({3})
    assert not m.is_narrow({2, 3})
    assert m.is_narrow({2})
    assert not m.is_narrow({1})  # registered, not in a slot: unknown
    m.activate_adapter(1)  # evicts 2
    assert m.is_narrow({1}) and not m.is_narrow({2})

    # The same id reloaded with wider weights.
    m.remove_adapter(1)
    assert not m.is_narrow({1})
    _load(stack, 1, range(4))
    assert not m.is_narrow({1})


def test_in_place_reload_is_not_narrow(stack):
    _load(stack, 1, (2, 3))
    worker = LRUCacheWorkerLoRAManager.__new__(LRUCacheWorkerLoRAManager)
    worker._adapter_manager = stack.manager
    assert worker.is_narrow({LoRARequest("a", 1, "/p")})
    assert not worker.is_narrow({LoRARequest("a", 1, "/p", load_inplace=True)})


# ---------- graph key ----------
def _graph_manager(monkeypatch, capture_narrow_lora=True, lora_cases=(0, 3)):
    monkeypatch.setattr(
        cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        cudagraph_utils.current_platform, "get_global_graph_pool", lambda: object()
    )
    compilation = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    compilation.prefill_cudagraph_capture_token_sizes = [4, 8]
    compilation.decode_cudagraph_capture_request_sizes = [2, 4]
    config = MagicMock(spec=VllmConfig)
    config.compilation_config = compilation
    config.model_config.max_model_len = 8192
    config.scheduler_config = SchedulerConfig.default_factory(max_num_seqs=4)
    config.parallel_config = ParallelConfig()
    config.speculative_config = None
    config.num_speculative_tokens = 0
    manager = cudagraph_utils.CudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_AND_PIECEWISE,
        {2: 4},
        lora_capture_cases=list(lora_cases),
        capture_narrow_lora=capture_narrow_lora,
    )
    manager._graphs_captured = True
    return manager


# A uniform decode batch (FULL graph) and a prefill batch (PIECEWISE graph).
@pytest.mark.parametrize("shape", [(4, 8, 2), (1, 5, None)])
def test_dispatch_keeps_narrow_and_wide_graphs_apart(monkeypatch, shape):
    manager = _graph_manager(monkeypatch)
    narrow = manager.dispatch(*shape, num_active_loras=2, lora_narrow=True)
    wide = manager.dispatch(*shape, num_active_loras=2, lora_narrow=False)
    none = manager.dispatch(*shape, num_active_loras=0, lora_narrow=False)
    assert (narrow.lora_narrow, wide.lora_narrow, none.lora_narrow) == (
        True,
        False,
        False,
    )
    assert len({narrow, wide, none}) == 3
    captured = [d for descs in manager._capture_descs.values() for d in descs]
    assert len(captured) == len(set(captured))
    assert {narrow, wide, none} <= set(captured)


def test_without_narrow_graphs_the_batch_runs_all_layers(monkeypatch):
    manager = _graph_manager(monkeypatch, capture_narrow_lora=False)
    captured = [d for descs in manager._capture_descs.values() for d in descs]
    assert not any(d.lora_narrow for d in captured)
    assert not manager.dispatch(4, 8, 2, 2, lora_narrow=True).lora_narrow


def test_eager_batches_carry_the_flag(monkeypatch):
    manager = _graph_manager(monkeypatch)
    desc, _ = dispatch_cg_and_sync_dp(
        manager, 1, 5, None, 1, 0, need_eager=True, num_active_loras=1, lora_narrow=True
    )
    assert desc.cg_mode == CUDAGraphMode.NONE and desc.lora_narrow
