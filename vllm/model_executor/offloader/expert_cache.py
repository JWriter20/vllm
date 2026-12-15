# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve a mixture-of-experts model whose routed experts do not fit on the GPU.

Routed experts are most of such a model, but a token uses only `top_k` of them
per layer. `ExpertCacheOffloader` keeps every routed expert in host memory (or,
with `expert_offload_dir`, in a file that the page cache backs) and a bounded
pool of them on the GPU. The pool is one set of tensors shared by all layers,
laid out as the expert kernels expect, so a kernel runs unchanged: before each
call the experts it routes to are copied into pool slots and the routed ids are
renamed to slots.

Everything else (attention, linear attention, shared experts, gates) stays on
the GPU, so LoRA adapters on those modules work as they do without offloading.
"""

from __future__ import annotations

import ctypes
import heapq
import mmap
import os
import tempfile
import time
from collections import deque
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import BaseOffloader, should_pin_memory
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.mem_utils import format_gib
from vllm.utils.platform_utils import is_uva_available

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)
_libc = ctypes.CDLL(None)

# Share of an expert's use count that survives one model step. What the last few
# tokens used predicts the next one better than what is popular overall: on
# traces of Qwen4-35B-A3B, 0.8 to 0.9 hit most often for pools of 4% to 47% of
# the experts, and starting from saved counts did not help.
USE_DECAY = 0.85
LOG_INTERVAL_S = 10.0
# Up to this many routed ids are copied to the host as they are; more are first
# reduced on the GPU to one flag per expert.
MAX_IDS_TO_COPY = 2048
# The next layer's router, applied to this layer's input, finds about 55% of the
# experts that the next layer will miss (Qwen4-35B-A3B). They are copied while this
# layer runs. A wrong guess delays the copies that are needed, so only so many
# per layer, and only for small steps: large ones route to most experts anyway.
MAX_GUESSES = int(os.environ.get("VLLM_EXPERT_GUESSES", 8))
MAX_TOKENS_TO_GUESS = 8
# With room for this share of the experts or more, most layers of a small step
# find all of theirs on the GPU. Then the host queues the layers without waiting
# for the routing of each, and the GPU stops only where an expert is missing.
MIN_SHARE_FOR_GATES = 0.5
MAX_TOKENS_FOR_GATES = 64
# Layers that may be queued behind one the host has not looked at. A full queue
# would block the host, which has to open the gate that the GPU waits at.
MAX_LAYERS_AHEAD = 8


def _expert_tensors(layer: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The tensors the layer's kernel reads, each once."""
    found: dict[int, tuple[str, nn.Parameter]] = {}
    for name, param in layer._parameters.items():
        if param is None or not param.numel() or getattr(param, "retired", False):
            continue
        # compressed-tensors notes the unpacked shape of each expert here.
        if name.endswith("_weight_shape"):
            continue
        # It also registers the packed weights under a second name.
        found.setdefault(id(param), (name, param))
    return list(found.values())


class ExpertSlots:
    """Which expert each pool slot holds, and which to give up next.

    Evicts the expert with the lowest decayed use count. Layers run in a fixed
    cycle, so recency would always evict the expert whose layer comes next.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        num_slots: int,
        decay: float = USE_DECAY,
    ) -> None:
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.decay = decay
        # Slot of each expert, -1 if it is not on the GPU.
        self.slot_of = np.full((num_layers, num_experts), -1, dtype=np.int32)
        self._owner = np.full(num_slots, -1, dtype=np.int64)
        self._uses = np.zeros(num_layers * num_experts, dtype=np.float64)
        # A use in a later step adds more, which decays the earlier ones.
        self._use = 1.0
        # (count when pushed, slot). Counts only grow, so an entry is a lower
        # bound and is pushed back when it turns out to be out of date.
        self._heap: list[tuple[float, int]] = [(0.0, s) for s in range(num_slots)]
        # Layers whose `slot_of` the GPU has not been told about.
        self.changed: set[int] = set()
        self.hits = 0
        self.misses = 0

    def begin_step(self) -> None:
        self._use /= self.decay
        if self._use > 1e200:
            self._uses /= self._use
            self._use = 1.0
            self._heap = [
                (float(self._uses[owner]) if owner >= 0 else 0.0, slot)
                for slot, owner in enumerate(self._owner)
            ]
            heapq.heapify(self._heap)

    def assign(self, layer: int, experts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give each of `experts` (unique, at most `num_slots`) a slot.

        Returns the experts that were not on the GPU and the slots to copy them
        to; `slot_of[layer]` is up to date on return."""
        assert len(experts) <= self.num_slots
        self._uses[layer * self.num_experts + experts] += self._use
        slots = self.slot_of[layer]
        missing = experts[slots[experts] < 0]
        self.misses += len(missing)
        self.hits += len(experts) - len(missing)
        return missing, self._replace(layer, missing, set(slots[experts].tolist()))

    def guess(
        self, layer: int, guesses: np.ndarray, running: np.ndarray, limit: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Give slots to up to `limit` of the experts that `layer`, the next one,
        will probably use, best guess first. Keeps the slots of `running`, the
        experts of the layer before it, which the GPU may still read.

        Returns the same as `assign`. It counts no use: if the guess was wrong,
        the expert is among the first to go."""
        slots = self.slot_of[layer]
        _, first = np.unique(guesses, return_index=True)
        guesses = guesses[np.sort(first)]
        missing = guesses[slots[guesses] < 0][:limit]
        keep = set(slots[guesses].tolist())
        keep.update(self.slot_of[layer - 1][running].tolist())
        keep.discard(-1)
        missing = missing[: max(0, self.num_slots - len(keep))]
        return missing, self._replace(layer, missing, keep)

    def by_use(self, layer: int) -> np.ndarray:
        """All experts of a layer, the most used first."""
        base = layer * self.num_experts
        return np.argsort(-self._uses[base : base + self.num_experts], kind="stable")

    def _replace(self, layer: int, missing: np.ndarray, keep: set[int]) -> np.ndarray:
        """Put `missing` in the least used slots that are not in `keep`."""
        base = layer * self.num_experts
        slots = self.slot_of[layer]
        chosen = np.empty(len(missing), dtype=np.int32)
        kept: list[tuple[float, int]] = []
        for i, expert in enumerate(missing.tolist()):
            while True:
                count, slot = heapq.heappop(self._heap)
                owner = int(self._owner[slot])
                now = float(self._uses[owner]) if owner >= 0 else 0.0
                if slot in keep:
                    kept.append((now, slot))
                elif now > count:
                    heapq.heappush(self._heap, (now, slot))
                else:
                    break
            if owner >= 0:
                self.slot_of[owner // self.num_experts, owner % self.num_experts] = -1
                self.changed.add(owner // self.num_experts)
            self._owner[slot] = base + expert
            slots[expert] = slot
            chosen[i] = slot
            kept.append((float(self._uses[base + expert]), slot))
        for entry in kept:
            heapq.heappush(self._heap, entry)
        if len(missing):
            self.changed.add(layer)
        return chosen


def _read_ahead(tensor: torch.Tensor, rows: np.ndarray) -> None:
    """Start reading `rows` of a file-backed tensor."""
    row_bytes = tensor[0].numel() * tensor.element_size()
    if row_bytes < mmap.PAGESIZE:
        return
    for row in rows.tolist():
        start = tensor.data_ptr() + row * row_bytes
        aligned = start - start % mmap.PAGESIZE
        # Only a hint: if it fails, the copy below reads the pages itself.
        _libc.madvise(
            ctypes.c_void_p(aligned),
            ctypes.c_size_t(start + row_bytes - aligned),
            mmap.MADV_WILLNEED,
        )


class _MemcpyAttributes(ctypes.Structure):
    """`cudaMemcpyAttributes`"""

    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", ctypes.c_int * 2),
        ("dstLocHint", ctypes.c_int * 2),
        ("flags", ctypes.c_uint),
    ]


def _load_batch_copy():
    """`cudaMemcpyBatchAsync` (CUDA 13 and later) or its HIP twin, else None."""
    hip = torch.version.hip
    major = int((hip or torch.version.cuda or "0").split(".")[0])
    if major < (7 if hip else 13):
        return None
    try:
        if hip:
            copy = ctypes.CDLL(f"libamdhip64.so.{major}").hipMemcpyBatchAsync
        else:
            copy = ctypes.CDLL(f"libcudart.so.{major}").cudaMemcpyBatchAsync
    except (OSError, AttributeError):
        return None
    pointer = ctypes.c_void_p
    arguments = [pointer, pointer, pointer, ctypes.c_size_t]
    arguments += [pointer, pointer, ctypes.c_size_t, pointer]
    if hip:
        arguments.insert(7, pointer)
    copy.argtypes = arguments
    copy.restype = ctypes.c_int
    if not hip:
        return copy
    # HIP has an argument more, for the index of a copy that failed, and does not
    # support attributes.
    return lambda dsts, srcs, sizes, count, attrs, indices, num_attrs, stream: copy(
        dsts, srcs, sizes, count, None, None, 0, None, stream
    )


class BatchCopy:
    """Many small copies from pinned host memory in one submission.

    One call per copy costs more time on the host than the copies take."""

    def __init__(self) -> None:
        self._copy = _load_batch_copy()
        # 1: sources are read in stream order, like those of cudaMemcpyAsync.
        self._attributes = _MemcpyAttributes(srcAccessOrder=1)
        self._first = ctypes.c_size_t(0)

    @property
    def available(self) -> bool:
        return self._copy is not None

    def __call__(
        self,
        targets: np.ndarray,
        sources: np.ndarray,
        sizes: np.ndarray,
        stream: torch.cuda.Stream,
    ) -> None:
        """All arrays are uint64."""
        error = self._copy(
            targets.ctypes.data,
            sources.ctypes.data,
            sizes.ctypes.data,
            len(sizes),
            ctypes.addressof(self._attributes),
            ctypes.addressof(self._first),
            1,
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"The batched copy of experts failed with error {error}")


def _load_wait_value():
    """`hipStreamWaitValue32` as `wait(stream, address, value)`: the stream stops
    until the int32 at `address` is at least `value`. Else None.

    Not on CUDA: there the first launch of a kernel (CUDA loads modules lazily, and
    Triton compiles at first use) waits for the whole device, and so for a stream
    that waits for the host, which waits for that launch."""
    hip = torch.version.hip
    if not hip:
        return None
    try:
        function = ctypes.CDLL(
            f"libamdhip64.so.{hip.split('.')[0]}"
        ).hipStreamWaitValue32
    except (OSError, AttributeError):
        return None
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint,
        ctypes.c_uint32,
    ]
    function.restype = ctypes.c_int

    def wait(stream: torch.cuda.Stream, address: int, value: int) -> None:
        # 0: until greater or equal, of all bits.
        error = function(stream.cuda_stream, address, value, 0, 0xFFFFFFFF)
        if error:
            raise RuntimeError(f"Waiting for a value on a stream failed: {error}")

    return wait


class ExpertGates:
    """Lets the GPU run layers whose experts it has, without asking the host.

    After routing, a layer reports to host memory which experts it needs and
    whether it found a slot for all of them. If so, it goes on. If not, its stream
    waits at this gate until the host has copied the missing ones. Until then the
    GPU runs nothing, so the host may replace any other expert."""

    # A report is [2 * pass + (1 if all were found), id + ID_RANGE * pass, ...].
    # The host may see its numbers change in any order, so each names its pass (the
    # ids modulo 2**32).
    ID_RANGE = 1024

    def __init__(
        self, num_layers: int, max_ids: int, device: torch.device, wait
    ) -> None:
        self._wait = wait
        self._host = torch.zeros(
            (num_layers, 1 + max_ids), dtype=torch.int32, pin_memory=True
        )
        self._reports = self._host.numpy()
        self._gpu_reports = current_platform.get_accelerator_view_from_cpu_tensor(
            self._host
        )
        self._step = torch.full(
            (1 + max_ids,), self.ID_RANGE, dtype=torch.int32, device=device
        )
        self._step[0] = 2
        self._passes = [0] * num_layers
        # (layer, pass, number of routed ids), oldest first.
        self.queued: deque[tuple[int, int, int]] = deque()

    @staticmethod
    def look_up(ids: torch.Tensor, slot_of: torch.Tensor) -> torch.Tensor:
        """The report of pass 0. The last of `slot_of` stands for no expert."""
        # Every operation here runs once per layer and step, so as few as will do.
        unknown = ids // (slot_of.numel() - 1)
        lowest = (slot_of[ids] + unknown).amin().view(1)
        return torch.cat(((lowest >> 31) + 1, ids.flatten())).int()

    def enter(self, layer: int, report: torch.Tensor) -> None:
        self._passes[layer] += 1
        number = self._passes[layer]
        size = report.numel()
        torch.add(
            report,
            self._step[:size],
            alpha=number,
            out=self._gpu_reports[layer, :size],
        )
        self._wait(
            torch.cuda.current_stream(),
            self._host.data_ptr() + layer * self._reports.strides[0],
            2 * number + 1,
        )
        self.queued.append((layer, number, size))

    def oldest(self) -> tuple[int, np.ndarray, bool] | None:
        """The oldest queued layer, its routed ids and whether the GPU found them
        all, or None if the GPU has not come to it."""
        layer, number, size = self.queued[0]
        report = self._reports[layer, :size]
        state = int(report[0]) - 2 * number
        if not 0 <= state <= 1:
            return None
        ids = (report[1:].astype(np.int64) - number * self.ID_RANGE) & 0xFFFFFFFF
        if ids.max() >= self.ID_RANGE:
            return None
        self.queued.popleft()
        return layer, ids, state == 1

    def open(self, layer: int) -> None:
        self._reports[layer, 0] = 2 * self._passes[layer] + 1


class ExpertCacheOffloader(BaseOffloader):
    """Keep routed experts in host memory and the most used ones on the GPU."""

    caches_experts = True

    def __init__(self, cache_bytes: int, directory: str | None = None) -> None:
        self.cache_bytes = cache_bytes
        self.directory = directory
        self.pin_memory = should_pin_memory()
        self._layers: list[RoutedExperts] = []
        self._embedding: nn.Module | None = None
        # The router of each layer, or None if the layer cannot be guessed.
        self._gates: list[nn.Module | None] = []
        # The last layer of each model.
        self._last_layers: set[int] = set()
        self.slots: ExpertSlots | None = None
        self._logged_at = 0.0

    # --- loading ------------------------------------------------------------

    def empty_host_like(
        self, tensor: torch.Tensor, pin_memory: bool = True
    ) -> torch.Tensor:
        if self.directory is None:
            return torch.empty_like(tensor, device="cpu", pin_memory=self.pin_memory)
        # Unlinked at once: the space is freed with the last mapping.
        fd, path = tempfile.mkstemp(prefix="vllm-experts-", dir=self.directory)
        try:
            os.posix_fallocate(fd, 0, max(1, tensor.numel() * tensor.element_size()))
            mapped = torch.from_file(
                path, shared=True, size=tensor.numel(), dtype=tensor.dtype
            )
        finally:
            os.close(fd)
            os.unlink(path)
        return mapped.view(tensor.shape)

    def wrap_modules(
        self, modules_generator: Generator[nn.Module, None, None], prefix: str = ""
    ) -> list[nn.Module]:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        # Such a server often shares its GPU. Repacking experts during loading
        # would otherwise let the allocator grow over all of the free memory.
        config = get_current_vllm_config_or_none()
        if config is not None and current_platform.is_cuda_alike():
            torch.cuda.set_per_process_memory_fraction(
                config.cache_config.gpu_memory_utilization
            )
        modules = []
        # The first layer of a model does not follow on the last of another one.
        follows = False
        for module in modules_generator:
            gates = [
                child
                for name, child in module.named_modules()
                if name.split(".")[-1] == "gate"
                and getattr(child, "weight", None) is not None
                and getattr(child, "bias", None) is None
            ]
            for child in module.modules():
                if isinstance(child, RoutedExperts):
                    self._layers.append(child)
                    known = follows and len(gates) == 1
                    self._gates.append(gates[0] if known else None)
                    follows = True
                    for p in child.parameters(recurse=False):
                        # Loading fills it, so there is nothing to copy.
                        p.data = self.empty_host_like(p.data)
            modules.append(module)
        if self._layers:
            self._last_layers.add(len(self._layers) - 1)
        return modules

    def wrap_embedding(self, embedding: nn.Module) -> None:
        """Keep the token embeddings in pinned memory, where the GPU reads them.

        A step reads one row per token, so the GPU memory is worth more as room
        for experts."""
        if not is_uva_available():
            return
        self._embedding = embedding
        weight = embedding.weight
        weight.data = torch.empty_like(weight.data, device="cpu", pin_memory=True)

    def _bind_embedding(self) -> None:
        if self._embedding is None:
            return
        weight = self._embedding.weight
        # The view does not keep the memory alive.
        self._embedding_host = (
            weight.data if weight.data.is_pinned() else weight.data.pin_memory()
        )
        weight.data = current_platform.get_accelerator_view_from_cpu_tensor(
            self._embedding_host
        )

    # --- after loading ------------------------------------------------------

    def post_init(self) -> None:
        if not self._layers:
            raise ValueError(
                "expert_cache_gb is set, but the model has no routed experts that "
                "can be offloaded."
            )
        self._bind_embedding()
        # What repacking the experts for the kernels left in the allocator.
        torch.accelerator.empty_cache()
        first = self._layers[0]
        self.num_experts = first.local_num_experts
        names = self._check_layers()
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        host = {n: getattr(first, n).data for n in names}
        expert_bytes = sum(t[0].numel() * t.element_size() for t in host.values())
        total = len(self._layers) * self.num_experts
        num_slots = min(total, int(self.cache_bytes // expert_bytes))
        if num_slots < first.top_k:
            raise ValueError(
                f"expert_cache_gb={self.cache_bytes / 2**30:.2f} holds {num_slots} "
                f"experts of {expert_bytes / 2**20:.2f} MiB; a token needs "
                f"{first.top_k} per layer."
            )
        if num_slots < self.num_experts and self._is_triton(first):
            # Its kernels leave the rows of skipped experts as they were.
            raise ValueError(
                f"expert_cache_gb={self.cache_bytes / 2**30:.2f} holds {num_slots} "
                f"experts; the triton MoE backends need room for {self.num_experts}."
            )
        self.slots = ExpertSlots(len(self._layers), self.num_experts, num_slots)
        self._pool = {
            n: torch.zeros((num_slots, *t.shape[1:]), dtype=t.dtype, device=device)
            for n, t in host.items()
        }
        self._host: list[dict[str, torch.Tensor]] = []
        for index, layer in enumerate(self._layers):
            tensors = {n: getattr(layer, n).data for n in names}
            if self.directory is None and self.pin_memory:
                # The copies below then are DMA transfers on the compute stream.
                tensors = {
                    n: t if t.is_pinned() else t.cpu().pin_memory()
                    for n, t in tensors.items()
                }
            self._host.append(tensors)
            self._bind_pool(layer, index)
        self._staging = (
            {
                n: torch.empty(
                    (min(num_slots, self.num_experts), *t.shape[1:]),
                    dtype=t.dtype,
                    pin_memory=self.pin_memory,
                )
                for n, t in host.items()
            }
            if self.directory is not None
            else None
        )
        pin = self.pin_memory
        # One entry per pass over a layer; each layer waits for the one before.
        # The last column stands for ids that name no expert.
        self._renames = torch.empty(
            (256, self.num_experts + 1), dtype=torch.int32, pin_memory=pin
        )
        self._next_rename = 0
        self._ids = torch.empty(MAX_IDS_TO_COPY, dtype=torch.int32, pin_memory=pin)
        self._guesses = torch.empty(
            MAX_TOKENS_TO_GUESS * first.top_k, dtype=torch.int32, pin_memory=pin
        )
        self._flags = torch.empty(
            self.num_experts + 1, dtype=torch.uint8, pin_memory=pin
        )
        self._gpu_flags = torch.empty(
            self.num_experts + 1, dtype=torch.uint8, device=device
        )
        # What `slot_of` was when each layer last ran, for the kernels to read.
        self._gpu_slot_of = torch.full(
            (len(self._layers), self.num_experts + 1),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._batch_copy = BatchCopy() if pin else None
        if self._batch_copy is not None and not self._batch_copy.available:
            self._batch_copy = None
        hosts = self._host if self._staging is None else [self._staging]
        address = lambda tensors: [tensors[n].data_ptr() for n in names]  # noqa: E731
        self._host_addresses = np.array([address(t) for t in hosts], dtype=np.uint64)
        self._pool_addresses = np.array(address(self._pool), dtype=np.uint64)
        self._sizes = np.array(
            [host[n][0].numel() * host[n].element_size() for n in names],
            dtype=np.uint64,
        )
        self._event = torch.cuda.Event()
        wait = None
        if (
            self._batch_copy is not None
            and self._staging is None
            and num_slots >= MIN_SHARE_FOR_GATES * total
            and self.num_experts < ExpertGates.ID_RANGE
            and is_uva_available()
        ):
            wait = _load_wait_value()
        self._expert_gates = None
        if wait is not None:
            self._expert_gates = ExpertGates(
                len(self._layers), MAX_TOKENS_FOR_GATES * first.top_k, device, wait
            )
        # Streams of one priority can share a hardware queue on ROCm. The copies
        # that open a gate must not queue up behind it.
        self._copy_stream = torch.cuda.Stream(priority=-1 if wait else 0)
        self._copied = torch.cuda.Event()
        for i, gate in enumerate(self._gates):
            if gate is not None and gate.weight.shape[0] != self.num_experts:
                self._gates[i] = None
        logger.info(
            "Expert offload: %d routed experts (%s GiB) in %s, %d of them (%s GiB) "
            "cached on the GPU.",
            total,
            format_gib(total * expert_bytes),
            "host memory" if self.directory is None else self.directory,
            num_slots,
            format_gib(num_slots * expert_bytes),
        )

    def _check_layers(self) -> list[str]:
        """The per-expert tensors of every layer, or an error that says what
        about this model or backend cannot be offloaded."""
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )
        from vllm.model_executor.layers.fused_moe.experts.rdna3_moe import (
            Rdna3WNA16Experts,
        )
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonWNA16Experts,
        )

        supported = (MarlinExperts, Rdna3WNA16Experts, TritonWNA16Experts)

        layouts = set()
        for layer in self._layers:
            kernel = getattr(layer.quant_method, "moe_kernel", None)
            experts = getattr(kernel, "fused_experts", None)
            # These read all weights through the arguments and the quant config.
            if not isinstance(experts, supported):
                raise ValueError(
                    "Expert offload supports the marlin, rdna3 and triton (int4, int8) "
                    f"MoE backends, not {type(experts).__name__}; set --moe-backend."
                )
            parallel = layer.moe_config.moe_parallel_config
            if parallel.use_ep or parallel.dp_size > 1 or parallel.enable_eplb:
                raise ValueError(
                    "Expert offload does not support expert or data parallelism."
                )
            layouts.add(
                tuple((n, p.dtype, tuple(p.shape)) for n, p in _expert_tensors(layer))
            )
        if len(layouts) != 1:
            raise ValueError(
                "Expert offload needs the same expert layout in all layers."
            )
        layout = layouts.pop()
        for name, _, shape in layout:
            if not shape or shape[0] != self.num_experts:
                raise ValueError(f"Expert offload: {name} {shape} is not per expert.")
        return [name for name, _, _ in layout]

    @staticmethod
    def _is_triton(layer: RoutedExperts) -> bool:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonWNA16Experts,
        )

        kernel = getattr(layer.quant_method, "moe_kernel", None)
        return isinstance(getattr(kernel, "fused_experts", None), TritonWNA16Experts)

    def _bind_pool(self, layer: RoutedExperts, index: int) -> None:
        """Make the layer's kernel read the pool in place of the layer's experts."""
        for name, tensor in self._pool.items():
            getattr(layer, name).data = tensor
        method = getattr(layer.quant_method, "old_quant_method", layer.quant_method)
        config = method.get_fused_moe_quant_config(layer)
        method.moe_quant_config = layer.quant_method.moe_quant_config = config
        layer.quant_method.moe_kernel.fused_experts.quant_config = config
        layer.global_num_experts = self.num_experts + 1
        layer.expert_cache = self
        layer.expert_cache_index = index

    # --- execution ----------------------------------------------------------

    def run(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if min(self.num_experts, topk_ids.numel()) <= self.slots.num_slots:
            # Only the copies depend on the routing. The kernel stays in the CUDA
            # graph: launching it from Python costs more than it runs.
            index = layer.expert_cache_index
            gates = self._expert_gates
            if gates is not None and x.shape[0] <= MAX_TOKENS_FOR_GATES:
                slot_of = self._gpu_slot_of[index]
                known = self._known(topk_ids)
                _enter_gate(self, index, gates.look_up(known, slot_of))
                return self._apply(layer, x, topk_weights, known, slot_of)
            _fetch_experts(self, index, topk_ids, self._guess_next(index, x))
            return self._apply(
                layer,
                x,
                topk_weights,
                self._known(topk_ids),
                self._gpu_slot_of[index],
            )
        output = torch.empty_like(x)
        _run_passes(self, layer, x, topk_weights, topk_ids, output)
        return output

    def _guess_next(self, index: int, x: torch.Tensor) -> torch.Tensor | None:
        """Ids of experts that the next layer will probably use, best first."""
        gate = self._gates[index + 1] if index + 1 < len(self._gates) else None
        if gate is None or not MAX_GUESSES or x.shape[0] > MAX_TOKENS_TO_GUESS:
            return None
        logits = x.to(gate.weight.dtype) @ gate.weight.T
        return logits.topk(self._layers[0].top_k).indices.T.flatten().int()

    def _apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        known_ids: torch.Tensor,
        slot_of: torch.Tensor,
    ) -> torch.Tensor:
        # The kernels find experts in the pool as they find them on a rank that
        # holds some of them, and skip those that `slot_of` maps to -1.
        return layer.quant_method.moe_kernel.apply(
            x,
            *layer.expert_weights(),
            topk_weights,
            known_ids.int(),
            activation=layer.activation,
            global_num_experts=slot_of.numel(),
            expert_map=slot_of,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=None,
            shared_experts_input=None,
        )

    def _begin_layer(self, index: int) -> None:
        if index == 0:
            self.slots.begin_step()
            self._log_hit_rate()

    def enter_gate(self, index: int, report: torch.Tensor) -> None:
        if BreakableCUDAGraphCapture.current() is not None:
            # Nothing has run, so the report is arbitrary.
            return
        self._expert_gates.enter(index, report)
        # What follows the last layer may wait for the GPU.
        self._serve_gates(0 if index in self._last_layers else MAX_LAYERS_AHEAD)

    def _serve_gates(self, may_wait: int) -> None:
        """Do the host's part for the layers that the GPU has come to, until at
        most `may_wait` are left."""
        gates = self._expert_gates
        while gates.queued:
            arrived = gates.oldest()
            if arrived is None:
                if len(gates.queued) <= may_wait:
                    return
                time.sleep(0)
                continue
            index, ids, found = arrived
            self._begin_layer(index)
            experts = np.unique(ids)
            experts = experts[experts < self.num_experts]
            missing, slots = self.slots.assign(index, experts)
            if found:
                if len(missing):
                    raise RuntimeError("The GPU's table of expert slots is out of date")
                continue
            self._copy(index, missing, slots, self._tables(self.slots.changed))
            self._copied.record(self._copy_stream)
            with gpu_sync_allowed():
                self._copied.synchronize()
            gates.open(index)

    def fetch(
        self, index: int, topk_ids: torch.Tensor, guesses: torch.Tensor | None
    ) -> None:
        self._begin_layer(index)
        if guesses is not None:
            self._guesses[: guesses.numel()].copy_(guesses, non_blocking=True)
        experts = self._routed_experts(topk_ids)
        self._load(index, *self.slots.assign(index, experts))
        limit = MAX_GUESSES
        if guesses is not None:
            likely = self._guesses[: guesses.numel()].numpy()
            likely = likely[(likely >= 0) & (likely < self.num_experts)]
        elif (
            2 * len(experts) > self.num_experts
            and index + 1 < len(self._gates)
            and self._gates[index + 1] is not None
        ):
            # A long prompt: the next layer will use most of its experts too, but
            # not all, and copying takes longer than this layer. So half of them.
            likely = self.slots.by_use(index + 1)[: self.num_experts // 2]
            limit = len(likely)
        else:
            return
        if self._staging is None:
            self._copy(index + 1, *self.slots.guess(index + 1, likely, experts, limit))
        else:
            likely = likely[self.slots.slot_of[index + 1][likely] < 0]
            for tensor in self._host[index + 1].values():
                _read_ahead(tensor, likely)

    def _routed_experts(self, topk_ids: torch.Tensor) -> np.ndarray:
        """The distinct experts in `topk_ids`. Waits for the GPU.

        Ignores ids that name no expert: -1 marks padding, and while a CUDA
        graph is captured the routing has not run and the ids are arbitrary."""
        count = topk_ids.numel()
        if count <= MAX_IDS_TO_COPY:
            self._ids[:count].copy_(topk_ids.flatten(), non_blocking=True)
        else:
            self._gpu_flags.zero_()
            self._gpu_flags.index_fill_(0, self._known(topk_ids).flatten(), 1)
            self._flags.copy_(self._gpu_flags, non_blocking=True)
        self._event.record()
        with gpu_sync_allowed():
            self._event.synchronize()
        if count <= MAX_IDS_TO_COPY:
            experts = np.unique(self._ids[:count].numpy())
            return experts[(experts >= 0) & (experts < self.num_experts)]
        return np.flatnonzero(self._flags.numpy()[:-1])

    def _known(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """`topk_ids` with `num_experts` in place of ids that name no expert."""
        # Negative ones become large.
        return (topk_ids.long() & 0xFFFFFFFF).clamp_max_(self.num_experts)

    def _load(self, index: int, experts: np.ndarray, slots: np.ndarray) -> None:
        """Copy `experts` of a layer to pool `slots`, and the layer's slot table.

        The current stream waits for the copies. They do not wait for it: the
        slots must not be in use."""
        # A layer's table is copied when it runs, but gates look at it before.
        gated = self._expert_gates is not None
        tables = self._tables({index, *(self.slots.changed if gated else ())})
        self._copy(index, experts, slots, tables)
        self._copied.record(self._copy_stream)
        self._copied.wait(torch.cuda.current_stream())

    def _tables(self, layers: set[int]) -> list[tuple[int, torch.Tensor]]:
        """The slot tables of `layers` in pinned memory, to copy to the GPU."""
        tables = []
        for layer in layers:
            row = self._renames[self._next_rename]
            self._next_rename = (self._next_rename + 1) % len(self._renames)
            row.numpy()[:-1] = self.slots.slot_of[layer]
            row.numpy()[-1] = -1
            tables.append((layer, row))
        self.slots.changed -= layers.copy()
        return tables

    def _copy(
        self,
        index: int,
        experts: np.ndarray,
        slots: np.ndarray,
        tables: Sequence[tuple[int, torch.Tensor]] = (),
    ) -> None:
        if not len(experts) and not tables:
            return
        if self._staging is None:
            source, rows = self._host[index], experts
        else:
            self._read(index, experts)
            source, rows = self._staging, np.arange(len(experts))
        if self._batch_copy is None:
            with torch.cuda.stream(self._copy_stream):
                for layer, table in tables:
                    self._gpu_slot_of[layer].copy_(table, non_blocking=True)
                for name, pool in self._pool.items():
                    host = source[name]
                    for i, slot in zip(rows.tolist(), slots.tolist()):
                        pool[slot].copy_(host[i], non_blocking=True)
            return
        sizes = self._sizes
        hosts = self._host_addresses[index if self._staging is None else 0]
        sources = hosts + rows.astype(np.uint64)[:, None] * sizes
        targets = self._pool_addresses + slots.astype(np.uint64)[:, None] * sizes
        lengths = np.tile(sizes, len(rows))
        if tables:
            size = np.uint64(tables[0][1].numel() * tables[0][1].element_size())
            rows = np.array([layer for layer, _ in tables], dtype=np.uint64)
            sources = np.append(
                sources, np.array([t.data_ptr() for _, t in tables], dtype=np.uint64)
            )
            targets = np.append(
                targets, np.uint64(self._gpu_slot_of.data_ptr()) + rows * size
            )
            lengths = np.append(lengths, np.full(len(tables), size, dtype=np.uint64))
        self._batch_copy(
            np.ascontiguousarray(targets),
            np.ascontiguousarray(sources),
            lengths,
            self._copy_stream,
        )

    def _read(self, index: int, experts: np.ndarray) -> None:
        """Read `experts` of a layer from their files to the staging buffer."""
        source = self._host[index]
        # Reads what is not in the page cache in parallel, not fault by fault.
        for name in self._staging:
            _read_ahead(source[name], experts)
        rows = torch.from_numpy(experts.astype(np.int64))
        for name, staging in self._staging.items():
            torch.index_select(source[name], 0, rows, out=staging[: len(experts)])

    def _log_hit_rate(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        self._logged_at = now
        hits, misses = self.slots.hits, self.slots.misses
        self.slots.hits = self.slots.misses = 0
        if hits + misses:
            logger.info(
                "Expert offload: %.1f%% of %d routed experts were on the GPU.",
                100 * hits / (hits + misses),
                hits + misses,
            )

    def run_passes(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        slots = self.slots
        index = layer.expert_cache_index
        self._begin_layer(index)
        experts = self._routed_experts(topk_ids)
        output.zero_()
        known = self._known(topk_ids)
        # Runs a group of the experts at a time and adds up the results.
        for start in range(0, len(experts), slots.num_slots):
            group = experts[start : start + slots.num_slots]
            if start:
                # The GPU may still read the slots of the group before.
                self._event.record()
                with gpu_sync_allowed():
                    self._event.synchronize()
            self._load(index, *slots.assign(index, group))
            # Experts of an earlier group may still have a slot.
            others = torch.ones(self.num_experts + 1, dtype=torch.bool)
            others[torch.from_numpy(group.astype(np.int64))] = False
            slot_of = self._gpu_slot_of[index].masked_fill(others.to(x.device), -1)
            output.add_(self._apply(layer, x, topk_weights, known, slot_of))


@eager_break_during_capture(in_full_graphs=True)
def _fetch_experts(
    cache: ExpertCacheOffloader,
    index: int,
    topk_ids: torch.Tensor,
    guesses: torch.Tensor | None,
) -> None:
    """Runs between CUDA graph segments: what to copy depends on the routing."""
    cache.fetch(index, topk_ids, guesses)


@eager_break_during_capture(in_full_graphs=True)
def _enter_gate(cache: ExpertCacheOffloader, index: int, report: torch.Tensor) -> None:
    """Runs between CUDA graph segments: no graph can wait for the host."""
    cache.enter_gate(index, report)


@eager_break_during_capture(in_full_graphs=True)
def _run_passes(
    cache: ExpertCacheOffloader,
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
) -> None:
    cache.run_passes(layer, x, topk_weights, topk_ids, output)
