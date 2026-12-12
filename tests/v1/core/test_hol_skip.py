# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_SCHED_HOL_SKIP: a waiting request that fits may pass a head that does not."""

import time

import pytest

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


def _setup():
    # 10 usable blocks of 16 tokens. One running request holds 6 of them.
    scheduler = create_scheduler(num_blocks=11, block_size=16, max_num_batched_tokens=1024)
    running, big, small = (
        create_requests(1, num_tokens=90, req_ids=["running"])[0],
        create_requests(1, num_tokens=120, req_ids=["big"])[0],
        create_requests(1, num_tokens=20, req_ids=["small"])[0],
    )
    scheduler.add_request(running)
    out = scheduler.schedule()
    assert "running" in out.num_scheduled_tokens
    # Arrival order: big first, then small. big needs 8 blocks, 4 are free.
    scheduler.add_request(big)
    scheduler.add_request(small)
    return scheduler, big


def test_head_blocks_queue_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_SCHED_HOL_SKIP", raising=False)
    scheduler, _ = _setup()
    out = scheduler.schedule()
    assert "big" not in out.num_scheduled_tokens
    assert "small" not in out.num_scheduled_tokens


def test_small_request_passes_blocked_head(monkeypatch):
    monkeypatch.setenv("VLLM_SCHED_HOL_SKIP", "4")
    scheduler, _ = _setup()
    out = scheduler.schedule()
    assert "big" not in out.num_scheduled_tokens
    assert "small" in out.num_scheduled_tokens
    # The passed head keeps its place at the front of the waiting queue.
    assert scheduler.waiting.peek_request().request_id == "big"


def test_old_head_is_not_passed(monkeypatch):
    monkeypatch.setenv("VLLM_SCHED_HOL_SKIP", "4")
    monkeypatch.setenv("VLLM_SCHED_HOL_SKIP_MAX_AGE_S", "5")
    scheduler, big = _setup()
    big.arrival_time = time.time() - 60
    out = scheduler.schedule()
    assert "small" not in out.num_scheduled_tokens
