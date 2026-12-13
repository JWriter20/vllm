# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_PREFIX_CACHE_REUSE_CREDITS: eviction passes over blocks that were hit."""

import pytest

from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash

pytestmark = pytest.mark.cpu_test


def _pool_with_hit_block(monkeypatch, credits):
    """8 usable cached free blocks; the oldest one was hit once or more."""
    monkeypatch.setenv("VLLM_PREFIX_CACHE_REUSE_CREDITS", str(credits))
    init_none_hash(sha256)
    pool = BlockPool(num_gpu_blocks=9, enable_caching=True, hash_block_size=4)
    request = make_request("r", list(range(32)), 4, sha256)
    blocks = pool.get_new_blocks(8)
    pool.cache_full_blocks(request, blocks, 0, 8, 4, 0)
    pool.free_blocks(blocks[:1])
    for _ in range(2):
        pool.touch(blocks[:1])
        pool.free_blocks(blocks[:1])
    pool.free_blocks(blocks[1:])
    return pool, request.block_hashes[0]


def _allocate(pool, num_blocks):
    blocks = pool.get_new_blocks(num_blocks)
    assert len({block.block_id for block in blocks}) == num_blocks
    return blocks


def test_plain_lru_by_default(monkeypatch):
    pool, key = _pool_with_hit_block(monkeypatch, 0)
    _allocate(pool, 1)
    assert pool.get_cached_block(key, [0]) is None


def test_hit_block_is_evicted_last(monkeypatch):
    pool, key = _pool_with_hit_block(monkeypatch, 2)
    held = _allocate(pool, 7)
    assert pool.get_cached_block(key, [0]) is not None
    # Nothing is pinned: the last free block is handed out all the same.
    assert pool.get_num_free_blocks() == 1
    held += _allocate(pool, 1)
    assert len({block.block_id for block in held}) == 8
    assert pool.get_cached_block(key, [0]) is None


def test_whole_pool_can_be_allocated_at_once(monkeypatch):
    pool, key = _pool_with_hit_block(monkeypatch, 3)
    _allocate(pool, 8)
    assert pool.get_num_free_blocks() == 0
    assert pool.get_cached_block(key, [0]) is None
