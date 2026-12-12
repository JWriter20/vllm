# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused small-batch LoRA kernel vs a torch reference.

Runs on GPU, or on CPU with TRITON_INTERPRET=1."""

import os

import pytest
import torch

from vllm.lora.ops.triton_ops.lora_fused_decode_op import (
    _lora_fused_small,
    lora_fused_small,
    lora_fused_small_supported,
)

DEV = "cuda" if torch.cuda.is_available() and not os.environ.get("TRITON_INTERPRET") else "cpu"
# The Triton CPU interpreter mis-handles bfloat16 loads; bf16 is checked on GPU.
NO_FLAG = torch.tensor([False])
if DEV == "cpu":
    # the registered custom op has a CUDA kernel only
    lora_fused_small = _lora_fused_small  # noqa: F811
DTYPES = [torch.float16] + ([torch.bfloat16] if DEV == "cuda" else [])


def _ref(y, x, a_list, b_list, mapping, scale, offset, add_inputs):
    y = y.clone().float()
    col = offset
    for a, b in zip(a_list, b_list):
        n = b.size(-2)
        for m in range(x.size(0)):
            s = int(mapping[m])
            if s < 0:
                continue
            t = (x[m].float() @ a[s, 0].float().T) * scale
            t = t.to(x.dtype).float()
            v = t @ b[s, 0].float().T
            if add_inputs:
                y[m, col : col + n] += v
            else:
                y[m, col : col + n] = v
        col += n
    return y


@pytest.mark.parametrize("M", [1, 3, 16, 17, 40])
@pytest.mark.parametrize(
    "K,ns", [(256, (384,)), (256, (256, 128)), (512, (256, 64, 64))]
)
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("dt", DTYPES)
def test_fused_small_matches_reference(M, K, ns, add_inputs, dt):
    torch.manual_seed(M * 7 + K)
    max_loras, r = 2, 16
    x = torch.randn(M, K, dtype=dt, device=DEV)
    a = tuple(
        torch.randn(max_loras, 1, r, K, dtype=dt, device=DEV) * 0.05 for _ in ns
    )
    b = tuple(
        torch.randn(max_loras, 1, n, r, dtype=dt, device=DEV) * 0.05 for n in ns
    )
    offset = 32
    y = torch.randn(M, offset + sum(ns) + 8, dtype=dt, device=DEV)
    if not add_inputs:
        # dual-stream use: the output is a fresh zero buffer
        y.zero_()
    mapping = torch.tensor([(m % 3) - 1 for m in range(M)], dtype=torch.int32, device=DEV)
    assert lora_fused_small_supported(x, a, b)
    ref = _ref(y, x, a, b, mapping, 0.5, offset, add_inputs)
    out = y.clone()
    lora_fused_small(out, x, list(a), list(b), mapping, NO_FLAG, 0.5, offset, add_inputs)
    # rows with slot -1 and columns outside the slices are untouched
    untouched = mapping < 0
    if add_inputs:
        assert torch.equal(out[untouched], y[untouched])
    assert torch.equal(out[:, :offset], y[:, :offset])
    assert torch.equal(out[:, offset + sum(ns) :], y[:, offset + sum(ns) :])
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_all_rows_without_lora_is_noop():
    dt = DTYPES[-1]
    x = torch.randn(4, 256, dtype=dt, device=DEV)
    a = (torch.randn(2, 1, 16, 256, dtype=dt, device=DEV),)
    b = (torch.randn(2, 1, 128, 16, dtype=dt, device=DEV),)
    y = torch.randn(4, 128, dtype=dt, device=DEV)
    out = y.clone()
    lora_fused_small(
        out, x, list(a), list(b), torch.full((4,), -1, dtype=torch.int32, device=DEV), NO_FLAG, 1.0
    )
    assert torch.equal(out, y)


def test_supported_limits():
    dt = torch.bfloat16
    x = torch.randn(65, 256, dtype=dt)
    a = (torch.randn(2, 1, 16, 256, dtype=dt),)
    b = (torch.randn(2, 1, 128, 16, dtype=dt),)
    assert not lora_fused_small_supported(x, a, b)
    assert lora_fused_small_supported(x[:64], a, b)
    assert not lora_fused_small_supported(x[:8], a * 4, b * 4)


def test_no_lora_flag_skips():
    dt = DTYPES[-1]
    x = torch.randn(2, 256, dtype=dt, device=DEV)
    a = [torch.randn(2, 1, 16, 256, dtype=dt, device=DEV)]
    b = [torch.randn(2, 1, 128, 16, dtype=dt, device=DEV)]
    y = torch.randn(2, 128, dtype=dt, device=DEV)
    out = y.clone()
    m = torch.zeros(2, dtype=torch.int32, device=DEV)
    lora_fused_small(out, x, a, b, m, torch.tensor([True]), 1.0)
    assert torch.equal(out, y)
