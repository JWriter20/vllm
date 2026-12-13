# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The small-M MXFP8 GEMV must reproduce FlashInfer's quantize + CUTLASS GEMM
bit for bit, with and without its fused prologues."""

import pytest
import torch

from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(120)):
    pytest.skip("requires SM120+ with FlashInfer MXFP8", allow_module_level=True)

from vllm.model_executor.kernels.linear.mxfp8.triton_gemv import mxfp8_gemv
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    layer_norm_fwd,
)
from vllm.utils import flashinfer as vllm_flashinfer


def _weight(n: int, k: int):
    mag = torch.randint(0, 0x7F, (n, k), device="cuda", dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), device="cuda", dtype=torch.uint8) << 7
    weight = (mag | sign).view(torch.float8_e4m3fn)
    scale = torch.randint(112, 122, (n, k // 32), device="cuda", dtype=torch.uint8)
    return weight, swizzle_mxfp8_scale(scale, M=n, K=k)


def _cutlass(x, weight, scale, n):
    xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
    out = vllm_flashinfer.mm_mxfp8(
        xq, weight.t(), xs, scale, out_dtype=torch.bfloat16, backend="cutlass"
    )
    return out[:, :n]


@pytest.mark.parametrize("n,k", [(12288, 2048), (2048, 4096), (4128, 2048)])
@pytest.mark.parametrize("m", [1, 3, 8, 16])
def test_small_m_gemv_matches_cutlass(n: int, k: int, m: int):
    torch.manual_seed(m)
    weight, scale = _weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
    out = mxfp8_gemv(x, weight, scale, n, torch.bfloat16)
    torch.testing.assert_close(out, _cutlass(x, weight, scale, n), atol=0, rtol=0)

    gate_up = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16) * 2
    act = torch.empty(m, k, device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(act, gate_up)
    out = mxfp8_gemv(gate_up, weight, scale, n, torch.bfloat16, silu_mul=True)
    torch.testing.assert_close(out, _cutlass(act, weight, scale, n), atol=0, rtol=0)

    core = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    z = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)[:, k:]
    norm_weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    normed = torch.empty_like(core)
    layer_norm_fwd(
        core,
        norm_weight.expand(k // 128, 128),
        None,
        1e-6,
        z=z,
        out=normed,
        group_size=128,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="silu",
    )
    out = mxfp8_gemv(
        core, weight, scale, n, torch.bfloat16, z=z, norm_weight=norm_weight, eps=1e-6
    )
    torch.testing.assert_close(out, _cutlass(normed, weight, scale, n), atol=0, rtol=0)


@pytest.mark.parametrize("m", [1, 8, 16])
def test_small_m_gemv_extra_bf16_rows(m: int):
    """The extra BF16 rows (a gate logit computed by the same launch) match an
    fp32 reference up to summation order; the main output is unchanged."""
    n, k = 1024, 2048
    torch.manual_seed(m)
    weight, scale = _weight(n, k)
    gate_w = torch.randn(1, k, device="cuda", dtype=torch.bfloat16) * 0.05
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out, gate = mxfp8_gemv(x, weight, scale, n, torch.bfloat16, extra_weight=gate_w)
    torch.testing.assert_close(out, _cutlass(x, weight, scale, n), atol=0, rtol=0)
    ref = (x.float() @ gate_w.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(gate, ref, atol=0, rtol=2**-7)
