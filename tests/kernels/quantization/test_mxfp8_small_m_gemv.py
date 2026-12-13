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
from vllm.utils.torch_utils import set_default_torch_dtype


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


def _marlin(x, weight, scale):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear,
        prepare_mxfp8_layer_for_marlin,
    )

    n, k = weight.shape
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    with set_default_torch_dtype(torch.bfloat16):  # as at model load
        prepare_mxfp8_layer_for_marlin(layer)
    return apply_mxfp8_marlin_linear(
        input=x,
        weight=layer.weight,
        weight_scale=layer.weight_scale,
        workspace=None,
        size_n=n,
        size_k=k,
        bias=None,
    )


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
    for gate in ("silu", "sigmoid"):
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
            activation=gate,
        )
        out = mxfp8_gemv(
            core,
            weight,
            scale,
            n,
            torch.bfloat16,
            z=z,
            norm_weight=norm_weight,
            eps=1e-6,
            gate=gate,
        )
        ref = _cutlass(normed, weight, scale, n)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("rows,scaled", [(1, False), (64, True)])
def test_small_m_gemv_extra_rows(m: int, rows: int, scaled: bool):
    """Extra rows (a BF16 gate logit, or a small E4M3 layer at W8A16
    precision) computed by the same launch match an fp32 reference up to
    summation order; the main output is unchanged."""
    n, k = 1024, 2048
    torch.manual_seed(m)
    weight, scale = _weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if scaled:
        extra, _ = _weight(rows, k)
        extra_scale = torch.randint(
            112, 122, (rows, k // 32), device="cuda", dtype=torch.uint8
        )
        dequant = extra.float() * torch.exp2(
            extra_scale.float() - 127
        ).repeat_interleave(32, dim=1)
    else:
        extra = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.05
        extra_scale, dequant = None, extra.float()
    out, extra_out = mxfp8_gemv(
        x,
        weight,
        scale,
        n,
        torch.bfloat16,
        extra_weight=extra,
        extra_scale=extra_scale,
    )
    torch.testing.assert_close(out, _cutlass(x, weight, scale, n), atol=0, rtol=0)
    ref = (x.float() @ dequant.t()).to(torch.bfloat16)
    tol = ref.abs().max().item() * 2**-8
    torch.testing.assert_close(extra_out, ref, atol=tol, rtol=2**-7)
    if scaled:
        # Same precision as the Marlin W8A16 kernel the extra rows replace.
        torch.testing.assert_close(
            extra_out, _marlin(x, extra, extra_scale), atol=tol, rtol=2**-7
        )
