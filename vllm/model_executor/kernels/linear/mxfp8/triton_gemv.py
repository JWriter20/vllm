# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M MXFP8 W8A8 linear with the activation quantization fused in.

For decode-sized batches the FlashInfer CUTLASS MXFP8 GEMM needs a separate
activation-quantize launch. This kernel quantizes the activation rows inside
every program (E4M3 values, one E8M0 scale per 32: the same codes as
FlashInfer's `mxfp8_quantize`) and feeds them with the CUTLASS weight layout
(E4M3 rows, F8_128x4 swizzled scales) to the block-scaled MMA via
`tl.dot_scaled`, accumulating K in the same order as the CUTLASS kernel.

With `silu_mul` the SwiGLU that produces the activation is fused in too:
`x = silu(gate) * up`, rounded as vLLM's `silu_and_mul`.
"""

import json

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

# Rows served by one MMA tile (16 or 32); larger batches use the GEMM.
MAX_M = 32
# Largest layer computed as extra rows next to another GEMV.
MAX_EXTRA_ROWS = 256


def use_small_m_gemv(layer: torch.nn.Module, x: torch.Tensor, k: int) -> bool:
    """Whether `layer` runs `x` (an unquantized [..., k] activation) as a GEMV.

    Only the lm_head by default: the GEMM reads its weights at well below the
    memory bandwidth, while smaller layers only break even."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    return (
        envs.VLLM_MXFP8_SMALL_M_GEMV
        and (envs.VLLM_MXFP8_GEMV_LAYERS or isinstance(layer, ParallelLMHead))
        and x.numel() <= MAX_M * x.shape[-1]
        and k % 128 == 0
        and x.stride(-1) == 1
        and not torch.compiler.is_compiling()
    )


def fused_mxfp8_linear(
    linear: torch.nn.Module,
    x: torch.Tensor,
    extra_linear: torch.nn.Module | None = None,
    silu_mul: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """`linear(x)`, or `linear(silu_and_mul(x))` with `silu_mul`, as one GEMV
    when `linear` is a plain (no LoRA, no bias, unsharded) FlashInfer CUTLASS
    MXFP8 layer and `x` is small; else None. With `extra_linear` (a plain BF16
    or Marlin MXFP8 layer of the same input), returns `(linear(x),
    extra_linear(x))` from the same launch, or None."""
    from .flashinfer import FlashInferCutlassMxfp8LinearKernel

    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    if not (
        _is_plain(linear)
        and isinstance(kernel, FlashInferCutlassMxfp8LinearKernel)
        and x.dim() == 2
        and use_small_m_gemv(linear, x, linear.weight.shape[1])
    ):
        return None
    extra = {}
    if extra_linear is not None:
        extra_weights = _extra_weights(extra_linear)
        if extra_weights is None:
            return None
        extra["extra_weight"], extra["extra_scale"] = extra_weights
    return mxfp8_gemv(
        x,
        linear.weight,
        linear.weight_scale,
        linear.output_size_per_partition,
        linear.params_dtype,
        silu_mul=silu_mul,
        **extra,
    )


def _is_plain(linear: torch.nn.Module) -> bool:
    from vllm.model_executor.layers.linear import LinearBase

    return (
        isinstance(linear, LinearBase) and linear.bias is None and linear.tp_size == 1
    )


def _extra_weights(
    linear: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """(weight, E8M0 scale or None) of a layer the extra rows can compute."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if not _is_plain(linear):
        return None
    if isinstance(linear.quant_method, UnquantizedLinearMethod):
        weight = linear.weight
        return (weight, None) if weight.dtype == torch.bfloat16 else None
    return getattr(linear, "mxfp8_w8a16", None)


@triton.jit
def _e8m0_exp(amax):
    """Biased E8M0 exponent of ceil_pow2(amax / 448), clamped to [0, 254]."""
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    e = (bits >> 23) & 0xFF
    e = e + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return tl.minimum(tl.maximum(e, 0), 254)


@triton.jit
def _pow2(e):
    """2 ** (e - 127) for an int32 biased exponent in [1, 254]."""
    return (e << 23).to(tl.float32, bitcast=True)


@triton.jit
def _activation(
    x_ptr,
    stride_xm,
    offs_m,
    mask_m,
    k0,
    SILU_MUL: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Activation chunk [BLOCK_M, BLOCK_K] at column k0, as fp32 values that
    are exact in the activation dtype."""
    offs_k = k0 + tl.arange(0, BLOCK_K)
    ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    m2 = mask_m[:, None]
    if not SILU_MUL:
        return tl.load(ptrs, m2, 0.0).to(tl.float32)
    else:
        g = tl.load(ptrs, m2, 0.0).to(tl.float32)
        u = tl.load(ptrs + K, m2, 0.0).to(tl.float32)
        # As silu_and_mul: IEEE division and expf, SiLU rounded first.
        e = tl.extra.cuda.libdevice.exp(-g)
        s = tl.math.div_rn(g, 1.0 + e).to(x_ptr.dtype.element_ty).to(tl.float32)
        return (s * u).to(x_ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _extra_rows(
    x_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    stride_xm,
    offs_m,
    mask_m,
    r0,
    R,
    K: tl.constexpr,
    EXTRA_SCALED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """`out[m, r0:r0+16] = x[m] @ w[r0:r0+16].T` on the BF16 MMA with fp32
    accumulation, for BF16 `w` or (EXTRA_SCALED) E4M3 `w` with row-major E8M0
    scales `ws` [R, K // 32], dequantized exactly to BF16 (W8A16)."""
    NB: tl.constexpr = BLOCK_K // 32
    offs_r = r0 + tl.arange(0, 16)
    mask_r = offs_r < R
    acc = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask_m[:, None], 0.0
        )
        w = tl.load(w_ptr + offs_k[:, None] + offs_r[None, :] * K, mask_r[None, :], 0.0)
        if EXTRA_SCALED:
            c = k0 // 32 + tl.arange(0, NB)
            e = tl.load(
                ws_ptr + offs_r[None, :] * (K // 32) + c[:, None], mask_r[None, :], 127
            )
            w3 = tl.reshape(w.to(tl.float32), [NB, 32, 16])
            w3 = w3 * _pow2(e.to(tl.int32))[:, None, :]
            w = tl.reshape(w3, [BLOCK_K, 16]).to(tl.bfloat16)
        acc = tl.dot(x, w, acc)
    tl.store(
        out_ptr + offs_m[:, None] * R + offs_r[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask_m[:, None] & mask_r[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _mxfp8_gemv_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    extra_w_ptr,
    extra_ws_ptr,
    extra_out_ptr,
    M,
    N,
    R,
    stride_xm,
    stride_om,
    K: tl.constexpr,
    KT: tl.constexpr,
    SILU_MUL: tl.constexpr,
    EXTRA_SCALED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    NB: tl.constexpr = BLOCK_K // 32
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    # The extra rows take the first programs so they never trail a wave.
    n_extra = tl.cdiv(R, 16)
    pid_n = tl.program_id(0) - n_extra
    if pid_n < 0:
        _extra_rows(
            x_ptr,
            extra_w_ptr,
            extra_ws_ptr,
            extra_out_ptr,
            stride_xm,
            offs_m,
            mask_m,
            tl.program_id(0) * 16,
            R,
            K,
            EXTRA_SCALED,
            BLOCK_M,
            BLOCK_K,
        )
    else:
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        # F8_128x4 swizzle of row n, scale column c:
        # (n // 128, c // 4, n % 32, (n % 128) // 32, c % 4)
        ws_row = (
            (offs_n // 128) * (KT * 512)
            + (offs_n % 32) * 16
            + ((offs_n % 128) // 32) * 4
        )
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            x = _activation(
                x_ptr,
                stride_xm,
                offs_m,
                mask_m,
                k0,
                SILU_MUL,
                K,
                BLOCK_M,
                BLOCK_K,
            )
            x3 = tl.reshape(x, [BLOCK_M, NB, 32])
            ex = _e8m0_exp(tl.max(tl.abs(x3), axis=2))
            xq = (x3 * _pow2(254 - ex)[:, :, None]).to(tl.float8e4nv)
            xq = tl.reshape(xq, [BLOCK_M, BLOCK_K])

            offs_k = k0 + tl.arange(0, BLOCK_K)
            w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None], mask_n[None, :])
            c = k0 // 32 + tl.arange(0, NB)
            ws_off = ws_row[:, None] + (c // 4)[None, :] * 512 + (c % 4)[None, :]
            ew = tl.load(ws_ptr + ws_off, mask_n[:, None], 0)
            acc = tl.dot_scaled(xq, ex.to(tl.uint8), "e4m3", w, ew, "e4m3", acc)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask_m[:, None] & mask_n[None, :],
        )


def _default_config(n: int, k: int, num_sms: int) -> tuple[int, int, int, int]:
    """(BLOCK_N, BLOCK_K, num_warps, num_stages) from a cold-weight sweep on an
    RTX 5060: the widest N tile giving programs to half of the SMs. N tiles of
    64 measured slower than both 32 and 128 there."""
    for block_n in (128, 32):
        if triton.cdiv(n, block_n) >= num_sms // 2:
            break
    else:
        block_n = 16
    return block_n, 128, 4, 3


def _load_tuned() -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """Per-(N, K) configs from `VLLM_MXFP8_GEMV_CONFIGS` (JSON written by
    `benchmarks/kernels/tune_mxfp8_gemv.py` on the target GPU)."""
    path = envs.VLLM_MXFP8_GEMV_CONFIGS
    if not path:
        return {}
    with open(path) as f:
        table = json.load(f)
    return {tuple(map(int, key.split(","))): tuple(cfg) for key, cfg in table.items()}


_TUNED: dict[tuple[int, int], tuple[int, int, int, int]] | None = None


# (n, k, silu_mul, m <= 16, device) -> config that compiled within the device limits.
_CONFIGS: dict[tuple[int, int, bool, bool, int], tuple[int, int, int, int]] = {}


def _shrink(cfg: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    block_n, block_k, num_warps, num_stages = cfg
    if num_stages > 2:
        return block_n, block_k, num_warps, num_stages - 1
    if block_k > 128:
        return block_n, block_k // 2, num_warps, 3
    return None


_NUM_SMS: dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    idx = device.index
    if idx is None:
        idx = torch.accelerator.current_device_index()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


def mxfp8_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    n_out: int,
    out_dtype: torch.dtype,
    *,
    silu_mul: bool = False,
    extra_weight: torch.Tensor | None = None,
    extra_scale: torch.Tensor | None = None,
    config: tuple[int, int, int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """`out[m, :n_out] = quant(x)[m] @ dequant(weight).T`.

    `weight` is [N_padded, K] E4M3 with the F8_128x4 swizzled E8M0 scales of
    the FlashInfer CUTLASS kernel. With `silu_mul`, `x` is [M, 2K] gate/up.
    With `extra_weight` ([R, K] BF16, or E4M3 with `extra_scale` [R, K // 32]
    E8M0; plain `x` only), extra programs also return `x @ extra_weight.T`
    ([M, R]) in BF16 x BF16 -> fp32 precision (W8A16 for E4M3).
    """
    _, k = weight.shape
    m = x.shape[0]
    assert m <= MAX_M and k % 128 == 0 and x.stride(-1) == 1
    assert x.shape[1] == (2 * k if silu_mul else k)
    out = torch.empty((m, n_out), dtype=out_dtype, device=x.device)
    extra_out = None
    if extra_weight is not None:
        assert not silu_mul and extra_weight.shape[1] == k
        assert extra_weight.is_contiguous()
        assert (extra_scale is not None) == (extra_weight.dtype != x.dtype)
        extra_out = x.new_empty((m, extra_weight.shape[0]))
    key = (n_out, k, silu_mul, m <= 16, x.device.index or 0)
    global _TUNED
    if _TUNED is None:
        _TUNED = _load_tuned()
    cfg = (
        config
        or _CONFIGS.get(key)
        or _TUNED.get((n_out, k))
        or _default_config(n_out, k, _num_sms(x.device))
    )
    while True:
        try:
            _launch(
                x,
                weight,
                weight_scale_swizzled,
                out,
                silu_mul,
                cfg,
                extra_weight,
                extra_scale,
                extra_out,
            )
            break
        except triton.runtime.errors.OutOfResources:
            if config is not None or (cfg := _shrink(cfg)) is None:
                raise
    if config is None:
        _CONFIGS[key] = cfg
    return out if extra_out is None else (out, extra_out)


def _launch(
    x,
    weight,
    weight_scale_swizzled,
    out,
    silu_mul,
    cfg,
    extra_weight,
    extra_scale,
    extra_out,
):
    m, n_out = out.shape
    k = weight.shape[1]
    block_n, block_k, num_warps, num_stages = cfg
    r = 0 if extra_weight is None else extra_weight.shape[0]
    _mxfp8_gemv_kernel[(triton.cdiv(n_out, block_n) + triton.cdiv(r, 16),)](
        x,
        weight,
        weight_scale_swizzled,
        out,
        extra_weight if extra_weight is not None else x,
        extra_scale if extra_scale is not None else x,
        extra_out if extra_out is not None else out,
        m,
        n_out,
        r,
        x.stride(0),
        out.stride(0),
        K=k,
        KT=triton.cdiv(k // 32, 4),
        SILU_MUL=silu_mul,
        EXTRA_SCALED=extra_scale is not None,
        BLOCK_M=16 if m <= 16 else 32,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
