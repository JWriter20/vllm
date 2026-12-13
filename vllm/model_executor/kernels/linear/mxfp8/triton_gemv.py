# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M MXFP8 W8A8 linear with the activation quantization fused in.

For decode-sized batches the FlashInfer CUTLASS MXFP8 GEMM needs a separate
activation-quantize launch. This kernel quantizes the activation rows inside
every program (E4M3 values, one E8M0 scale per 32: the same codes as
FlashInfer's `mxfp8_quantize`) and feeds them with the CUTLASS weight layout
(E4M3 rows, F8_128x4 swizzled scales) to the block-scaled MMA via
`tl.dot_scaled`, accumulating K in the same order as the CUTLASS kernel.

Optional prologues build the activation from other tensors first, fusing the
op that produced it:

- gated RMSNorm (`norm_weight`, `z`): `x = rmsnorm_per_group(core) * w *
  silu(z)` rounded once to the activation dtype, as `layer_norm_fwd_kernel`
  computes it for the GDN output norm.
- SwiGLU (`silu_mul`): `x = silu(gate) * up` as vLLM's `silu_and_mul`.
"""

import json

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

# Rows served by one MMA tile; larger batches use the GEMM.
MAX_M = 16


def use_small_m_gemv(x: torch.Tensor, k: int) -> bool:
    """Whether `x` (an unquantized [..., k] activation) takes the GEMV."""
    return (
        envs.VLLM_MXFP8_SMALL_M_GEMV
        and x.numel() <= MAX_M * x.shape[-1]
        and k % 128 == 0
        and x.stride(-1) == 1
        and not torch.compiler.is_compiling()
    )


def fused_mxfp8_linear(
    linear: torch.nn.Module, x: torch.Tensor, **prologue
) -> torch.Tensor | None:
    """`linear(prologue(x))` as one GEMV when `linear` is a plain (no LoRA,
    no bias, unsharded) FlashInfer CUTLASS MXFP8 layer and `x` is small;
    else None. `prologue` takes the `mxfp8_gemv` prologue arguments."""
    from vllm.model_executor.layers.linear import LinearBase

    from .flashinfer import FlashInferCutlassMxfp8LinearKernel

    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    if not (
        isinstance(linear, LinearBase)
        and isinstance(kernel, FlashInferCutlassMxfp8LinearKernel)
        and linear.bias is None
        and linear.tp_size == 1
        and x.dim() == 2
        and use_small_m_gemv(x, linear.weight.shape[1])
    ):
        return None
    return mxfp8_gemv(
        x,
        linear.weight,
        linear.weight_scale,
        linear.output_size_per_partition,
        linear.params_dtype,
        **prologue,
    )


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
    z_ptr,
    nw_ptr,
    stride_xm,
    stride_zm,
    offs_m,
    mask_m,
    k0,
    eps,
    PROLOGUE: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Activation chunk [BLOCK_M, BLOCK_K] at column k0, as fp32 values that
    are exact in the activation dtype."""
    offs_k = k0 + tl.arange(0, BLOCK_K)
    ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    m2 = mask_m[:, None]
    if PROLOGUE == 0:
        return tl.load(ptrs, m2, 0.0).to(tl.float32)
    elif PROLOGUE == 1:
        NG: tl.constexpr = BLOCK_K // GROUP
        offs_g = tl.arange(0, NG)
        offs_e = tl.arange(0, GROUP)
        off3 = (
            offs_m[:, None, None] * stride_xm
            + k0
            + offs_g[None, :, None] * GROUP
            + offs_e[None, None, :]
        )
        x = tl.load(x_ptr + off3, mask_m[:, None, None], 0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=2) / GROUP + eps)
        zoff = (
            offs_m[:, None, None] * stride_zm
            + k0
            + offs_g[None, :, None] * GROUP
            + offs_e[None, None, :]
        )
        z = tl.load(z_ptr + zoff, mask_m[:, None, None], 0.0).to(tl.float32)
        w = tl.load(nw_ptr + offs_e).to(tl.float32)
        y = x * rstd[:, :, None] * w[None, None, :]
        y = y * (z * tl.sigmoid(z))
        y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        return tl.reshape(y, [BLOCK_M, BLOCK_K])
    else:
        g = tl.load(ptrs, m2, 0.0).to(tl.float32)
        u = tl.load(ptrs + K, m2, 0.0).to(tl.float32)
        # As silu_and_mul: IEEE division and expf, SiLU rounded first.
        e = tl.extra.cuda.libdevice.exp(-g)
        s = tl.math.div_rn(g, 1.0 + e).to(x_ptr.dtype.element_ty).to(tl.float32)
        return (s * u).to(x_ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _bf16_rows(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_xm,
    offs_m,
    mask_m,
    R,
    K: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """`out[m, :R] = x[m] @ w[:R].T` for a few BF16 rows, fp32 accumulation."""
    offs_r = tl.arange(0, R_PAD)
    acc = tl.zeros([BLOCK_M, R_PAD], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask_m[:, None], 0.0
        )
        w = tl.load(
            w_ptr + offs_r[:, None] * K + offs_k[None, :], (offs_r < R)[:, None]
        )
        prod = x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :]
        acc += tl.sum(prod, axis=2)
    tl.store(
        out_ptr + offs_m[:, None] * R + offs_r[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask_m[:, None] & (offs_r < R)[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _mxfp8_gemv_kernel(
    x_ptr,
    z_ptr,
    nw_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    extra_w_ptr,
    extra_out_ptr,
    M,
    N,
    R,
    stride_xm,
    stride_zm,
    stride_om,
    eps,
    K: tl.constexpr,
    KT: tl.constexpr,
    PROLOGUE: tl.constexpr,
    GROUP: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    NB: tl.constexpr = BLOCK_K // 32
    # With extra rows, program 0 computes them so they never trail a wave.
    pid_n = tl.program_id(0) - tl.minimum(R, 1)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    if pid_n < 0:
        _bf16_rows(
            x_ptr,
            extra_w_ptr,
            extra_out_ptr,
            stride_xm,
            offs_m,
            mask_m,
            R,
            K,
            R_PAD,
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
                z_ptr,
                nw_ptr,
                stride_xm,
                stride_zm,
                offs_m,
                mask_m,
                k0,
                eps,
                PROLOGUE,
                K,
                GROUP,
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


# (n, k, prologue, device) -> config that compiled within the device limits.
_CONFIGS: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}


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
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    eps: float = 0.0,
    silu_mul: bool = False,
    extra_weight: torch.Tensor | None = None,
    config: tuple[int, int, int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """`out[m, :n_out] = quant(prologue(x))[m] @ dequant(weight).T`.

    `weight` is [N_padded, K] E4M3 with the F8_128x4 swizzled E8M0 scales of
    the FlashInfer CUTLASS kernel. With `silu_mul`, `x` is [M, 2K] gate/up.
    With `norm_weight` ([group]), `x` and `z` are [M, K] and the gated RMSNorm
    over groups of `norm_weight.numel()` columns is applied first.
    With `extra_weight` ([R, K] BF16, plain `x` only), one more program also
    returns `x @ extra_weight.T` ([M, R]).
    """
    _, k = weight.shape
    m = x.shape[0]
    assert m <= MAX_M and k % 128 == 0 and x.stride(-1) == 1
    prologue, group = 0, 32
    if norm_weight is not None:
        assert z is not None and z.stride(-1) == 1 and x.shape[1] == k
        prologue, group = 1, norm_weight.numel()
    elif silu_mul:
        assert x.shape[1] == 2 * k
        prologue = 2
    else:
        assert x.shape[1] == k
    out = torch.empty((m, n_out), dtype=out_dtype, device=x.device)
    extra_out = None
    if extra_weight is not None:
        assert prologue == 0 and extra_weight.shape[1] == k
        assert extra_weight.is_contiguous() and extra_weight.shape[0] <= 16
        extra_out = x.new_empty((m, extra_weight.shape[0]))
    key = (n_out, k, prologue, x.device.index or 0)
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
                z,
                norm_weight,
                weight,
                weight_scale_swizzled,
                out,
                eps,
                prologue,
                group,
                cfg,
                extra_weight,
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
    z,
    norm_weight,
    weight,
    weight_scale_swizzled,
    out,
    eps,
    prologue,
    group,
    cfg,
    extra_weight,
    extra_out,
):
    m, n_out = out.shape
    k = weight.shape[1]
    block_n, block_k, num_warps, num_stages = cfg
    block_k = max(block_k, group)
    r = 0 if extra_weight is None else extra_weight.shape[0]
    _mxfp8_gemv_kernel[(triton.cdiv(n_out, block_n) + (r > 0),)](
        x,
        z if z is not None else x,
        norm_weight if norm_weight is not None else x,
        weight,
        weight_scale_swizzled,
        out,
        extra_weight if extra_weight is not None else x,
        extra_out if extra_out is not None else out,
        m,
        n_out,
        r,
        x.stride(0),
        z.stride(0) if z is not None else 0,
        out.stride(0),
        eps,
        K=k,
        KT=triton.cdiv(k // 32, 4),
        PROLOGUE=prologue,
        GROUP=group,
        R_PAD=max(triton.next_power_of_2(r), 2),
        BLOCK_M=16,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
