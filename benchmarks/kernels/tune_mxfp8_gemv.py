# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune the small-M MXFP8 GEMV (`VLLM_MXFP8_SMALL_M_GEMV`) on the target GPU.

Times every config on cold weights (rotating copies larger than L2) inside a
CUDA graph, next to FlashInfer's quantize + CUTLASS GEMM, and writes the best
config per (N, K) for `VLLM_MXFP8_GEMV_CONFIGS`:

    python benchmarks/kernels/tune_mxfp8_gemv.py --out mxfp8_gemv.json \
        --shapes 12288x2048,9856x2048,2048x4096,1024x2048,2048x512,248320x2048
"""

import argparse
import itertools
import json
import time

import torch

from vllm.model_executor.kernels.linear.mxfp8.triton_gemv import mxfp8_gemv
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.utils import flashinfer as vllm_flashinfer


def _weights(n: int, k: int, copies: int):
    out = []
    for _ in range(copies):
        mag = torch.randint(0, 0x7F, (n, k), device="cuda", dtype=torch.uint8)
        sign = torch.randint(0, 2, (n, k), device="cuda", dtype=torch.uint8) << 7
        scale = torch.randint(112, 122, (n, k // 32), device="cuda", dtype=torch.uint8)
        out.append(
            ((mag | sign).view(torch.float8_e4m3fn), swizzle_mxfp8_scale(scale, n, k))
        )
    return out


def _time(fn, copies: int, iters: int) -> float:
    fn(0)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(iters):
            fn(i % copies)
    graph.replay()
    torch.accelerator.synchronize()
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        graph.replay()
        torch.accelerator.synchronize()
        best = min(best, (time.perf_counter() - start) / iters * 1e6)
    return best


def _tune(n, k, ms, configs, weights, iters):
    copies = len(weights)
    xs = {m: torch.randn(m, k, device="cuda", dtype=torch.bfloat16) for m in ms}

    def cutlass(i, x):
        w, s = weights[i]
        xq, xsc = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
        return vllm_flashinfer.mm_mxfp8(
            xq, w.t(), xsc, s, out_dtype=torch.bfloat16, backend="cutlass"
        )

    def gemv(i, x, cfg):
        return mxfp8_gemv(x, *weights[i], n, torch.bfloat16, config=cfg)

    base = {m: _time(lambda i, x=xs[m]: cutlass(i, x), copies, iters) for m in ms}
    results = []
    for cfg in configs:
        try:
            t = {
                m: _time(lambda i, x=xs[m], c=cfg: gemv(i, x, c), copies, iters)
                for m in ms
            }
        except Exception:  # config over the device limits
            continue
        # Decode at one stream matters most.
        results.append((2 * t[ms[0]] + sum(t.values()), cfg, t))
    _, cfg, t = min(results, key=lambda r: r[0])
    print(
        f"N={n} K={k} best {cfg}: "
        + " ".join(f"M={m} {t[m]:.1f}us (cutlass+quant {base[m]:.1f})" for m in ms),
        flush=True,
    )
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", required=True, help="NxK,NxK,...")
    parser.add_argument("--m", default="1,8,16")
    parser.add_argument("--out", required=True)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    ms = [int(m) for m in args.m.split(",")]
    configs = list(
        itertools.product((16, 32, 64, 128), (128, 256, 512), (4, 8), (2, 3, 4))
    )
    table = {}
    for shape in args.shapes.split(","):
        n, k = map(int, shape.split("x"))
        copies = max(1, -(-3 * l2 // (n * k)))
        cfg = _tune(n, k, ms, configs, _weights(n, k, copies), args.iters)
        table[f"{n},{k}"] = list(cfg)
        torch.accelerator.empty_cache()
    with open(args.out, "w") as f:
        json.dump(table, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
