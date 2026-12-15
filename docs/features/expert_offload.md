# Expert offload

Serve a mixture-of-experts model whose routed experts do not fit on the GPU:

```bash
vllm serve <model> --moe-backend marlin --expert-cache-gb 2
```

It is off unless `--expert-cache-gb` is set. Use it for a model that does not fit: one that does is faster without.

All routed experts stay in pinned host memory, and so do the token embeddings. The GPU holds a pool of
`--expert-cache-gb`, shared by all layers, with the experts that recent tokens used most. A layer waits for its
routing, the missing experts are copied in one batch, and the kernels run on the pool as they do without offloading.
While a layer runs, the experts that the next layer will probably use are copied too (the next layer's router,
applied to this layer's input). The server logs the share of routed experts that were on the GPU in time.

- `--expert-offload-dir DIR` keeps the experts in files instead, with free RAM as their page cache. It is several
  times slower once they do not all fit in RAM, and it writes them at every start.
- `--gpu-memory-utilization` is a hard limit on PyTorch's memory in this mode.
- LoRA adapters work on every module except the routed experts; an adapter with weights there is refused.
- Needs the marlin, rdna3 or triton MoE backend. Expert and data parallelism and EPLB are not supported.
- CUDA graphs are broken only where experts are copied. This needs breakable CUDA graphs; without them there are none.
- MTP works, and the experts of its layer share the pool. Without it, one stream is about 30% slower.
- `VLLM_EXPERT_GUESSES` (default 8) is how many experts are copied ahead per layer; 0 turns it off. Behind a slow
  link (a GPU on a PCIe x2 or x4 slot), guesses that miss cost more than they save: try 0.
- The triton backend needs a pool of at least one layer's experts.
- For models with an n-gram table, add `--engram-config '{"disk_offload": true}'`.

## Expert gates (ROCm)

When the pool holds at least half of the experts, most decoded tokens find all of theirs on the GPU, and waiting for
the routing on the host only stalls it. Then, for batches of up to 64 tokens, the GPU looks its experts up in its own
copy of the slot table and writes what it found to pinned host memory. If all were there, it goes on. If not, its
stream waits (`hipStreamWaitValue32`) until the host has copied the missing experts and opens the gate. The host
follows up to 8 layers behind. Not on CUDA: there the first launch of a kernel waits for the whole device, including
a stream that waits at a gate.

## Measured

Qwen4-35B-A3B (NVFP4) on an RTX 5080 that another program shares, 1.1 GiB of experts on the GPU, MTP with one draft
token: 95 tok/s for one stream, 92 tok/s for four, a 5,000-token prompt in 1.2 s. On recorded traces, pools of 0.6, 1,
2, 4 and 8 GiB held 40%, 51%, 67%, 81% and 93% of the experts a token needed, before copying ahead.

Qwen4-35B-A3B (W4A16, `--moe-backend rdna3_int4_int8`, bfloat16) on a Radeon RX 7900 XTX behind a PCIe x2 link,
13.8 GiB of experts on the GPU (80%, 98% of routed experts found), MTP with one draft token, two adapters, 16k
context: 75 tok/s for one stream, 130 tok/s for four, a 5,000-token prompt in 2 to 3 s. Without gates, one stream
made 62 tok/s.

The design follows [Strata](https://github.com/Niko1221/Strata) and
[Basalt](https://github.com/jesdga95/basalt); no code is taken from them.
