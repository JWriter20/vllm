# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_LORA_CPU_METADATA builds the same kernel metadata as the default path."""

import dataclasses

import pytest
import torch

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

pytestmark = pytest.mark.cpu_test

MAPPINGS = [
    ((0, 0, 0), (0, 0, 0)),
    ((7, 7, 7, 7), (7,)),
    ((7, 0, 9, 9, 7, 0), (7, 0, 9, 9, 7, 0)),
    ((9,) * 40 + (0,) * 3 + (7,) * 5, (9, 0, 7)),
    ((), ()),
]


def _meta(monkeypatch, cpu_path, index_mapping, prompt_mapping):
    monkeypatch.setenv("VLLM_LORA_CPU_METADATA", "1" if cpu_path else "0")
    # convert_mapping pins and transfers; on a CPU-only host build in place.
    monkeypatch.setattr(
        "vllm.lora.punica_wrapper.utils.async_tensor_h2d",
        lambda data, dtype, device: torch.tensor(data, dtype=dtype),
    )
    wrapper = PunicaWrapperGPU(
        64, 16, "cpu", lora_config=LoRAConfig(max_loras=2, max_lora_rank=16)
    )
    # The buffers are torch.empty; zero them so unused tails compare equal.
    for name in ("token_mapping_meta", "prompt_mapping_meta"):
        meta = getattr(wrapper, name)
        for f in dataclasses.fields(meta):
            if isinstance(getattr(meta, f.name), torch.Tensor):
                getattr(meta, f.name).zero_()
    wrapper.update_metadata(
        LoRAMapping(index_mapping, prompt_mapping), [7, 9], 3, 1000
    )
    out = {}
    for name in ("token_mapping_meta", "prompt_mapping_meta"):
        meta = getattr(wrapper, name)
        for f in dataclasses.fields(meta):
            v = getattr(meta, f.name)
            if isinstance(v, torch.Tensor):
                out[name + "." + f.name] = v.clone()
    return out


@pytest.mark.parametrize("index_mapping,prompt_mapping", MAPPINGS)
def test_cpu_metadata_matches_default(monkeypatch, index_mapping, prompt_mapping):
    a = _meta(monkeypatch, False, index_mapping, prompt_mapping)
    b = _meta(monkeypatch, True, index_mapping, prompt_mapping)
    assert a.keys() == b.keys() and a
    for k in a:
        assert torch.equal(a[k], b[k]), k
