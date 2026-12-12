# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`re:` entries in --lora-target-modules match full runtime module names."""

from vllm.lora.utils import is_in_target_modules

PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
# The Qwen4 fleet adapters only train layers 24-39 (attention, GDN, shared expert).
LAYERS_24_39 = [
    "re:.*[.]layers[.](2[4-9]|3[0-9])[.]"
    "(linear_attn[.](in_proj_qkvz|in_proj_ba|out_proj)"
    "|self_attn[.](qkv_proj|o_proj)"
    "|mlp[.]shared_expert[.](gate_up_proj|down_proj))"
]
P = "language_model.model.layers"


def test_regex_selects_layers_and_modules():
    for layer in (24, 30, 39):
        for sub in (
            "linear_attn.in_proj_qkvz",
            "linear_attn.in_proj_ba",
            "linear_attn.out_proj",
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.shared_expert.gate_up_proj",
            "mlp.shared_expert.down_proj",
        ):
            assert is_in_target_modules(f"{P}.{layer}.{sub}", LAYERS_24_39, PACKED)
    for layer in (0, 2, 4, 23, 40, 124):
        assert not is_in_target_modules(
            f"{P}.{layer}.self_attn.o_proj", LAYERS_24_39, PACKED
        )
    # routed experts (fused MoE) and unrelated modules stay unwrapped
    assert not is_in_target_modules(f"{P}.30.mlp.experts", LAYERS_24_39, PACKED)
    assert not is_in_target_modules(f"{P}.30.mlp.gate", LAYERS_24_39, PACKED)
    assert not is_in_target_modules("mtp.layers.0.self_attn.o_proj", LAYERS_24_39)
    assert not is_in_target_modules("lm_head", LAYERS_24_39)


def test_suffix_entries_unchanged():
    targets = ["o_proj", "gate_proj"]
    assert is_in_target_modules(f"{P}.0.self_attn.o_proj", targets, PACKED)
    assert is_in_target_modules(f"{P}.0.mlp.shared_expert.gate_up_proj", targets, PACKED)
    assert not is_in_target_modules(f"{P}.0.self_attn.qkv_proj", targets, PACKED)
    assert is_in_target_modules("anything", None)


def test_mixed_regex_and_suffix():
    targets = ["re:.*[.]layers[.]3[0-9][.]self_attn[.]qkv_proj", "down_proj"]
    assert is_in_target_modules(f"{P}.31.self_attn.qkv_proj", targets, PACKED)
    assert not is_in_target_modules(f"{P}.21.self_attn.qkv_proj", targets, PACKED)
    assert is_in_target_modules(f"{P}.1.mlp.shared_expert.down_proj", targets, PACKED)
