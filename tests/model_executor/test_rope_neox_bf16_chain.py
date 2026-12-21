# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The one-kernel Neox RoPE (rotary_embedding/bf16_native_chain.py) is the
PyTorch-native chain bit for bit, and stands aside for what it does not take."""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import (
    RotaryEmbedding,
    get_rope,
)
from vllm.model_executor.layers.rotary_embedding.bf16_native_chain import (
    rope_neox_bf16_chain,
)
from vllm.platforms import current_platform

HEAD, MAX_POSITION = 128, 1 << 20


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
@pytest.mark.parametrize(
    ("tokens", "heads", "kv_heads"),
    [(2048, 8, 1), (1953, 8, 2), (257, 4, 1), (64, 2, 1), (1, 8, 1)],
)
def test_rope_neox_bf16_chain_is_the_native_chain(tokens, heads, kv_heads):
    with set_current_vllm_config(VllmConfig()):
        rope = get_rope(
            HEAD,
            max_position=MAX_POSITION,
            rope_parameters={"rope_theta": 500000.0},
            is_neox_style=True,
            dtype=torch.bfloat16,
        ).cuda()
    g = torch.Generator(device="cuda").manual_seed(19)
    q = (torch.randn(tokens, heads * HEAD, generator=g, device="cuda") * 3).bfloat16()
    k = (
        torch.randn(tokens, kv_heads * HEAD, generator=g, device="cuda") * 3
    ).bfloat16()
    for positions in (
        torch.arange(tokens, device="cuda"),
        MAX_POSITION - 1 - torch.arange(tokens, device="cuda"),
        torch.randint(0, MAX_POSITION, (tokens,), device="cuda", generator=g),
    ):
        q_ref, k_ref = rope(positions, q, k)  # the module's forward: the eager chain
        out = rope_neox_bf16_chain(positions, q, k, rope, heads, kv_heads)
        assert out is not None
        assert torch.equal(out[0].view(torch.int16), q_ref.view(torch.int16))
        assert torch.equal(out[1].view(torch.int16), k_ref.view(torch.int16))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
def test_rope_neox_bf16_chain_stands_aside():
    """Not the chain's shapes: FP16, a non-contiguous query, a head that is not
    the rotary dim, int32 positions."""
    with set_current_vllm_config(VllmConfig()):
        rope = get_rope(
            HEAD,
            max_position=MAX_POSITION,
            rope_parameters={"rope_theta": 500000.0},
            is_neox_style=True,
            dtype=torch.bfloat16,
        ).cuda()
        partial = RotaryEmbedding(  # a rotary dim of 64 in a head of 128
            HEAD, 64, MAX_POSITION, 500000.0, True, torch.bfloat16
        ).cuda()
    q = torch.randn(64, 8 * HEAD, device="cuda").bfloat16()
    k = torch.randn(64, HEAD, device="cuda").bfloat16()
    pos = torch.arange(64, device="cuda")
    assert rope_neox_bf16_chain(pos, q, k, rope, 8, 1) is not None
    assert rope_neox_bf16_chain(pos, q.half(), k, rope, 8, 1) is None
    # a slice of the query: not contiguous
    assert rope_neox_bf16_chain(pos, q[:, :HEAD], k, rope, 1, 1) is None
    assert (
        rope_neox_bf16_chain(pos, q, k, partial, 8, 1) is None
    )  # rotary dim 64 of 128
    assert rope_neox_bf16_chain(pos.int(), q, k, rope, 8, 1) is None
