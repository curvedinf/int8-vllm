# SPDX-License-Identifier: Apache-2.0
"""The q4_gs32 attention layers and (behind VLLM_UA_MIXED_SPLIT) the plain
K/V layers split a batch that mixes decode-length queries (up to 8 tokens, a
verify step at NS=7) with longer ones at 8 tokens, so a decoder's rows take the
decode path and a prefill's rows the prefill kernel whatever else was scheduled
with them. Request and token addresses are preserved."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
    RocmAiterUnifiedAttentionMetadataBuilder,
)

LENGTHS = [
    [7, 8, 2048],
    [2048, 8, 16, 8],
    [0, 8, 256, 0],
    [8, 8, 8],
    [256, 512],
    [512, 8, 512, 8],
]


def _builder(is_q4: bool):
    builder = object.__new__(RocmAiterUnifiedAttentionMetadataBuilder)
    builder.headdim = 128
    builder.vllm_config = SimpleNamespace(speculative_config=None)
    builder.kv_cache_spec = SimpleNamespace(
        kv_quant_mode=SimpleNamespace(is_q4_gs32=is_q4)
    )
    return builder


def _build(builder, lengths):
    starts = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0)
    common = SimpleNamespace(
        num_actual_tokens=sum(lengths),
        max_query_len=max(lengths),
        max_seq_len=32000,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=torch.full((len(lengths),), 32000),
        block_table_tensor=torch.arange(len(lengths)).view(-1, 1),
        slot_mapping=torch.arange(sum(lengths)),
        causal=True,
    )
    return starts, builder.build(0, common)


def _check_partitions(lengths, starts, partitions):
    covered = []
    for first, end, lo, hi, max_q, offsets in partitions:
        assert torch.equal(offsets + lo, starts[first : end + 1])
        assert max_q == max(lengths[first:end])
        assert all(n <= 8 for n in lengths[first:end]) or all(
            n > 8 for n in lengths[first:end]
        )
        covered.extend(range(lo, hi))
    assert covered == list(range(sum(lengths)))


@pytest.mark.parametrize("is_q4", [True, False])
@pytest.mark.parametrize("lengths", LENGTHS)
def test_q4_layers_split_at_8_tokens_whatever_the_other_switches(
    monkeypatch, is_q4, lengths
):
    """A q4_gs32 layer always splits at 8; a plain K/V layer of the same head
    size does not, unless VLLM_UA_MIXED_SPLIT names the boundary."""
    monkeypatch.delenv("VLLM_G128_MIXED_SPLIT", raising=False)
    monkeypatch.delenv("VLLM_UA_MIXED_SPLIT", raising=False)
    starts, metadata = _build(_builder(is_q4), lengths)
    mixed = any(0 < n <= 8 for n in lengths) and max(lengths) > 8
    if is_q4 and mixed:
        _check_partitions(lengths, starts, metadata.query_partitions)
    else:
        assert metadata.query_partitions is None


@pytest.mark.parametrize("lengths", LENGTHS)
def test_plain_kv_layers_split_behind_the_switch(monkeypatch, lengths):
    monkeypatch.delenv("VLLM_G128_MIXED_SPLIT", raising=False)
    monkeypatch.setenv("VLLM_UA_MIXED_SPLIT", "8")
    starts, metadata = _build(_builder(False), lengths)
    mixed = any(0 < n <= 8 for n in lengths) and max(lengths) > 8
    if mixed:
        _check_partitions(lengths, starts, metadata.query_partitions)
    else:
        assert metadata.query_partitions is None
    # the int8_block_g128 rule (32 tokens, head 256) is not moved
    monkeypatch.setenv("VLLM_G128_MIXED_SPLIT", "1")
    monkeypatch.setenv("VLLM_UA_MIXED_SPLIT", "0")
    assert _build(_builder(False), lengths)[1].query_partitions is None
