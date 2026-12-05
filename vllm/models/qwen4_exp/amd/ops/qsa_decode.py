# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact QSA selection for the gfx908 verifier's sixteen score partitions."""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _select_four_partitions(partial, retained, K: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offsets = (row * 16 + group * 4) * K + tl.arange(0, 4 * K)
    # Each partition has its best K keys. A key outside its group's top K
    # cannot enter the global top K. Keys include the causal tie breaker.
    best = tl.topk(tl.load(partial + offsets), K)
    tl.store(retained + (row * 4 + group) * K + tl.arange(0, K), best)


@triton.jit
def _merge_expand_selection(
    retained,
    positions,
    lengths,
    owners,
    output,
    row_stride,
    num_requests,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    keys = tl.load(retained + row * (4 * K) + tl.arange(0, 4 * K))
    best = tl.topk(keys, K)
    logical = 0x7FFFFFFF - (best.to(tl.int32) & 0x7FFFFFFF)
    ordered = tl.sort(tl.where(best >= 0, logical, 0x7FFFFFFF))
    ordered = tl.where(ordered == 0x7FFFFFFF, -1, ordered)

    position = tl.load(positions + row)
    owner = tl.load(owners + row)
    length = tl.load(lengths + owner, (owner >= 0) & (owner < num_requests), 0)
    complete = tl.minimum(tl.minimum((position + 1) // 4, length // 4), K)
    tail_start = (position + 1) // 4 * 4
    tail_count = position + 1 - tail_start
    lane = tl.arange(0, 4)
    col = 4 * tl.arange(0, K)[:, None] + lane[None, :]
    expanded = col < 4 * complete
    tail_offset = col - 4 * complete
    tail = (tail_offset >= 0) & (tail_offset < tail_count) & (tail_offset < 3)
    token = tl.where(
        expanded, 4 * ordered[:, None] + lane[None, :], tail_start + tail_offset
    )
    valid = (expanded | tail) & (token >= 0) & (token < length)
    output += row * row_stride
    tl.store(output + col, tl.where(valid, token, -1))
    # The final three positions may hold the current incomplete group.
    tail_offset = 4 * K + lane - 4 * complete
    token = tail_start + tail_offset
    valid = (
        (tail_offset >= 0)
        & (tail_offset < tail_count)
        & (tail_offset < 3)
        & (token >= 0)
        & (token < length)
    )
    tl.store(output + 4 * K + lane, tl.where(valid, token, -1), lane < 3)


def select_decode_tokens(
    scores: torch.Tensor,
    visible: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    owners: torch.Tensor,
    output: torch.Tensor,
) -> None:
    from .qsa import _qsa_partition_topk

    logger.info_once("Using gfx908 Qwen4 hierarchical sparse selection and expansion.")
    rows, width = scores.shape
    partial = scores.new_empty((rows, 16, 512))
    retained = scores.new_empty((rows, 4, 512))
    _qsa_partition_topk[(rows, 16)](
        scores, visible, partial, width, 16, 512, 1024, num_warps=4
    )
    _select_four_partitions[(rows, 4)](
        partial, retained, 512, num_warps=4, num_stages=1
    )
    _merge_expand_selection[(rows,)](
        retained,
        positions,
        lengths,
        owners,
        output,
        output.stride(0),
        lengths.numel(),
        512,
        num_warps=8,
        num_stages=1,
    )
