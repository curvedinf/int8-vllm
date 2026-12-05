# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distribute replicated QSA index query rows across four gfx908 ranks."""

from functools import lru_cache

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger

from .qsa import (
    _select_visible_qsa_blocks,
    expand_qsa_block_indices_cuda,
    qsa_mqa_paged,
)

logger = init_logger(__name__)


@lru_cache
def index_prefill_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def select_parallel_qsa(q, cache, metadata, out):
    logger.info_once("Using TP4 row-parallel floating QSA prefill on gfx908.")
    group = get_tp_group()
    assert group.world_size == 4
    table = metadata.block_table
    owners, pos, lens = (
        metadata.token_to_req,
        metadata.logical_positions,
        metadata.seq_lens,
    )
    rows = q.shape[0]
    rows_per_rank = (rows + 3) // 4
    first = min(rows, group.rank_in_group * rows_per_rank)
    last = min(rows, first + rows_per_rank)
    columns = min((metadata.max_seq_len + 3) // 4, table.shape[1] * cache.shape[1])
    chunk = max(1, (16 * 1024**2) // (columns * 8))
    blocks = q.new_empty((rows_per_rank, 512), dtype=torch.int32)
    for start in range(first, last, chunk):
        end = min(last, start + chunk)
        scores, visible = qsa_mqa_paged(
            q[start:end],
            cache,
            table,
            owners[start:end],
            pos[start:end],
            lens,
            4,
            num_columns=columns,
            selection_keys=True,
            visible_only=True,
        )
        _select_visible_qsa_blocks(scores, visible, blocks[start - first : end - first])
    blocks[last - first :].fill_(-1)
    # Exchange the 512 selected groups per query before expanding the causal
    # tail, keeping score matrices, compressed keys and main K/V local.
    joined = blocks.new_empty((4 * rows_per_rank, 512))
    dist.all_gather_into_tensor(
        joined, blocks, group=group.device_group, async_op=True
    ).wait()
    return expand_qsa_block_indices_cuda(joined[:rows], pos, lens, owners, 4, 2048, out)
