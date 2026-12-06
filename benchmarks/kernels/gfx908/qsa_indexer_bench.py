"""Stage timings of the QSA indexer at the production prefill shape.

8192 query rows (16 requests x 512 rows), 4 indexer heads x 128 dims, 40k
context compressed 4:1 into a paged fp16 cache, top-k 2048 tokens = 512
blocks, chunk at positions 32768..40960 (fully visible history).
Usage: HIP_VISIBLE_DEVICES=0 PYTHONPATH=... python qsa_indexer_bench.py
"""

import torch

from vllm.models.qwen4_exp.amd.ops.qsa import (
    _select_visible_qsa_blocks,
    expand_qsa_block_indices_cuda,
    qsa_mqa_paged,
)

torch.manual_seed(0)
dev = "cuda"
ROWS, HEADS, DIM, REQS, CTX, PAGE = 8192, 4, 128, 16, 40960, 16
RATIO, TOPK = 4, 2048
pages = CTX // PAGE
q = torch.randn(ROWS, HEADS, DIM, device=dev, dtype=torch.float16)
cache = torch.randn(pages, PAGE, 1, DIM, device=dev, dtype=torch.float16)
table = torch.arange(pages, dtype=torch.int32, device=dev).expand(REQS, -1).contiguous()
token_to_req = (torch.arange(ROWS, device=dev) // (ROWS // REQS)).to(torch.int32)
positions = (
    token_to_req * 0
    + CTX
    - ROWS // REQS
    + torch.arange(ROWS, device=dev) % (ROWS // REQS)
).to(torch.int32)
seq_lens = torch.full((REQS,), CTX, dtype=torch.int32, device=dev)
blocks = torch.empty(ROWS, TOPK // RATIO, dtype=torch.int32, device=dev)


def timeit(label, fn, n=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / n
    print(f"{label:34s} {ms:8.2f} ms", flush=True)
    return ms


def score():
    return qsa_mqa_paged(
        q,
        cache,
        table,
        token_to_req,
        positions,
        seq_lens,
        RATIO,
        selection_keys=True,
        visible_only=True,
    )


logits, visible = score()
print(
    "logits",
    tuple(logits.shape),
    logits.dtype,
    f"{logits.numel() * 8 / 2**20:.0f} MiB; visible",
    visible[:3].tolist(),
)
t_score = timeit("score (qsa_mqa_paged)", score)
keys = logits.clone()
t_sel = timeit(
    "select (partition+merge topk)",
    lambda: _select_visible_qsa_blocks(keys, visible, blocks),
)
blocks.copy_(
    torch.arange(blocks.shape[1], dtype=torch.int32, device=dev).expand(ROWS, -1)
)
t_exp = timeit(
    "expand block -> token indices",
    lambda: expand_qsa_block_indices_cuda(
        blocks, positions, seq_lens, token_to_req, RATIO, TOPK
    ),
)
print(f"total {t_score + t_sel + t_exp:.1f} ms")
