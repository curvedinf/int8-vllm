"""Microbenchmark of the QSA sparse paged GQA split-K prefill kernel.

Production shape at TP4: 8192 query tokens x 4 query heads (1 KV head),
head_dim 256, top-k 2051 logical indices per token over a 40k context,
int8 G128 KV cache (272-byte slots). Knobs: num_warps, num_stages, BLOCK_N.
Usage: HIP_VISIBLE_DEVICES=0 PYTHONPATH=... python qsa_sparse_bench.py
"""

import torch
import triton

from vllm.models.qwen4_exp.amd.ops.qsa import _qsa_sparse_paged_gqa_splitk_kernel

torch.manual_seed(0)
dev = "cuda"
ROWS, HEADS, KVH, DIM = 8192, 4, 1, 256
TOPK, PAGE, CTX, REQS = 2051, 16, 40960, 16
HALF = ((DIM + (DIM // 128) * 2 + 15) // 16) * 16
cache = torch.randint(
    -127, 127, (CTX // PAGE, PAGE, KVH, 2 * HALF), dtype=torch.int8, device=dev
)
key_full, value_full = cache.transpose(1, 2).split(HALF, dim=-1)
key, value = key_full[..., :DIM], value_full[..., :DIM]
ks = key_full[..., DIM : DIM + 2].view(torch.float16)
vs = value_full[..., DIM : DIM + 2].view(torch.float16)
q = torch.randn(ROWS, HEADS, DIM, device=dev, dtype=torch.float16)
block_table = (
    torch.arange(CTX // PAGE, dtype=torch.int32, device=dev)
    .expand(REQS, -1)
    .contiguous()
)
token_to_req = (torch.arange(ROWS, device=dev) // (ROWS // REQS)).to(torch.int32)
# Each token selects TOPK positions spread over its request's context.
base = (token_to_req.long() * (CTX // REQS))[:, None]
sel = (
    torch.sort(torch.randint(0, CTX // REQS, (ROWS, TOPK), device=dev), dim=1).values
    + base
)
logical = sel.to(torch.int32).contiguous()
out = torch.empty_like(q)
flops = 2 * 2 * ROWS * HEADS * TOPK * DIM


def run(block_n=64, block_m=16, num_warps=2, num_stages=1, splits=1):
    num_tiles = triton.cdiv(TOPK, block_n)
    if splits == 1:
        p_out, p_lse = out, out
    else:
        p_out = torch.empty((splits, *q.shape), dtype=torch.float32, device=dev)
        p_lse = torch.empty((splits, ROWS, HEADS), dtype=torch.float32, device=dev)
    grid = (ROWS, KVH, splits)
    _qsa_sparse_paged_gqa_splitk_kernel[grid](
        q,
        key,
        value,
        ks,
        vs,
        logical,
        block_table,
        token_to_req,
        p_out,
        p_lse,
        out,
        q.stride(0),
        q.stride(1),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        logical.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        ROWS,
        cache.shape[0],
        REQS,
        TOPK=TOPK,
        PAGE_SIZE=PAGE,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=HEADS,
        HEAD_DIM=DIM,
        NUM_QUERY_HEADS=HEADS,
        NUM_SPLITS=splits,
        G128=True,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return p_out


def bench(label, **kw):
    for _ in range(2):
        run(**kw)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        run(**kw)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / 5
    print(f"{label:42s} {ms:8.2f} ms  {flops / ms / 1e9:6.2f} TFLOPS", flush=True)
    return ms


print(
    f"rows {ROWS} heads {HEADS} dim {DIM} topk {TOPK} ctx {CTX}; FLOPs {flops / 1e9:.1f} G"
)
bench(
    "production (BN=64, BM=16, w2, s1)",
    block_n=64,
    block_m=16,
    num_warps=2,
    num_stages=1,
)
for warps in (1, 4, 8):
    bench(f"BN=64 BM=16 warps={warps}", num_warps=warps)
for stages in (2, 3, 4):
    bench(f"BN=64 BM=16 w4 stages={stages}", num_warps=4, num_stages=stages)
for bn in (16, 32, 128, 256):
    bench(f"BN={bn} BM=16 w4 s2", block_n=bn, num_warps=4, num_stages=2)
for splits in (2, 4, 8):
    bench(
        f"BN=64 BM=16 w4 s2 splits={splits}", num_warps=4, num_stages=2, splits=splits
    )
bench("BN=128 BM=16 w8 s2", block_n=128, num_warps=8, num_stages=2)
bench("BN=256 BM=16 w8 s3", block_n=256, num_warps=8, num_stages=3)
