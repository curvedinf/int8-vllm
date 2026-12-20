"""One glimmer15 decoder layer's linears on four MI100s: today's tensor-parallel realization
against a row-sharded one -- numerics against a one-card reference, and time.

    PYTHONPATH=python_startup:.:../int8-aiter torchrun --nproc_per_node=4 sp_layer_proto.py

Today (A): every rank runs all 128 rows. qkv+gate and gate_up are N-sharded; o_proj and
down_proj are K-sharded, so each needs the row-amax exchange and an all-reduce of BF16
partial sums (tile GEMMs at M = 128).
Row-sharded (B): a rank owns 32 rows and keeps them. o_proj takes replicated weights and
full K on its own rows. gate_up stays N-sharded (all rows, as today); of its SiLU output
the other ranks' column shards of a rank's rows arrive by all-to-all, so the amax is local
and down_proj is an N-shard with full K on the rank's own rows (weight-streaming GEMMs);
its column shards are gathered. Operands cross the fabric as they are.
Reference (R): one card, the full weights: all 128 rows with the tile GEMMs (a card
serving 32 streams), and only this rank's 32 rows with the kernels Meta's dispatch picks
at that M (a card serving 8 streams). Attention is not modelled: its output is a random
tensor, identical on every rank.
"""
# ruff: noqa: E501, B023, E731, BLE001, E741, E402  (measurement script: imports after the process group, lambdas over loop tensors)

import os

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dev = torch.device(f"cuda:{rank}")
dist.init_process_group("cuda:nccl,cpu:gloo")
nccl = dist.new_group(backend="nccl")
gloo = dist.new_group(backend="gloo")

from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce  # noqa: E402
from vllm.model_executor.layers.quantization.fractional_q4 import w4a8  # noqa: E402

assert w4a8.available(), w4a8.last_error()
ca = CustomAllreduce(gloo, device=rank)
assert not ca.disabled

H, I, NQ, NKV, D = 6656, 19968, 32, 2, 128
ROWS = 128
MINE = ROWS // world
L = I // world  # a K-shard of the intermediate: 4992
g = torch.Generator(device="cpu").manual_seed(11)  # the same full weights on every rank


def full_w(n, k, gain=1.0):
    """Full packed weights in the kernel layout with their scales: (packed [n, k/2], ws, wo).
    ``gain`` keeps the synthetic chain in the activations' real range: the quantizer's scale
    is FP16 (the checkpoint's contract), which 6e9 would overflow."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    ws = ((torch.rand(n, k // 256, generator=g) * 0.08 + 0.004) * gain).half()
    wo = ((torch.rand(n, k // 256, generator=g) * 2 - 1) * gain).half()
    return w4a8.pack_linear_layout(packed).to(dev), ws.to(dev), wo.to(dev)


def so(ws, wo):
    return w4a8.pack_scales(ws.contiguous(), wo.contiguous())


def n_shard(w, rows_):
    """The output rows ``rows_`` of full weight ``w``: (packed rows, scale columns)."""
    packed, ws, wo = w
    return packed[rows_], so(ws[rows_], wo[rows_])


def k_shard(w, k0, length):
    """Codes [k0, k0 + length) of full weight ``w`` as a rank's K-shard: whole 256-code
    blocks (the kernel's shard rule) and the scales of the groups the slice touches."""
    packed, ws, wo = w
    b0, b1 = w4a8.shard_blocks(k0, length)  # bytes; a 256-code block is 128 bytes
    g0, g1 = k0 // 256, -(-(k0 + length) // 256)
    return packed[:, b0:b1].contiguous(), so(ws[:, g0:g1], wo[:, g0:g1])


def col_parallel(
    x, w_and_so
):  # N-sharded, full K: the quantizer and GEMM Meta's dispatch picks
    m = x.shape[0]
    mt = 1 if m <= 16 else 2 if m <= 32 else 4 if m <= 64 else (m + 15) // 16
    codes, codes_t, scale, gsum = w4a8.quantize(x, 0, x.shape[1], mt)
    w, s = w_and_so
    if m <= 64:
        return w4a8.gemm_stream(
            codes_t, scale, gsum, w, s, 0, w4a8.split_k(s.shape[1], x.shape[1], 0), mt
        )
    return w4a8.gemm_tile(codes, scale, w, s, 0)


def exchange(amax):  # the row's amax over the ranks, as served (custom all-reduce)
    view = torch.zeros(amax.numel(), world, device=dev)
    view[:, rank].copy_(amax)
    return ca.all_reduce(view).amax(-1)


def row_parallel_today(
    x_shard, w_and_so, k0
):  # K-sharded: exchange, tile GEMM on all rows, all-reduce
    m, length = x_shard.shape
    mt = (m + 15) // 16
    amax, gsum = w4a8.quantize_amax(x_shard, k0, length, mt)
    codes, codes_t, scale, gsum = w4a8.quantize_with(
        x_shard, k0, length, mt, exchange(amax), gsum
    )
    return ca.all_reduce(w4a8.gemm_tile(codes, scale, w_and_so[0], w_and_so[1], k0))


# full weights (rows: q heads | k heads | v heads | gate heads for qkv+gate; gate | up for gate_up)
WQ = full_w(NQ * D + 2 * NKV * D + NQ * D, H)
WO = full_w(H, NQ * D, gain=0.05)
WG = full_w(2 * I, H, gain=0.004)
WD = full_w(H, I, gain=0.02)
qh, kvh, gh = (
    rank * (NQ // world) * D,
    (rank * NKV // world) * D,
    NQ * D + 2 * NKV * D + rank * (NQ // world) * D,
)
WQ_r = n_shard(
    WQ,
    torch.cat(
        [
            torch.arange(qh, qh + (NQ // world) * D),
            torch.arange(NQ * D + kvh, NQ * D + kvh + D),
            torch.arange(NQ * D + NKV * D + kvh, NQ * D + NKV * D + kvh + D),
            torch.arange(gh, gh + (NQ // world) * D),
        ]
    ),
)
WG_r = n_shard(
    WG,
    torch.cat(
        [
            torch.arange(rank * L, (rank + 1) * L),
            torch.arange(I + rank * L, I + (rank + 1) * L),
        ]
    ),
)
WO_k = k_shard(WO, rank * (NQ // world) * D, (NQ // world) * D)
WD_k = k_shard(WD, rank * L, L)
WD_n = n_shard(WD, torch.arange(rank * (H // world), (rank + 1) * (H // world)))

x = (
    (torch.randn(ROWS, H, generator=g) * 0.5).bfloat16().to(dev)
)  # (kept for scale only)
attn_all = (torch.randn(ROWS, NQ * D, generator=g) * 0.5).bfloat16().to(dev)
rows = slice(rank * MINE, (rank + 1) * MINE)

# one-card references
o_ref = col_parallel(attn_all, (WO[0], so(WO[1], WO[2])))
act_ref = w4a8.silu_mul(col_parallel(o_ref, (WG[0], so(WG[1], WG[2]))))
d_ref = col_parallel(act_ref, (WD[0], so(WD[1], WD[2])))
o_ref_r = col_parallel(attn_all[rows], (WO[0], so(WO[1], WO[2])))
act_ref_r = w4a8.silu_mul(col_parallel(o_ref_r, (WG[0], so(WG[1], WG[2]))))
d_ref_r = col_parallel(act_ref_r, (WD[0], so(WD[1], WD[2])))

# A: today -- o_proj K-sharded (exchange + all-reduce of BF16 partial sums), down_proj likewise
o_a = row_parallel_today(
    attn_all[:, rank * (NQ // world) * D : (rank + 1) * (NQ // world) * D],
    WO_k,
    rank * (NQ // world) * D,
)
d_a = row_parallel_today(
    act_ref[:, rank * L : (rank + 1) * L], WD_k, rank * L
)  # fed the reference activations
# B: the attention block data-parallel over requests. This rank owns 32 rows: o_proj with the
# replicated weight and full K on them (the kernels one card picks at M = 32). The MLP is as
# today; its all-reduce becomes a reduce-scatter (each rank keeps its rows) and the block's
# output goes round by all-gather.
o_b = col_parallel(attn_all[rows], (WO[0], so(WO[1], WO[2])))
same = lambda a, b: torch.equal(a.view(torch.uint16), b.view(torch.uint16))  # noqa: E731
rel = lambda a, b: ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()  # noqa: E731
dist.barrier()
print(
    f"[rank {rank}] o_proj vs one card (128 rows): A  K-shard + BF16 all-reduce  max|d| {rel(o_a[rows], o_ref[rows]):.3e} of max, bit-identical {same(o_a[rows], o_ref[rows])} | "
    f"B  data-parallel block, replicated weight, own rows  bit-identical {same(o_b, o_ref[rows])} (and vs one card at 32 rows: {same(o_b, o_ref_r)})",
    flush=True,
)
print(
    f"[rank {rank}] down  vs one card (128 rows): A (as today)  max|d| {rel(d_a[rows], d_ref[rows]):.3e} of max, bit-identical {same(d_a[rows], d_ref[rows])}",
    flush=True,
)


def graph_us(fn, n=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    dist.barrier()
    gph = torch.cuda.CUDAGraph()
    with ca.capture(), torch.cuda.graph(gph, stream=s):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = None
    for _ in range(7):
        dist.barrier()
        e0.record()
        gph.replay()
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / n * 1000
        best = us if best is None else min(best, us)
    return best


def mlp_today():  # the MLP's row-parallel half as served
    act = act_ref[:, rank * L : (rank + 1) * L].contiguous()
    amax, gsum = w4a8.quantize_amax(act, rank * L, L, 8)
    codes, codes_t, scale, gsum = w4a8.quantize_with(
        act, rank * L, L, 8, exchange(amax), gsum
    )
    return w4a8.gemm_tile(codes, scale, WD_k[0], WD_k[1], rank * L)


def today_layer():  # o_proj and the MLP's down_proj: 2 exchanges + 2 all-reduces
    row_parallel_today(
        attn_all[:, rank * (NQ // world) * D : (rank + 1) * (NQ // world) * D],
        WO_k,
        rank * (NQ // world) * D,
    )
    ca.all_reduce(mlp_today())


def block_dp_layer():  # attention block on own rows; MLP as today; reduce-scatter, all-gather
    y = col_parallel(attn_all[rows], (WO[0], so(WO[1], WO[2])))
    part = mlp_today()
    own = ca.custom_reduce_scatter(part)  # my rows of the MLP output, complete
    back = ca.custom_all_gather(own)  # every row again, for the next block
    return y, own, back


ta = graph_us(today_layer)
tb = graph_us(block_dp_layer)
pieces = {
    "A o_proj: exchange + tile GEMM [128 x 1024] @ [1024 x 6656] + all-reduce": lambda: (
        row_parallel_today(
            attn_all[:, rank * (NQ // world) * D : (rank + 1) * (NQ // world) * D],
            WO_k,
            rank * (NQ // world) * D,
        )
    ),
    "   of which tile GEMM alone": lambda: (
        lambda c: w4a8.gemm_tile(c[0], c[2], WO_k[0], WO_k[1], rank * 1024)
    )(
        w4a8.quantize(
            attn_all[
                :, rank * (NQ // world) * D : (rank + 1) * (NQ // world) * D
            ].contiguous(),
            0,
            1024,
            8,
        )
    ),
    "   of which all-reduce [128, 6656] bf16 (custom)": lambda: ca.all_reduce(o_a),
    "A down: exchange + tile GEMM [128 x 4992] @ [4992 x 6656] + all-reduce": lambda: (
        lambda c: ca.all_reduce(w4a8.gemm_tile(c[0], c[2], WD_k[0], WD_k[1], rank * L))
    )(
        w4a8.quantize(
            act_ref[:, rank * L : (rank + 1) * L].contiguous(), rank * L, L, 8
        )
    ),
    "B o_proj: quantize + stream GEMM [32 x 4096] @ [4096 x 6656] (replicated)": lambda: (
        col_parallel(attn_all[rows], (WO[0], so(WO[1], WO[2])))
    ),
    "   the same GEMM by the tile kernel at M = 128": lambda: col_parallel(
        attn_all, (WO[0], so(WO[1], WO[2]))
    ),
    "B reduce-scatter [128, 6656] -> [32, 6656] (custom)": lambda: (
        ca.custom_reduce_scatter(o_a)
    ),
    "B all-gather [32, 6656] -> [128, 6656] (custom)": lambda: ca.custom_all_gather(
        o_a[rows].contiguous()
    ),
}
if rank == 0:
    print(
        f"o_proj + down_proj with their collectives, in a graph, per rank: today (A) {ta:.0f} us | attention block data-parallel (B) {tb:.0f} us "
        f"-> x52 per forward {ta * 52 / 1000:.1f} vs {tb * 52 / 1000:.1f} ms",
        flush=True,
    )
for name, fn in pieces.items():  # every rank: each piece holds collectives
    t = graph_us(fn)  # a failing capture returns None on all ranks alike
    if rank == 0:
        print(
            f"  {name:78s} {'failed to capture' if t is None else f'{t:7.1f} us'}",
            flush=True,
        )
dist.barrier()
torch.cuda.synchronize()
dist.destroy_process_group()
