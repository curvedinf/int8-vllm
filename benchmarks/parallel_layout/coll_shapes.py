"""The collectives a glimmer15 layer could use, at its shapes, on the four MI100s over XGMI.

    PYTHONPATH=python_startup:.:../int8-aiter torchrun --nproc_per_node=4 coll_shapes.py
    (WORLD=2 runs the two-way shapes)

Timed inside a captured graph as a step replays them (and back to back, eagerly):
  - the all-reduce of a row-parallel linear's output, custom all-reduce against RCCL;
  - what a row-sharded scheme needs instead: reduce-scatter, all-gather, and the two
    row/column transpositions (all-to-all) around an N-sharded down projection;
  - the row-amax exchange as served today against an all-gather.
The custom all-reduce needs plain process groups (vLLM's own init hangs under torchrun)."""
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

ca = CustomAllreduce(gloo, device=rank)


def graph_us(fn, n=20):
    """Us per call inside a captured graph; None when it cannot be captured."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    try:
        with ca.capture(), torch.cuda.graph(g, stream=s):
            for _ in range(n):
                fn()
    except Exception:  # noqa: BLE001
        return None
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = None
    for _ in range(7):
        dist.barrier()
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / n * 1000
        best = us if best is None else min(best, us)
    return best


def eager_us(fn, n=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = None
    for _ in range(5):
        dist.barrier()
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / n * 1000
        best = us if best is None else min(best, us)
    return best


def us(x):
    return f"{x:8.1f}" if x is not None else "     n/a"


if rank == 0:
    print(
        f"world {world}: custom AR disabled={ca.disabled}, max {getattr(ca, 'max_size', 0) / 2**20:.0f} MiB"
    )
    peers = [
        torch.cuda.can_device_access_peer(rank, (rank + i) % torch.cuda.device_count())
        for i in range(1, world)
    ]
    print("  P2P accessible from rank 0's peers:", peers, flush=True)

# the fabric: rank 0 sends 256 MB to the next rank
buf = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
dst = torch.empty_like(buf)
times = []
for _ in range(5):
    dist.barrier()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    dist.broadcast(buf if rank == 0 else dst, src=0, group=nccl)
    e1.record()
    torch.cuda.synchronize()
    times.append(e0.elapsed_time(e1))
if rank == (1 % world):
    print(
        f"  fabric: 256 MB rank 0 -> rank 1 (RCCL broadcast) {min(times):.2f} ms = "
        f"{buf.numel() / min(times) / 1e6:.1f} GB/s",
        flush=True,
    )

H, I, NQ, NKV = 6656, 19968, 32, 2  # hidden, intermediate, query heads, kv heads
for rows in (128, 2048):  # a verify batch at C32 / NS=3, a prefill chunk
    mine = rows // world
    o = torch.randn(rows, H, device=dev).bfloat16()
    oo = torch.empty_like(o)
    rs_out = torch.empty(mine, H, device=dev).bfloat16()
    ag_in = torch.randn(mine, H, device=dev).bfloat16()
    ag_out = torch.empty(rows, H, device=dev).bfloat16()
    car_g = graph_us(lambda: ca.all_reduce(o)) if not ca.disabled else None
    car_e = eager_us(lambda: ca.all_reduce(o)) if not ca.disabled else None
    rc_g = graph_us(lambda: dist.all_reduce(o, group=nccl))
    rs_g = graph_us(lambda: dist.reduce_scatter_tensor(rs_out, o, group=nccl))
    ag_g = graph_us(lambda: dist.all_gather_into_tensor(ag_out, ag_in, group=nccl))
    crs_g = (
        graph_us(lambda: ca.custom_reduce_scatter(o))
        if hasattr(ca, "custom_reduce_scatter")
        else None
    )
    cag_g = (
        graph_us(lambda: ca.custom_all_gather(ag_in))
        if hasattr(ca, "custom_all_gather")
        else None
    )
    if rank == 0:
        mb = o.numel() * 2 / 2**20
        print(
            f"rows {rows}: [{rows}, {H}] bf16 {mb:6.2f} MiB | all-reduce: custom graph {us(car_g)} eager {us(car_e)}, "
            f"RCCL graph {us(rc_g)} | reduce-scatter to [{mine}, {H}]: RCCL {us(rs_g)} custom {us(crs_g)} | "
            f"all-gather of [{mine}, {H}]: RCCL {us(ag_g)} custom {us(cag_g)}  us",
            flush=True,
        )

    # the row-amax exchange of a row-shard quantizer, as served: this rank's column into a
    # [rows, world] buffer, custom all-reduce, row maximum; against an RCCL all-gather
    amax = torch.rand(rows, device=dev) * 5
    view = torch.zeros(rows, world, device=dev)
    today = (
        graph_us(
            lambda: (view[:, rank].copy_(amax), ca.all_reduce(view), view.amax(-1))[-1]
        )
        if not ca.disabled
        else None
    )
    agd = torch.empty(rows * world, device=dev)
    gathered = graph_us(
        lambda: (
            dist.all_gather_into_tensor(agd, amax, group=nccl),
            agd.view(world, rows).amax(0),
        )[-1]
    )
    if rank == 0:
        print(
            f"rows {rows}: row-amax exchange [{rows}]: as served (copy + custom AR + max) {us(today)} | RCCL all-gather + max {us(gathered)}  us",
            flush=True,
        )

    # the transpositions of a row-sharded layer: this rank's rows stay; the other ranks' rows of
    # its column shard go to them, and it receives the other shards of its rows
    for name, cols in (
        ("query heads 32 x 128", NQ * 128 // world),
        ("MLP intermediate", I // world),
    ):
        send = torch.zeros(world, mine, cols, device=dev).bfloat16()
        recv = torch.zeros(world, mine, cols, device=dev).bfloat16()
        t = graph_us(lambda: dist.all_to_all_single(recv, send, group=nccl))
        if rank == 0:
            print(
                f"rows {rows}: all-to-all of [{mine}, {cols}] bf16 per peer ({name}): {us(t)} us",
                flush=True,
            )
    # an N-sharded output whose column shards are gathered for this rank's own rows
    cin = torch.randn(mine, H // world, device=dev).bfloat16()
    cout = torch.empty(mine, H, device=dev).bfloat16()
    t = graph_us(
        lambda: dist.all_gather_into_tensor(
            cout.view(world, mine, H // world), cin, group=nccl
        )
    )
    if rank == 0:
        print(
            f"rows {rows}: all-gather of [{mine}, {H // world}] bf16 column shards -> [{mine}, {H}]: {us(t)} us",
            flush=True,
        )

    # per layer: what the row-parallel linears cost today against the row-sharded scheme
    def today_layer():
        view[:, rank].copy_(amax)
        ca.all_reduce(view)
        view.amax(-1)
        ca.all_reduce(o)
        view[:, rank].copy_(amax)
        ca.all_reduce(view)
        view.amax(-1)
        ca.all_reduce(o)

    qsend = torch.zeros(world, mine, NQ * 128 // world, device=dev).bfloat16()
    qrecv = torch.empty_like(qsend)
    msend = torch.zeros(world, mine, I // world, device=dev).bfloat16()
    mrecv = torch.empty_like(msend)

    def sharded_layer():
        dist.all_to_all_single(qrecv, qsend, group=nccl)  # all query heads of my rows
        dist.all_to_all_single(
            mrecv, msend, group=nccl
        )  # all intermediate columns of my rows
        dist.all_gather_into_tensor(
            cout.view(world, mine, H // world), cin, group=nccl
        )  # my rows, all columns

    t1, t2 = graph_us(today_layer) if not ca.disabled else None, graph_us(sharded_layer)
    if rank == 0:
        print(
            f"rows {rows}: per layer, collectives only: today 2 amax exchanges + 2 all-reduces {us(t1)} us | "
            f"row-sharded: 2 all-to-all + 1 all-gather {us(t2)} us  -> x52: {t1 * 52 / 1000 if t1 else 0:.1f} vs {t2 * 52 / 1000:.1f} ms",
            flush=True,
        )

dist.barrier()
torch.cuda.synchronize()
dist.destroy_process_group()
