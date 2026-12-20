"""The custom one-shot all-gather and reduce-scatter on ROCm: correct against RCCL, and timed."""
# ruff: noqa: E501, B023, E731, BLE001, E741, E402  (measurement script: imports after the process group, lambdas over loop tensors)

import os

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("cuda:nccl,cpu:gloo")
dev = torch.device(f"cuda:{rank}")
nccl = dist.new_group(backend="nccl")
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

ca = CustomAllreduce(dist.new_group(backend="gloo"), device=rank)
assert not ca.disabled


def graph_us(fn, n=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with ca.capture(), torch.cuda.graph(g, stream=s):
        for _ in range(n):
            fn()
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


torch.manual_seed(100 + rank)
for rows, name, dtype in (
    (128, "verify step bf16", torch.bfloat16),
    (128, "verify step fp16", torch.float16),
    (128, "verify step fp32", torch.float32),
    (512, "quarter chunk", torch.bfloat16),
    (2048, "prefill chunk", torch.bfloat16),
):
    H = 6656
    x = torch.randn(rows, H, device=dev).to(dtype)
    out_rs = ca.custom_reduce_scatter(x)  # [rows / world, H]: summed over ranks
    full = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(full, x.contiguous(), group=nccl)
    exact = (
        torch.stack([f.float() for f in full]).sum(0).to(dtype)
    )  # rank-order FP32 sum, rounded once
    ref_rs = exact[rank * (rows // world) : (rank + 1) * (rows // world)]
    ok_rs = out_rs is not None and torch.equal(
        out_rs.view(torch.int16)
        if dtype != torch.float32
        else out_rs.view(torch.int32),
        ref_rs.view(torch.int16)
        if dtype != torch.float32
        else ref_rs.view(torch.int32),
    )
    ref = x.clone()
    dist.all_reduce(ref, group=nccl)
    if rank == 0 and out_rs is not None:
        print(
            f"{name:14s} RCCL all-reduce vs the exact sum: max|d| {(ref.float() - exact.float()).abs().max().item():.4g}",
            flush=True,
        )
    shard = torch.randn(rows // world, H, device=dev).to(dtype)
    out_ag = (
        ca.custom_all_gather(shard) if shard.nbytes <= ca.max_all_gather_size else None
    )
    ref_ag = torch.empty(rows, H, device=dev, dtype=dtype)
    dist.all_gather_into_tensor(ref_ag, shard, group=nccl)
    ok_ag = (
        torch.equal(
            out_ag.view(torch.int16)
            if dtype != torch.float32
            else out_ag.view(torch.int32),
            ref_ag.view(torch.int16)
            if dtype != torch.float32
            else ref_ag.view(torch.int32),
        )
        if out_ag is not None
        else None
    )
    t_rs = graph_us(lambda: ca.custom_reduce_scatter(x)) if ok_rs else None
    t_ag = graph_us(lambda: ca.custom_all_gather(shard)) if out_ag is not None else None
    r_rs = graph_us(lambda: dist.reduce_scatter_tensor(ref_rs.clone(), x, group=nccl))
    r_ag = graph_us(lambda: dist.all_gather_into_tensor(ref_ag, shard, group=nccl))
    if rank == 0:
        f = lambda v: f"{v:7.1f}" if v is not None else "    n/a"  # noqa: E731
        print(
            f"{name:14s} reduce-scatter [{rows}, {H}] -> [{rows // world}, {H}]: custom {f(t_rs)} us (correct {ok_rs}) | RCCL {r_rs:7.1f} us   ||   "
            f"all-gather [{rows // world}, {H}] -> [{rows}, {H}] ({shard.nbytes / 2**20:.2f} MiB in): custom {f(t_ag)} us (correct {ok_ag}) | RCCL {r_ag:7.1f} us",
            flush=True,
        )
dist.barrier()
torch.cuda.synchronize()
dist.destroy_process_group()
