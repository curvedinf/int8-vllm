"""Validation + timing for qsa_union_plan.cu (gfx908), built with torch load_inline.

Build (venv python, ninja on PATH):
  rm -rf /tmp/qsa_plan_build && HIP_VISIBLE_DEVICES=0 ROCM_PATH=/opt/rocm \
  LD_LIBRARY_PATH=/opt/rocm/lib TORCH_CUDA_ARCH_LIST=gfx908 \
  .venv/bin/python benchmarks/kernels/gfx908/qsa_union_plan_test.py [real-indices.pt]
"""
import os, pathlib, sys, time, torch
from torch.utils.cpp_extension import load_inline

SRC = pathlib.Path(__file__).with_name("qsa_union_plan.cu").read_text().replace(
    'extern "C" __global__ void __launch_bounds__(kThreads, 1) qsa_union_plan(',
    '__global__ void __launch_bounds__(kThreads, 1) qsa_union_plan(')
CUDA_SRC = SRC + r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void qsa_union_plan(torch::Tensor indices, torch::Tensor pages, torch::Tensor masks, torch::Tensor counts, torch::Tensor token_to_req, int64_t rows, int64_t width) {
    const int groups = (rows + 15) / 16;
    qsa_union_plan<<<groups, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        indices.data_ptr<int32_t>(), pages.data_ptr<int32_t>(), masks.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(), (int)rows, (int)width);
}
'''
BUILD = os.environ.get("QSA_PLAN_BUILD", "/tmp/qsa_plan_build")
os.makedirs(BUILD, exist_ok=True)
MOD = load_inline(name="qsa_union_plan_hip",
                  cpp_sources="void qsa_union_plan(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);",
                  cuda_sources=CUDA_SRC, functions=["qsa_union_plan"], extra_cuda_cflags=["-O3"],
                  verbose=False, build_directory=BUILD)


def plan(sel):
    rows, width = sel.shape
    groups = (rows + 15) // 16
    pages = torch.full((groups, 4096), -1, dtype=torch.int32, device=sel.device)
    masks = torch.zeros((groups, 2, 4096), dtype=torch.int32, device=sel.device)
    counts = torch.zeros((groups,), dtype=torch.int32, device=sel.device)
    token_to_req = torch.zeros((rows,), dtype=torch.int32, device=sel.device)
    MOD.qsa_union_plan(sel, pages, masks, counts, token_to_req, rows, width)
    return pages, masks, counts


def reference(sel):
    out = []
    for g in range((sel.shape[0] + 15) // 16):
        blk = sel[g * 16:(g + 1) * 16]
        pages = {}
        for q in range(blk.shape[0]):
            for tok in blk[q].tolist():
                if tok >= 0:
                    bit = 1 << (q * 4 + (tok & 3) - (32 if q >= 8 else 0))
                    pages.setdefault(tok >> 2, [0, 0])[0 if q < 8 else 1] |= bit
        out.append(({p: tuple(v) for p, v in pages.items()}, len(pages)))
    return out


def check(name, sel, reps=20):
    t0 = time.time(); pg, mk, ct = plan(sel); torch.cuda.synchronize(); ms = (time.time() - t0) * 1e3
    ref = reference(sel); bad = 0
    for g, (want, n) in enumerate(ref):
        ctg = int(ct[g]) & 0x7FFFFFFF
        got = {int(p): (int(mk[g, 0, i]) & 0xFFFFFFFF, int(mk[g, 1, i]) & 0xFFFFFFFF)
               for i, p in enumerate(pg[g, :ctg].tolist()) if p >= 0}
        if ctg != n or got != want or int(ct[g]) < 0:
            bad += 1
            if bad <= 2:
                miss = set(want) - set(got); extra = set(got) - set(want)
                md = [p for p in set(want) & set(got) if want[p] != got[p]]
                print(f"  group {g}: count {ctg} vs {n} (overflow {int(ct[g]) < 0}); missing {len(miss)} extra {len(extra)} maskdiff {len(md)}"
                      + (f"; e.g. page {md[0]}: want {want[md[0]]} got {got[md[0]]}" if md else ""))
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.time(); plan(sel); torch.cuda.synchronize(); ts.append((time.time() - t0) * 1e3)
    print(f"{name}: {'OK' if not bad else f'{bad} BAD groups'}; max group {int(ct.max() & 0x7FFFFFFF)} (cap 4096, overflows {int((ct < 0).sum())}); "
          f"hot median {sorted(ts)[len(ts) // 2]:.2f} ms; first call {ms:.2f} ms")


dev = "cuda"; torch.manual_seed(0)
rows, width = 4096, 512
sel = torch.full((rows, width), -1, dtype=torch.int32, device=dev)
for g in range(rows // 16):
    pool = torch.randperm(10240, device=dev)[:950]
    for q in range(16):
        pgs = pool[torch.randperm(950, device=dev)[:445]].tolist()
        toks = []
        for p in pgs:
            toks.extend(range(p * 4, p * 4 + int(torch.randint(1, 5, (1,)))))
            if len(toks) >= width: break
        sel[g * 16 + q, : len(toks)] = torch.tensor(toks[:width], dtype=torch.int32, device=dev)
check("synthetic 4096x512", sel)
if len(sys.argv) > 1:
    real = torch.load(sys.argv[1], weights_only=True)["logical_indices"].to(dev)
    check(f"real {tuple(real.shape)}", real)
