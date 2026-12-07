"""Validate + time the gfx908 QSA union kernels (planner + attention) vs the Triton kernel.

Build (venv python, ninja on PATH; build dir must exist; run under timeout):
  PYTHONPATH=$PWD:$PWD/../int8-aiter HIP_VISIBLE_DEVICES=0 ROCM_PATH=/opt/rocm \\
  LD_LIBRARY_PATH=/opt/rocm/lib TORCH_CUDA_ARCH_LIST=gfx908 \\
  .venv/bin/python benchmarks/kernels/gfx908/qsa_union_attn_test.py [indices.pt ...]
"""
import os, pathlib, sys, time, torch
from torch.utils.cpp_extension import load_inline

HERE = pathlib.Path(__file__).parent


def kernel_src(name):
    return (HERE / name).read_text().replace('extern "C" __global__', "__global__")


CUDA_SRC = kernel_src("qsa_union_plan.cu") + kernel_src("qsa_union_attn.cu") + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void qsa_union_plan(torch::Tensor indices, torch::Tensor pages, torch::Tensor masks, torch::Tensor counts, torch::Tensor token_to_req,
                    torch::Tensor block_table, int64_t page_tokens, int64_t num_pages, int64_t rows, int64_t width) {
    qsa_union_plan<<<(rows + 15) / 16, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        indices.data_ptr<int32_t>(), pages.data_ptr<int32_t>(), masks.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
        (int)block_table.size(1), (int)page_tokens, (int)num_pages, (int)rows, (int)width);
}
void qsa_union_attn(torch::Tensor q, torch::Tensor cache, int64_t half, torch::Tensor pages, torch::Tensor masks,
                    torch::Tensor counts, torch::Tensor block_table, torch::Tensor out, double scale_log2) {
    const int rows = q.size(0);
    qsa_union_attn<<<(rows + 15) / 16, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const _Float16*>(q.data_ptr<at::Half>()), q.stride(0), q.stride(1),
        cache.data_ptr<int8_t>(), cache.stride(0), cache.stride(2), (int)cache.size(2), (int)half,
        pages.data_ptr<int32_t>(), masks.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), (int)pages.size(1),
        reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), out.stride(0), out.stride(1),
        rows, (float)scale_log2, 0);
}
void qsa_union_attn_bench(torch::Tensor q, torch::Tensor cache, int64_t half, torch::Tensor pages, torch::Tensor masks,
                    torch::Tensor counts, torch::Tensor block_table, torch::Tensor out, double scale_log2, int64_t mode) {
    const int rows = q.size(0);
    qsa_union_attn<<<(rows + 15) / 16, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const _Float16*>(q.data_ptr<at::Half>()), q.stride(0), q.stride(1),
        cache.data_ptr<int8_t>(), cache.stride(0), cache.stride(2), (int)cache.size(2), (int)half,
        pages.data_ptr<int32_t>(), masks.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), (int)pages.size(1),
        reinterpret_cast<_Float16*>(out.data_ptr<at::Half>()), out.stride(0), out.stride(1),
        rows, (float)scale_log2, (int)mode);
}
"""
BUILD = os.environ.get("QSA_PLAN_BUILD", "/tmp/qsa_plan_build")
os.makedirs(BUILD, exist_ok=True)
MOD = load_inline(name="qsa_union_hip",
                  cpp_sources="void qsa_union_plan(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\n"
                              "void qsa_union_attn(torch::Tensor, torch::Tensor, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);\n"
                              "void qsa_union_attn_bench(torch::Tensor, torch::Tensor, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t);",
                  cuda_sources=CUDA_SRC, functions=["qsa_union_plan", "qsa_union_attn", "qsa_union_attn_bench"], extra_cuda_cflags=["-O3"],
                  verbose=False, build_directory=BUILD)
CAP = 4096
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

def g128_cache_views(cache, head_dim):
    half = ((head_dim + (head_dim // 128) * 2 + 15) // 16) * 16
    key, value = cache.transpose(1, 2).split(half, dim=-1)
    scales = slice(head_dim, head_dim + (head_dim // 128) * 2)
    return key[..., :head_dim], value[..., :head_dim], key[..., scales].view(torch.float16), value[..., scales].view(torch.float16)


def plan(sel, token_to_req, block_table, page_tokens, num_pages):
    rows, width = sel.shape
    groups = (rows + 15) // 16
    pages = torch.full((groups, CAP), -1, dtype=torch.int32, device=sel.device)
    masks = torch.zeros((groups, 2, CAP), dtype=torch.int32, device=sel.device)
    counts = torch.zeros((groups,), dtype=torch.int32, device=sel.device)
    MOD.qsa_union_plan(sel, pages, masks, counts, token_to_req, block_table, page_tokens, num_pages, rows, width)
    return pages, masks, counts


def timed(fn, reps=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def run_case(name, li, token_to_req, nreq, ctx):
    dev = li.device
    rows = li.shape[0]
    HEADS, DIM, PAGE = 4, 256, int(os.environ.get("QSA_PAGE", "16"))
    HALF = ((DIM + 2 * 2 + 15) // 16) * 16
    torch.manual_seed(1)
    cache = torch.randint(-127, 127, (ctx // PAGE, 1, PAGE, 2 * HALF), dtype=torch.int8, device=dev)  # vLLM [block, head, slot, width]
    kf, vf = cache.transpose(1, 2).split(HALF, dim=-1)
    kf[..., DIM:DIM + 4].view(torch.float16).copy_(torch.rand(ctx // PAGE, PAGE, 1, 2, device=dev) * 1.5 + 0.25)
    vf[..., DIM:DIM + 4].view(torch.float16).copy_(torch.rand(ctx // PAGE, PAGE, 1, 2, device=dev) * 1.5 + 0.25)
    q = torch.randn(rows, HEADS, DIM, device=dev, dtype=torch.float16)
    block_table = torch.arange(ctx // PAGE, dtype=torch.int32, device=dev).expand(nreq, -1).contiguous()
    key_cache, value_cache, ks, vs = g128_cache_views(cache, DIM)
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q, key_cache, value_cache, li, block_table, token_to_req, ref, scales=(ks, vs))
    pages, masks, counts = plan(li, token_to_req, block_table, PAGE, cache.shape[0])
    assert not (counts < 0).any(), "planner overflow"
    out = torch.full_like(q, float("nan"))
    MOD.qsa_union_attn(q, cache, HALF, pages, masks, counts, block_table, out, DIM ** -0.5 * 1.4426950408889634)
    torch.cuda.synchronize()
    d = (out.float() - ref.float()).abs()
    rmax = d.amax(dim=(1, 2))
    print(f"{name}: rows {rows} groups {counts.numel()} union mean {counts.float().mean():.0f} max {int(counts.max())}; "
          f"nan {int(out.isnan().sum())}; |diff| max {d.max():.4e} mean {d.mean():.3e} (ref mean |o| {ref.float().abs().mean():.3f}); "
          f"rows maxdiff>2e-3: {(rmax > 2e-3).sum().item()}  >1e-2: {(rmax > 1e-2).sum().item()}")
    t_plan = timed(lambda: plan(li, token_to_req, block_table, PAGE, cache.shape[0]))
    t_union = timed(lambda: MOD.qsa_union_attn(q, cache, HALF, pages, masks, counts, block_table, out, DIM ** -0.5 * 1.4426950408889634))
    t_ref = timed(lambda: qsa_sparse_paged_attention(q, key_cache, value_cache, li, block_table, token_to_req, ref, scales=(ks, vs)))
    print(f"  time: planner {t_plan:.2f} ms + union attn {t_union:.2f} ms = {t_plan + t_union:.2f} ms   vs Triton {t_ref:.2f} ms   "
          f"-> {t_ref / (t_plan + t_union):.1f}x")


if __name__ == "__main__":
    dev = "cuda"
    files = sys.argv[1:] or [str(pathlib.Path(__file__).parents[4] / "logs/qwen4-paiton-pass/qsa-indices-layer.pt")]
    for f in files:
        d = torch.load(f, weights_only=True)
        li = d["logical_indices"].to(dev)
        t2r = d["token_to_req"].to(dev) if "token_to_req" in d else torch.zeros(li.shape[0], dtype=torch.int32, device=dev)
        run_case(pathlib.Path(f).name, li, t2r, int(t2r.max()) + 1, 40960)
