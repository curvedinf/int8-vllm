"""Time each hyper-connection op at the production prefill shape (TP4).

Per GatedResidual call with M = 8192 tokens, hc_count 4, hidden 2048,
low-rank 256: combine+norm, down GEMM (8192 -> 272), silu, up GEMM
(256 -> 8192), gate mix. Both modules of a layer run this pipeline.
Usage: HIP_VISIBLE_DEVICES=0 PYTHONPATH=... python hc_bench.py
"""

import torch

from vllm.models.qwen4_exp.amd.ops.hc import (
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    grouped_gemma_rmsnorm,
)

torch.manual_seed(0)
dev = "cuda"
M, HC, H, R = 8192, 4, 2048, 256
hidden = torch.randn(M, HC * H, device=dev, dtype=torch.float16)
block = torch.randn(M, H, device=dev, dtype=torch.float16)
inject = torch.randn(M, HC, device=dev, dtype=torch.float16)
w_norm = torch.randn(HC * H, device=dev, dtype=torch.float16)
w_down = torch.randn(R + HC, HC * H, device=dev, dtype=torch.float16) * 0.02
w_up = torch.randn(HC * H, R, device=dev, dtype=torch.float16) * 0.02


def timeit(label, fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / n
    print(f"{label:36s} {ms:8.3f} ms", flush=True)
    return ms


t = {}
t["mix norm (first module)"] = timeit(
    "grouped_gemma_rmsnorm", lambda: grouped_gemma_rmsnorm(hidden, w_norm, 1e-6, HC)
)
t["combine+norm"] = timeit(
    "hc_combine_norm",
    lambda: hc_combine_norm(hidden, block, inject, w_norm, 1e-6, HC),
)
_, xn = hc_combine_norm(hidden, block, inject, w_norm, 1e-6, HC)
packed = xn @ w_down.t()
t["down gemm"] = timeit("down GEMM [8192x8192]@[8192x272]", lambda: xn @ w_down.t())
low = hc_silu(packed, HC)
t["silu"] = timeit("hc_silu", lambda: hc_silu(packed, HC))
t["up gemm"] = timeit("up GEMM [8192x256]@[256x8192]", lambda: low[:, :R] @ w_up.t())
gate = low[:, :R] @ w_up.t()
t["gate mix"] = timeit("hc_gate_mix", lambda: hc_gate_mix(xn, gate, HC))
per_module = (
    t["combine+norm"] + t["down gemm"] + t["silu"] + t["up gemm"] + t["gate mix"]
)
print(
    f"\nper module {per_module:.2f} ms; per layer (2 modules) {2 * per_module:.2f} ms; "
    f"per chunk x40 layers {80 * per_module:.0f} ms"
)
gemm = t["down gemm"] + t["up gemm"]
flops = 2 * M * HC * H * (R + HC) + 2 * M * R * HC * H
print(
    f"GEMM share {100 * gemm / per_module:.0f}% "
    f"({flops / gemm / 1e9:.1f} TFLOPS over the two GEMMs)"
)
print(f"elementwise share {100 * (per_module - gemm) / per_module:.0f}%")
with open("/sys/class/drm/card0/device/hwmon/hwmon0/freq1_input") as f:
    print("clock MHz:", int(f.read()) / 1e6)
