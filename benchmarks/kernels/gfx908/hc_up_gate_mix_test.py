"""Validate + time the fused up-projection/gate-mix HC kernel against the unfused path.

Usage (GPU idle):
  PYTHONPATH=$PWD:$PWD/../int8-aiter .venv/bin/python benchmarks/kernels/gfx908/hc_up_gate_mix_test.py
"""

import torch

from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix, hc_up_gate_mix


def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    dev = "cuda"
    torch.manual_seed(0)
    hc_count, hidden, lowrank = 4, 2048, 256
    weight = torch.randn(hc_count * hidden, lowrank, device=dev, dtype=torch.float16) * 0.05
    for m in (128, 1393, 8192, 16384):
        low = torch.randn(m, lowrank, device=dev, dtype=torch.float16)
        xn = torch.randn(m, hc_count * hidden, device=dev, dtype=torch.float16)
        gate = torch.nn.functional.linear(low, weight)
        ref = hc_gate_mix(xn, gate, hc_count)
        out = hc_up_gate_mix(low, weight, xn, hc_count)
        d = (out.float() - ref.float()).abs()
        t_ref = timed(lambda: hc_gate_mix(xn, torch.nn.functional.linear(low, weight), hc_count))
        t_fused = timed(lambda: hc_up_gate_mix(low, weight, xn, hc_count))
        print(
            f"M {m:6d}: max |diff| {d.max():.3e} mean {d.mean():.3e} "
            f"(|o| mean {ref.float().abs().mean():.3f}); unfused {t_ref:.3f} ms, "
            f"fused {t_fused:.3f} ms ({t_ref / t_fused:.2f}x)"
        )


if __name__ == "__main__":
    main()
