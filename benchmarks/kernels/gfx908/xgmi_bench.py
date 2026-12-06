"""XGMI peer bandwidth between GPU 0 and each peer (all pairs are 1 hop)."""

import torch

for peer in (1, 2, 3):
    torch.cuda.synchronize()
    x = torch.empty(64 << 20, dtype=torch.uint8, device="cuda:0")
    y = torch.empty_like(x, device=f"cuda:{peer}")
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        y.copy_(x)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / 10
    print(
        f"gpu0 -> gpu{peer}: {x.numel() / ms / 1e6:.1f} GB/s ({ms:.2f} ms per 64 MiB)"
    )
