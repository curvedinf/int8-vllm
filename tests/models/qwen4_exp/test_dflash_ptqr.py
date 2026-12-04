# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch.nn import functional as F

from scripts.ptqr_qwen4_draft import Projection


@pytest.mark.parametrize(
    "packed,row_parallel", [(True, False), (True, True), (False, False)]
)
def test_dflash_training_replays_served_weight_grids(packed, row_parallel):
    rng = torch.Generator().manual_seed(4321)
    groups = torch.tensor([0.25, 1.0, 0.5, 2.0, 0.125, 0.75, 0.33, 1.25])
    w = (torch.randn(32, 8, 128, generator=rng) * groups[:, None]).flatten(1).bfloat16()
    x = torch.randn(8, 1024, generator=rng).bfloat16().requires_grad_()
    proj = Projection(w, quantized_activation=packed, row_parallel=row_parallel)
    proj.tau = 0.0
    actual = proj(x)

    with torch.no_grad():
        scales = proj.scale.half().float().unsqueeze(-1)
        z = w.float().unflatten(-1, (-1, 128)) / scales
        codes = (z.sign() * (z.abs() + 0.5).floor()).clamp(-127, 127)
        grid = (codes * scales).flatten(-2).bfloat16()
        context = F.linear(x, grid)
        torch.testing.assert_close(proj.context(x), context, atol=0, rtol=0)
        if packed:
            # Independent integer matmul on the actual CK layouts. TP4 returns
            # one BF16 partial per input shard before reducing the results.
            shards = 4 if row_parallel else 1
            partials = []
            for xs, ws in zip(
                x.float().chunk(shards, -1), grid.float().chunk(shards, -1)
            ):
                xs_scale = xs.abs().amax(-1, keepdim=True) / 127
                ws_scale = ws.abs().amax(-1, keepdim=True) / 127
                q = (xs * xs_scale.reciprocal() + 0.5).floor().clamp(-127, 127)
                v = (ws / ws_scale).round().clamp(-127, 127)
                dot = q.int() @ v.int().T
                partials.append((dot.float() * xs_scale * ws_scale.T).bfloat16())
            expected = torch.stack(partials).sum(0, dtype=torch.float32).bfloat16()
            assert not torch.equal(expected, context)
        else:
            expected = context
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.01)

    actual.float().square().mean().backward()
    for p in (x, proj.weight, proj.scale):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
