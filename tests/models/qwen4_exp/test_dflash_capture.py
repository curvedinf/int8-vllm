# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch
from torch import nn

from scripts.ptqr_qwen4_draft_cache import save_capture, start_capture
from vllm import distributed


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_hyper_connection = self.mlp_hyper_connection = SimpleNamespace(
            combine=lambda x, mlp, inject: x + mlp * inject,
            mix=lambda x: (x, x[:, 2:], None),
        )

    def forward(self, x):
        return x, torch.ones_like(x), torch.ones_like(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_hc_sequence_parallel = False
        self.config = SimpleNamespace(hidden_size=2, hc_count=2)
        self.embed_tokens = nn.Embedding(16, 2)
        self.layers = nn.ModuleList([Layer(), Layer()])

    def __call__(self, x):
        # The eager branch of support_torch_compile bypasses nn.Module hooks.
        return self.forward(x)

    def forward(self, x):
        residual, out, inject = self.layers[0](x)
        return (residual + out * inject)[:, :2]


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = Decoder()

    def forward(self, input_ids, positions):
        return self.language_model.model(input_ids)


def test_rollout_capture_on_multimodal_root(monkeypatch, tmp_path):
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_rank", lambda: 0)
    wrapper = Wrapper()
    x = torch.arange(20, dtype=torch.float32).view(5, 4)
    assert start_capture(wrapper, start=1, end=5, layers=[0])
    for sl in (slice(0, 3), slice(3, 5)):
        pos = torch.arange(5)[sl].expand(3, -1)
        wrapper(input_ids=x[sl], positions=pos)
    output = tmp_path / "capture.pt"
    assert (
        save_capture(wrapper, tokens=list(range(6)), first=1, prompt_len=3, path=output)
        == 4
    )
    row = torch.load(output, weights_only=True)
    expected = (x[1:] + 1).half().unflatten(-1, (2, 2))
    torch.testing.assert_close(row["mean"][:, 0], expected.mean(1))
    torch.testing.assert_close(row["mixed"][:, 0], expected[:, 1])
    torch.testing.assert_close(row["final"], expected[:, 0])
    assert len(wrapper._forward_pre_hooks) == len(wrapper._forward_hooks) == 0
    assert not wrapper.language_model.model.layers[0]._forward_hooks
