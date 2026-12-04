# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.amd import model as qwen4


class Mixer:
    def __init__(self, index):
        self.index = index

    def combine(self, hidden, output, injection):
        # Four HC streams, H=2. Each stream receives a distinct update.
        return (hidden.unflatten(-1, (4, 2)) + injection * output[:, None]).flatten(-2)

    def mix(self, hidden):
        return hidden, hidden.unflatten(-1, (4, 2))[:, self.index], None

    def combine_and_mix(self, hidden, output, injection):
        return self.mix(self.combine(hidden, output, injection))


class Layer:
    def __init__(self, index):
        self.index = index
        self.mlp_hyper_connection = Mixer(index)
        self.attn_hyper_connection = Mixer(index)

    def __call__(self, hidden_states, prev_block_output, prev_injection, **kwargs):
        if prev_block_output is not None:
            hidden_states = self.mlp_hyper_connection.combine(
                hidden_states, prev_block_output, prev_injection
            )
        output = torch.full_like(hidden_states[:, :2], self.index + 1)
        injection = torch.arange(1, 5, dtype=output.dtype)[None, :, None]
        return hidden_states, output, injection


@pytest.mark.parametrize("mode", ["mean", "mixed"])
def test_dflash_completed_hc_layers(monkeypatch, mode):
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(qwen4, "get_pp_group", lambda: pp)
    target = SimpleNamespace(
        config=SimpleNamespace(hc_count=4, hidden_size=2),
        layers=[Layer(i) for i in range(3)],
        hyper_connection_mixer=Mixer(0),
        aux_hidden_state_layers=(),
        dflash_hc_tap=mode,
        start_layer=0,
        end_layer=3,
        use_hc_sequence_parallel=False,
        _mtp_hidden_buffer=None,
    )
    embeddings = torch.tensor([[3, 5], [10, 2]], dtype=torch.float32)
    positions = torch.arange(len(embeddings))
    forward = qwen4.Qwen4ExpModel.forward
    standalone = forward(target, None, positions, inputs_embeds=embeddings)
    target.aux_hidden_state_layers = (1, 2)
    final, taps = forward(target, None, positions, inputs_embeds=embeddings)
    torch.testing.assert_close(final, standalone)
    torch.testing.assert_close(final, embeddings + 6)
    assert len(taps) == 2
    # Capture after the first and second blocks, including each pending update.
    # The learned modes read the following block's distinct mixer in each case.
    expected = (2, 9) if mode == "mixed" else (2.5, 7.5)
    for tap, delta in zip(taps, expected):
        torch.testing.assert_close(tap, embeddings + delta)
