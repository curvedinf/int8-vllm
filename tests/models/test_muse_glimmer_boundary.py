# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Muse Glimmer decoder layer's boundary: with the one-kernel boundary
(``rms_norm_add_norm``) applied, with it switched off, and with it switched on
but not applicable (the eager steps) all give the eager chain's values, and a
chain of layers keeps the residual stream and the normalized input straight
(the next layer's input norm is not applied twice or not at all)."""

import pytest
import torch
import torch.nn as nn

import vllm.model_executor.models.muse_glimmer as G
from vllm.platforms import current_platform


class _Norm(nn.Module):
    """The attribute surface rms_norm_add_norm reads, with a fixed arithmetic."""

    def __init__(self, scale, with_scale=True):
        super().__init__()
        self.with_scale = with_scale
        self.weight_offset = 1
        self.eps = 1e-6
        self.scale = scale
        if with_scale:
            self.weight = nn.Parameter(torch.tensor(scale), requires_grad=False)

    def forward(self, x, scale=None):
        return x * (self.scale if self.with_scale else 1.0)


class _Block(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, *args, **kwargs):
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[-1]
        return x * self.scale + 1.0


def _layer():
    layer = object.__new__(G.MuseGlimmerDecoderLayer)
    nn.Module.__init__(layer)
    layer.input_layernorm = _Norm(1.5)
    layer.self_attn = _Block(0.5)
    layer.post_attention_layernorm = _Norm(2.0)
    layer.pre_feedforward_layernorm = _Norm(0.25)
    layer.mlp = _Block(3.0)
    layer.post_feedforward_layernorm = _Norm(0.75)
    return layer


def _eager(layer, positions, hidden_states, residual):
    """The layer as the eager steps: the Gemma2-style sandwich."""
    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    hidden_states = layer.self_attn(positions=positions, hidden_states=hidden_states)
    hidden_states = layer.post_attention_layernorm(hidden_states)
    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = layer.pre_feedforward_layernorm(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    hidden_states = layer.post_feedforward_layernorm(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states, residual


def _chain(layers, prenormed, rows=7, width=16, device="cpu", dtype=torch.float32):
    """Layers as the model's loop calls them; returns (input to each layer's
    attention after its input norm, the residual stream, prenormed) per layer."""
    torch.manual_seed(1)
    hidden_states, residual, out = (
        torch.randn(rows, width, device=device).to(dtype),
        None,
        [],
    )
    positions = torch.zeros(rows, dtype=torch.int64, device=device)
    for i, layer in enumerate(layers):
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else None
        hidden_states, residual, prenormed = layer(
            positions, hidden_states, residual, prenormed=prenormed, next_in_norm=nxt
        )
        out.append((hidden_states.clone(), residual.clone(), prenormed))
    return out


@pytest.mark.parametrize("flag", [False, True])
def test_decoder_layer_boundary_is_the_eager_chain(monkeypatch, flag):
    """The one-kernel boundary does not apply to these mock norms (FP32, 16
    wide), so the layer runs the eager steps whether the switch is on or off:
    the eager chain's values, layer by layer (the first version of the
    switch's fallback dropped the pre-feedforward norm)."""
    monkeypatch.setattr(G, "_BOUNDARY_ONE_KERNEL", flag)
    layers = [_layer() for _ in range(4)]
    got = _chain(layers, False)
    torch.manual_seed(1)
    hidden_states, residual = torch.randn(7, 16), None
    positions = torch.zeros(7, dtype=torch.int64)
    for i, layer in enumerate(layers):
        expected_h, expected_r = _eager(layer, positions, hidden_states, residual)
        assert torch.equal(got[i][0], expected_h), f"layer {i}: hidden states"
        assert torch.equal(got[i][1], expected_r), f"layer {i}: residual stream"
        assert got[i][2] is False
        hidden_states, residual = expected_h, expected_r


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
def test_decoder_layer_boundary_fused_is_the_eager_chain(monkeypatch):
    """With the kernel applicable (BF16 rows of 6656, the norm modules with
    BF16 weights) and the batch at least the threshold (256 rows, a prefill
    chunk's shape), the fused layer chain gives the eager chain's values."""
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

    if w4a8._ext() is None:
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(5)

    def real_layer():
        layer = object.__new__(G.MuseGlimmerDecoderLayer)
        nn.Module.__init__(layer)
        for name, eps in (
            ("input_layernorm", 1e-6),
            ("post_attention_layernorm", 1e-6),
            ("pre_feedforward_layernorm", 1e-5),
            ("post_feedforward_layernorm", 1e-5),
        ):
            norm = G.MuseGlimmerRMSNorm(6656, eps=eps, weight_offset=1)
            norm.weight.data = ((torch.randn(6656) * 0.2 + 1).bfloat16()).cuda()
            setattr(layer, name, norm)
        layer.self_attn = _Block(0.5)
        layer.mlp = _Block(3.0)
        return layer

    layers = [real_layer() for _ in range(3)]
    shape = dict(rows=256, width=6656, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(G, "_BOUNDARY_ONE_KERNEL", False)
    eager = _chain(layers, False, **shape)
    assert all(pre is False for _, _, pre in eager)
    monkeypatch.setattr(G, "_BOUNDARY_ONE_KERNEL", True)
    fused = _chain(layers, False, **shape)
    assert [pre for _, _, pre in fused] == [
        True,
        True,
        False,
    ]  # the last layer has no next layer
    for i, ((zh, sr, _), (eh, er, _)) in enumerate(zip(fused, eager)):
        if i + 1 < len(layers):
            # the fused tail is the next layer's input norm of the residual stream
            # (the eager layer returns that stream as its hidden states; its
            # second return value is the stream before the last add, unused)
            assert torch.equal(sr.view(torch.uint16), eh.view(torch.uint16)), i
            want_h = layers[i + 1].input_layernorm(eh)
        else:
            # the last layer has no next layer: the eager tail in both chains
            assert sr is not None and er is not None
            want_h = eh
        assert torch.equal(zh.view(torch.uint16), want_h.view(torch.uint16)), i


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs one GPU")
@pytest.mark.parametrize("rows", [4, 8, 16, 128])
def test_decoder_layer_boundary_small_rows_take_the_eager_steps(monkeypatch, rows):
    """Below the threshold (every decode step) the layer runs the eager steps
    even where the kernel would apply: the eager chain's values, nothing
    carried to the next layer (in a replayed graph the one kernel is the
    slower of the two at these row counts)."""
    from vllm.model_executor.layers.quantization.fractional_q4 import w4a8

    if w4a8._ext() is None:
        pytest.skip(f"kernels not built: {w4a8.last_error()}")
    torch.manual_seed(5)

    def real_layer():
        layer = object.__new__(G.MuseGlimmerDecoderLayer)
        nn.Module.__init__(layer)
        for name, eps in (
            ("input_layernorm", 1e-6),
            ("post_attention_layernorm", 1e-6),
            ("pre_feedforward_layernorm", 1e-5),
            ("post_feedforward_layernorm", 1e-5),
        ):
            norm = G.MuseGlimmerRMSNorm(6656, eps=eps, weight_offset=1)
            norm.weight.data = ((torch.randn(6656) * 0.2 + 1).bfloat16()).cuda()
            setattr(layer, name, norm)
        layer.self_attn = _Block(0.5)
        layer.mlp = _Block(3.0)
        return layer

    layers = [real_layer() for _ in range(3)]
    monkeypatch.setattr(G, "_BOUNDARY_ONE_KERNEL", True)
    got = _chain(
        layers, False, rows=rows, width=6656, device="cuda", dtype=torch.bfloat16
    )
    assert [pre for _, _, pre in got] == [False, False, False]
    torch.manual_seed(1)
    hidden_states = torch.randn(rows, 6656, device="cuda").bfloat16()
    residual, positions = None, torch.zeros(rows, dtype=torch.int64, device="cuda")
    for i, layer in enumerate(layers):
        expected_h, expected_r = _eager(layer, positions, hidden_states, residual)
        assert torch.equal(got[i][0].view(torch.uint16), expected_h.view(torch.uint16))
        assert torch.equal(got[i][1].view(torch.uint16), expected_r.view(torch.uint16))
        hidden_states, residual = expected_h, expected_r
