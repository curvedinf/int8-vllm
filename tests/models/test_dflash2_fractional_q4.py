# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash-2 drafter of a ``fractional_q4`` checkpoint reproduces Meta's
reference arithmetic outside the QAD too: BF16 aux surfaces stay BF16, the
grouped convolution and the selector score follow the reference, and
candidates are selected by the reference rule.

The reference is ``examples/models/muse-glimmer/model/dflash2.py`` and
``source_transformations/cuda.py`` of pytorch/executorch.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
)
from vllm.model_executor.models import qwen3_dflash2 as m
from vllm.model_executor.models.qwen3_dflash import SiluMulTwoRounding

BF16 = torch.bfloat16


def _reference_convolve(x, delta, base, side, taps, group_size):
    """Meta's DFlashGroupedConv._convolve (eager) on [rows, hidden] input:
    FP32 throughout, one rounding to the input dtype at the end."""
    groups = x.shape[-1] // group_size
    blocks = x.float().unflatten(-1, (groups, group_size)).unsqueeze(0)
    delta = delta.float().unsqueeze(0)
    coefficients = base[side].float().view(
        1, 1, taps, groups, group_size
    ) + delta.unsqueeze(-1)
    output = coefficients[:, :, 0] * blocks
    for tap in range(1, taps):
        shifted = F.pad(blocks, (0, 0, 0, 0, tap, 0))[:, : blocks.shape[1]]
        output = output + coefficients[:, :, tap] * shifted
    return output.flatten(-2).squeeze(0).to(x.dtype)


def _reference_scores(selector, candidate_ids, unary_logits, hidden, anchors, top_k):
    """Meta's CandidateSelector.forward: pair scores in BF16, the sum in FP32."""
    predecessor_ids = torch.cat(
        (
            anchors[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = selector.predecessor_codebook[predecessor_ids]
    successors = selector.successor_codebook[candidate_ids]
    hidden = selector.hidden_projection(hidden)
    pair_scores = torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )
    return unary_logits.float()[:, :, None] + pair_scores.float()


class _Proj(torch.nn.Module):
    """Stand-in for the selector's ``ReplicatedLinear`` hidden projection."""

    def __init__(self):
        super().__init__()
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        self.weight = torch.nn.Parameter(torch.randn(8, 32).to(BF16))
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x):
        return F.linear(x, self.weight)


def _bare_selector(exact):
    selector = m.CandidateSelector.__new__(m.CandidateSelector)
    torch.nn.Module.__init__(selector)
    selector.top_k = 4
    selector.post_softcap = None
    selector.exact_bf16 = exact
    g = torch.Generator().manual_seed(0)
    selector.predecessor_codebook = torch.nn.Parameter(
        torch.randn(300, 8, generator=g).to(BF16)
    )
    selector.successor_codebook = torch.nn.Parameter(
        torch.randn(300, 8, generator=g).to(BF16)
    )
    selector.hidden_projection = _Proj()
    return selector


def test_swiglu_rounds_twice_like_the_reference():
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(4096, 256, generator=g) * 4).to(BF16)
    out = SiluMulTwoRounding()(x)
    gate, up = x.chunk(2, dim=-1)
    want = F.silu(gate) * up
    assert out.dtype == BF16
    assert torch.equal(out.view(torch.uint16), want.view(torch.uint16))
    # A single FP32 rounding of the product differs on some elements.
    fused = (F.silu(gate.float()) * up.float()).to(BF16)
    assert not torch.equal(fused.view(torch.uint16), want.view(torch.uint16))


def test_selector_scores_add_in_fp32_only_for_exact_checkpoints():
    g = torch.Generator().manual_seed(2)
    b, steps, top_k = 3, 2, 4
    candidate_ids = torch.randint(0, 300, (b, steps, top_k), generator=g)
    unary = (torch.randn(b, steps, top_k, generator=g) * 3).to(BF16)
    hidden = torch.randn(b, steps, 32, generator=g).to(BF16)
    anchors = torch.randint(0, 300, (b,), generator=g)

    exact = _bare_selector(True)
    want = _reference_scores(exact, candidate_ids, unary, hidden, anchors, top_k)
    # The compiled module wrapper needs a serving config; the score kernel
    # is the same function the forward calls.
    scores = m._score_edges(
        exact.predecessor_codebook,
        exact.successor_codebook,
        candidate_ids,
        unary,
        exact.hidden_projection(hidden),
        anchors,
        top_k,
        exact=True,
    )
    assert scores.dtype == torch.float32
    assert torch.equal(scores, want)

    # The stock path adds in BF16 on the same operands.
    scores = m._score_edges(
        exact.predecessor_codebook,
        exact.successor_codebook,
        candidate_ids,
        unary,
        exact.hidden_projection(hidden),
        anchors,
        top_k,
    )
    assert scores.dtype == BF16
    assert torch.equal(scores.view(torch.uint16), want.to(BF16).view(torch.uint16))


def _conv(exact):
    conv = m.DFlashGroupedConv.__new__(m.DFlashGroupedConv)
    torch.nn.Module.__init__(conv)
    conv.block_size, conv.taps, conv.group_size = 16, 2, 16
    conv.num_groups = 8
    conv.exact_bf16 = exact
    conv.base_kernel = torch.nn.Parameter(torch.randn(2, 2, 128).to(BF16))
    conv.kernel_projection = _Proj()
    conv.kernel_projection.weight = torch.nn.Parameter(torch.randn(32, 128).to(BF16))
    return conv


@pytest.mark.parametrize("exact", [True, False])
def test_grouped_conv_hook_respects_the_checkpoint(exact):
    conv = _conv(exact)
    before = conv.kernel_projection.weight.data.clone()
    base_before = conv.base_kernel.data.clone()
    conv.process_weights_after_loading()
    # The INT8 path keeps the BF16 projection weight and adds int8 copies
    # (plus int8 base planes); an exact checkpoint gets neither.
    assert torch.equal(
        conv.kernel_projection.weight.data.view(torch.uint16),
        before.view(torch.uint16),
    )
    assert hasattr(conv, "_kp_q") is not exact
    if exact:
        assert torch.equal(
            conv.base_kernel.data.view(torch.uint16), base_before.view(torch.uint16)
        )


def test_selector_hook_respects_the_checkpoint():
    for exact in (True, False):
        selector = _bare_selector(exact)
        before = {
            name: getattr(selector, name).data.clone()
            for name in ("predecessor_codebook", "successor_codebook")
        }
        selector.process_weights_after_loading()
        # The INT8 path keeps the BF16 weights and adds int8 copies; an exact
        # checkpoint gets neither the copies nor the int8 codebooks.
        assert hasattr(selector, "_hp_q") is not exact
        assert hasattr(selector, "_pc_q") is not exact
        for name, tensor in before.items():
            assert torch.equal(
                getattr(selector, name).data.view(torch.uint16),
                tensor.view(torch.uint16),
            )


def test_fractional_q4_config_flags_the_exact_surfaces():
    assert FractionalQ4Config.exact_bf16_aux and FractionalQ4Config.reference_arith
    from vllm.model_executor.layers.quantization.fractional_q4.config import (
        is_fractional_q4,
    )

    assert is_fractional_q4(FractionalQ4Config())
    assert not is_fractional_q4(None)


def test_reference_top_k_keeps_lowest_ids_at_a_tied_cutoff(default_vllm_config):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    processor = LogitsProcessor(1000, scale=1.0)

    class Shard:
        num_org_vocab_padding = 0
        org_vocab_start_index = 0

    class Head:
        tp_size = 1
        shard_indices = Shard()

    head = Head()
    h = torch.zeros(1, 8, dtype=BF16)
    # Logits with a four-way tie at the cutoff of k=3.
    logits = torch.full((1, 1000), -1.0)
    for token in (17, 405, 406, 900):
        logits[0, token] = 2.0
    logits[0, 3] = 5.0

    processor._apply_head = lambda lm_head, hidden, bias=None: logits.to(BF16)

    ids, values = processor.get_top_k_tokens_reference_rule(head, h, 3)
    # 3 wins outright; among the tied 2.0 the three lowest ids are kept.
    assert set(ids[0].tolist()) == {3, 17, 405}
    assert values.dtype == torch.float32
    assert values[0, 0].item() == 5.0
    ids4, _ = processor.get_top_k_tokens_reference_rule(head, h, 4)
    assert set(ids4[0].tolist()) == {3, 17, 405, 406}


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


def test_grouped_conv_kernel_matches_the_reference_bitwise():
    """The fork's Triton grouped convolution is the eager reference: FP32
    taps summed in order, one rounding to BF16.

    The reference convolves one block of query tokens per call (its padding
    masks the previous block); the kernel sees all blocks stacked and masks
    at each multiple of ``block_size``.
    """
    _gpu()
    g = torch.Generator().manual_seed(3)
    block, blocks, taps, group_size, hidden = 16, 8, 2, 16, 128
    rows = block * blocks
    conv = _conv(True)
    conv.base_kernel = torch.nn.Parameter(conv.base_kernel.data.cuda())
    conv.kernel_projection.weight = torch.nn.Parameter(
        conv.kernel_projection.weight.data.cuda()
    )
    x = (torch.randn(rows, hidden, generator=g) * 2).to(BF16).cuda()
    # kernel_projection outputs [side, tap, group] coefficients per row.
    coefficients = conv.kernel_projection(x).reshape(rows, 2, taps, conv.num_groups)
    with torch.no_grad():
        prepared = conv._convolve(x, coefficients[:, 0], 0)
        finished = conv._convolve(prepared, coefficients[:, 1], 1)

    def reference(h, delta, side):
        per_block = []
        for b in range(blocks):
            rows_b = h[b * block : (b + 1) * block]
            delta_b = delta[b * block : (b + 1) * block].unsqueeze(0)
            per_block.append(
                _reference_convolve(
                    rows_b, delta_b.squeeze(0), conv.base_kernel, side, taps, group_size
                )
            )
        return torch.cat(per_block)

    want_prepare = reference(x, coefficients[:, 0], 0)
    want_finish = reference(prepared, coefficients[:, 1], 1)
    assert torch.equal(prepared.view(torch.uint16), want_prepare.view(torch.uint16))
    assert torch.equal(finished.view(torch.uint16), want_finish.view(torch.uint16))
    # The block boundary is where a whole-sequence padding would differ.
    whole = _reference_convolve(
        x, coefficients[:, 0], conv.base_kernel, 0, taps, group_size
    )
    assert not torch.equal(whole.view(torch.uint16), prepared.view(torch.uint16))
