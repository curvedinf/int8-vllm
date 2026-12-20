# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_STEP_TIMELINE: what a report computes from one replay's pieces."""

from vllm.utils import step_timeline


def test_sections_sum_each_named_interval():
    names = ["start", "a.qkv", "a.attn", "a.qkv", "final_norm"]
    ms = [0.01, 0.5, 2.0, 0.25, 0.1]
    sec = step_timeline._sections(names, ms)
    assert set(sec) == set(names)  # every piece counted, the last one too
    assert sec["a.qkv"] == [0.75, 2, 0.5, 0.25]
    assert sec["a.attn"] == [2.0, 1, 2.0, 2.0]
    assert sec["start"] == [0.01, 1, 0.01, 0.01]
    assert sec["final_norm"] == [0.1, 1, 0.1, 0.1]


def test_mark_does_nothing_unless_enabled():
    before = step_timeline._state
    step_timeline.mark("x")
    assert step_timeline._state is before  # off: no state was created


def test_mark_ends_the_current_piece_and_names_the_next():
    """While a capture is recorded in pieces, every mark is handed to the
    capture's splitter; outside one it is nothing."""
    ended = []

    class Cap(step_timeline.Pieces):
        def __init__(self):
            super().__init__([], ["start"])

        def _split(self, name):
            ended.append(name)

    step_timeline._state = {
        "split": None,
        "captures": [],
        "every": 1,
        "calls": 0,
        "replays": [],
    }
    try:
        cap = Cap()
        step_timeline._state["split"] = cap._split
        step_timeline.mark("a.qkv")
        step_timeline.mark("a.attn")
        assert ended == ["a.qkv", "a.attn"]
        step_timeline._state["split"] = None
        step_timeline.mark("outside a capture")
        assert ended == ["a.qkv", "a.attn"]
    finally:
        step_timeline._state = None
