# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_STEP_TIMELINE=1: a wall-clock timeline of a captured forward.

HIP events recorded into a graph cannot be queried after a replay on this
stack (``invalid resource handle``), the kernel-readable ``clock64()`` is a
per-CU counter (26M cycles apart between CUs) that also moves with a power
cap, and gfx908 has no real-time counter a kernel can read. So the forward is
captured in pieces instead: each ``mark()`` ends the current capture and
starts the next one on the same stream and memory pool, and a replay runs the
pieces back to back with an ordinary event between them.

The pieces of one capture share a pool and are replayed in capture order, as
torch requires. A boundary costs 12-15 us on the GPU (a graph launch and an
event) and about 29 us of CPU, against about 465 us of GPU work per piece in
a decode step, so the CPU runs ahead after the first long section; the first
few pieces of a step can still be CPU-bound. The timeline is a diagnostic:
its boots are not for throughput numbers.

Boot it with ``VLLM_DISABLE_CUDAGRAPH_MEM_PROFILE=1`` and a lower
``GPU_MEMORY_UTILIZATION``: the worker's boot-time estimate of graph memory
extrapolates from the second captured graph, and the pieces inflate that
sample (20.8 GiB against 0.3 stock), which left 0.82 GiB for the KV cache.
Only graphs captured through the model runner's graph manager are split;
the sampler's and the drafter's graphs are not.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

_state: dict[str, Any] | None = None


def enabled() -> bool:
    """The captured-forward timeline (pieces split at the marks)."""
    return os.environ.get("VLLM_STEP_TIMELINE") == "1"


def marks_enabled() -> bool:
    """Whether the model's marks are emitted at all: either timeline."""
    return enabled() or os.environ.get("VLLM_PREFILL_TIMELINE") == "1"


def _start() -> dict[str, Any]:
    global _state
    if _state is None:
        _state = {
            "split": None,  # the capture being recorded now
            "captures": [],  # finished captures, oldest first
            "every": int(os.environ.get("VLLM_STEP_TIMELINE_EVERY", "20")),
            "calls": 0,
        }
    return _state


def mark(name: str) -> None:
    """The section that starts here. While a capture is being recorded in
    pieces, this ends the current piece and names the next."""
    if _eager():
        _eager_mark(name)
    if _state is None:
        if not enabled():
            return
        _start()
    split = _state["split"]
    if split is not None:
        split(name)


# VLLM_PREFILL_TIMELINE=1: the GPU time of every section of an eager (prefill)
# forward.  Outside a graph an event can be recorded and read back on this
# stack, so each mark records one and the forward's sections are the gaps
# between consecutive events, from the model's ``start`` mark to the next
# forward's.  Only forwards of many marks are reported (prefill chunks), and
# while VLLM_PREFILL_TIMELINE_ARM_FILE names an existing file if it is set.
# A report costs a synchronize a forward: a diagnostic, not a serving mode.
_eager_events: list = []
_eager_reports = 0
arm_file = os.environ.get("VLLM_PREFILL_TIMELINE_ARM_FILE")


def _eager() -> bool:
    return os.environ.get("VLLM_PREFILL_TIMELINE") == "1"


def _eager_mark(name: str) -> None:
    global _eager_reports, _eager_events
    import time

    if torch.cuda.is_current_stream_capturing():
        return
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    # a forward runs from the model's ``start`` mark to the next forward's: what follows
    # lm_head (the sampler, the drafter) closes the forward before it. Only a forward
    # with many marks (a prefill chunk: about 1,300) is reported; the decode steps and
    # the start-up runs, with about 120, are dropped at their next ``start``.
    if name == "start":
        whole = _eager_events
        _eager_events = []
        # VLLM_PREFILL_TIMELINE_ARM_FILE: while this file exists and not otherwise. The
        # server's own start-up runs are forwards with many marks too.
        armed = arm_file is None or os.path.exists(arm_file)
        if armed and len(whole) > int(
            os.environ.get("VLLM_PREFILL_TIMELINE_MIN_MARKS", "600")
        ):
            _eager_reports += 1
            if _eager_reports <= int(
                os.environ.get("VLLM_PREFILL_TIMELINE_REPORTS", "40")
            ):
                _report(whole + [(name, ev, time.perf_counter())], _eager_reports)
    _eager_events.append((name, ev, time.perf_counter()))


def _report(_eager_events, index):
    torch.cuda.synchronize()
    gpu = {}
    cpu = {}
    for (n0, e0, t0), (n1, e1, t1) in zip(_eager_events, _eager_events[1:]):
        gpu[n0] = gpu.get(n0, 0.0) + e0.elapsed_time(e1)
        cpu[n0] = cpu.get(n0, 0.0) + (t1 - t0) * 1e3
    whole = _eager_events[0][1].elapsed_time(_eager_events[-1][1])
    wall = (_eager_events[-1][2] - _eager_events[0][2]) * 1e3
    parts = sorted(gpu.items(), key=lambda kv: -kv[1])
    print(
        f"[prefill-timeline] forward {index}: {whole:.1f} ms of GPU time over "
        f"{len(_eager_events)} marks ({wall:.1f} ms of host wall); sections (gpu ms / "
        "host ms between the marks): "
        + ", ".join(f"{n} {t:.1f}/{cpu[n]:.1f}" for n, t in parts[:28])
        + f"; rest {sum(t for _, t in parts[28:]):.1f}",
        flush=True,
    )


class Pieces:
    """A captured forward as a sequence of graphs: ``graphs[i]`` runs the
    section ``names[i]`` up to the next mark. ``replay`` is the serving path
    and records an event after every piece."""

    def __init__(self, graphs: list, names: list[str]) -> None:
        self.graphs = graphs
        self.names = names
        self.evs = [
            torch.cuda.Event(enable_timing=True) for _ in range(len(graphs) + 1)
        ]
        self.replays = 0
        self.reported = 0

    def replay(self) -> None:
        evs = self.evs
        evs[0].record()
        rec = torch.cuda.Event.record
        for i, g in enumerate(self.graphs):
            g.replay()
            rec(evs[i + 1])
        self.replays += 1

    def intervals_ms(self) -> list[float]:
        for e in self.evs:
            e.synchronize()  # a device sync alone has left events "not completed"
        return [
            self.evs[i].elapsed_time(self.evs[i + 1]) for i in range(len(self.graphs))
        ]


class PieceCapture(Pieces):
    """Capture context for one graph, split at marks. Entering it starts the
    first piece on the capture stream; leaving it ends the last one. After
    that the object replays like the graph it replaces."""

    def __init__(self, pool, stream, error_mode: str, label: str) -> None:
        self.pool = pool
        self.stream_ctx = torch.cuda.stream(stream)
        self.error_mode = error_mode
        self.label = label
        super().__init__([], ["start"])

    def __enter__(self) -> PieceCapture:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.stream_ctx.__enter__()
        self._begin()
        assert _state is not None
        _state["split"] = self._split
        return self

    def _begin(self) -> None:
        g = torch.cuda.CUDAGraph()
        g.capture_begin(self.pool, capture_error_mode=self.error_mode)
        self.graphs.append(g)

    def _split(self, name: str) -> None:
        self.graphs[-1].capture_end()
        self.names.append(name)
        self._begin()

    def __exit__(self, *exc) -> None:
        assert _state is not None
        _state["split"] = None
        self.graphs[-1].capture_end()
        self.stream_ctx.__exit__(*exc)
        self.evs = [
            torch.cuda.Event(enable_timing=True) for _ in range(len(self.graphs) + 1)
        ]
        _state["captures"].append(self)


def capture_context(graph, pool, stream, error_mode: str, label: str):
    """The capture context the graph manager uses for one graph: stock
    ``torch.cuda.graph``, or in the timeline mode a ``PieceCapture``."""
    if _state is None and not enabled():
        return torch.cuda.graph(
            graph, pool, stream=stream, capture_error_mode=error_mode
        )
    _start()
    return PieceCapture(pool, stream, error_mode, label)


def note_replay(e0, e1) -> None:
    """Two HIP events recorded around one replay by the graph manager (when
    the attention trace is off). They give the device wall of the replay that
    a report reads."""
    if _state is not None:
        _state["around"] = (e0, e1)


def _sections(names: list[str], ms: list[float]) -> dict[str, list[float]]:
    """Per section name: total ms, count, largest, smallest."""
    out: dict[str, list[float]] = {}
    for name, d in zip(names, ms):
        s = out.setdefault(name, [0.0, 0.0, 0.0, float("inf")])
        s[0] += d
        s[1] += 1
        s[2] = max(s[2], d)
        s[3] = min(s[3], d)
    return out


def maybe_report() -> None:
    """Called by the model runner after a step. Every ``VLLM_STEP_TIMELINE_EVERY``
    calls it reads the last replay of each capture that ran since the previous
    report and appends it as a JSON line to ``VLLM_STEP_TIMELINE_FILE``
    (``<file>.<device>``), or prints a summary when no file is given."""
    if _state is None or not _state["captures"]:
        return
    _state["calls"] += 1
    if _state["calls"] % _state["every"]:
        return
    torch.cuda.synchronize()
    around = _state.pop("around", None)
    replay_ms = around[0].elapsed_time(around[1]) if around else None
    path = os.environ.get("VLLM_STEP_TIMELINE_FILE")
    for ci, cap in enumerate(_state["captures"]):
        if cap.replays == cap.reported:
            continue  # not replayed since the previous report
        first = cap.reported == 0
        cap.reported = cap.replays
        ms = cap.intervals_ms()
        sec = _sections(cap.names, ms)
        rec = {
            "call": _state["calls"],
            "capture": ci,
            "label": cap.label,
            "pieces": len(ms),
            "total_ms": round(sum(ms), 3),
            "around_ms": replay_ms,
            "sections": {
                k: [round(v[0], 3), int(v[1]), round(v[2], 3), round(v[3], 3)]
                for k, v in sec.items()
            },
            "ms": [round(x, 3) for x in ms],
            "names": cap.names if first else None,
        }
        if path:
            try:
                with open(f"{path}.{torch.cuda.current_device()}", "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        else:
            top = sorted(sec.items(), key=lambda kv: -kv[1][0])[:16]
            print(
                f"[steptime] {cap.label} capture {ci} report {cap.reported}: "
                f"{rec['total_ms']:.1f} ms over {len(ms)} pieces | "
                + " ".join(f"{k} {v[0]:.2f}" for k, v in top),
                flush=True,
            )
