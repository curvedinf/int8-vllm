# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a decoder layer's forward time goes, per rank.

Enabled only when VLLM_QWEN4_SECT names an output prefix. Forward hooks on
every decoder layer, its attention and MoE submodules, and the attention
block's own child modules time these spans per layer call with HIP events:
the attention block (attention), its input projections (attn_in: in_proj_*,
qkv_proj), the GDN convolution (attn_conv), the sparse-attention indexer
(attn_indexer), its output projection including the all-reduce (attn_out), the QSA
owner's own spans (qsa_project: norms/RoPE/gate projection, qsa_kvwrite:
the K/V cache write, qsa_sparse: the sparse-attention kernel), the
remainder of the block (attn_core), the MoE block (moe) and the rest of
the layer (layer_rest: hyper connection mixing), plus the whole model
call (model). Code inside the attention block can open a span with
section_span(name) for a section in _MANUAL_SECTIONS. Each rank rewrites
<prefix>.rank<r>.json every VLLM_QWEN4_SECT_EVERY layer calls, with buckets
"<layer_type>/<prefill|small>" (prefill = at least VLLM_QWEN4_SECT_MIN_TOKENS
tokens). Steps replayed from a CUDA graph never run Python, and events
recorded during capture cannot be read back on gfx908, so captured steps
are skipped.
"""

import atexit
import contextlib
import json
import os

import torch

SECTIONS = (
    "attention",
    "attn_in",
    "attn_conv",
    "attn_indexer",
    "attn_out",
    "qsa_project",
    "qsa_kvwrite",
    "qsa_sparse",
    "attn_core",
    "moe",
    "layer_rest",
    "layer",
    "model",
)
_PREFIX = os.environ.get("VLLM_QWEN4_SECT", "")
_EVERY = max(1, int(os.environ.get("VLLM_QWEN4_SECT_EVERY", "400")))
_MIN_TOKENS = int(os.environ.get("VLLM_QWEN4_SECT_MIN_TOKENS", "1024"))
_LAYER_EVENTS = 6
# Spans opened explicitly with section_span() by the attention forward.
_MANUAL_SECTIONS = ("qsa_project", "qsa_kvwrite", "qsa_sparse")
# Attention child modules by attribute name -> section.
_CHILD_SECTIONS = {
    "in_proj_qkvz": "attn_in",
    "in_proj_ba": "attn_in",
    "qkv_proj": "attn_in",
    "conv1d": "attn_conv",
    "indexer": "attn_indexer",
    "out_proj": "attn_out",
    "o_proj": "attn_out",
}
_state = {
    "rank": None,
    "calls": 0,
    "pending": [],
    "acc": {},
    "installed": False,
    "last_kind": "prefill",
    "current": None,
}


def _acc(bucket):
    if bucket not in _state["acc"]:
        _state["acc"][bucket] = {name: [0.0, 0] for name in SECTIONS}
    return _state["acc"][bucket]


def _mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


@contextlib.contextmanager
def section_span(name):
    """Time a code span inside the current attention block as its own section."""
    entry = _state["current"] if _PREFIX else None
    if entry is None:
        yield
        return
    pre = _mark()
    yield
    entry["pairs"].append([name, pre, _mark()])


def _tokens_of(args, kwargs):
    positions = kwargs.get("positions")
    if positions is None and len(args) > 3:
        positions = args[3]
    try:
        return int(positions.shape[-1])
    except (AttributeError, IndexError, TypeError):
        return 0


def _drain():
    pending = []
    for entry in _state["pending"]:
        events = entry["events"]
        complete = 2 if entry.get("model") else _LAYER_EVENTS
        if len(events) < complete or not events[-1].query():
            pending.append(entry)
            continue
        if entry.get("model"):
            acc = _acc("model/" + entry["kind"])
            acc["model"][0] += events[0].elapsed_time(events[1]) * 1000.0
            acc["model"][1] += 1
            continue
        if not all(post.query() for _, _, post in entry["pairs"]):
            pending.append(entry)
            continue
        acc = _acc(entry["bucket"])
        attention = events[1].elapsed_time(events[2])
        moe = events[3].elapsed_time(events[4])
        layer = events[0].elapsed_time(events[5])
        spans = {"attention": attention, "moe": moe, "layer": layer}
        for section, pre, post in entry["pairs"]:
            spans[section] = spans.get(section, 0.0) + pre.elapsed_time(post)
        timed = sum(
            v
            for k, v in spans.items()
            if k in _CHILD_SECTIONS.values() or k in _MANUAL_SECTIONS
        )
        spans["attn_core"] = attention - timed
        spans["layer_rest"] = layer - attention - moe
        for name, ms in spans.items():
            acc[name][0] += ms * 1000.0
            acc[name][1] += 1
    _state["pending"] = pending


def _dump():
    if _state["rank"] is None or not _state["calls"]:
        return
    _drain()
    path = f"{_PREFIX}.rank{_state['rank']}.json"
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(
            {
                "rank": _state["rank"],
                "calls": _state["calls"],
                "min_tokens": _MIN_TOKENS,
                "us": {
                    k: {n: v[0] for n, v in a.items()} for k, a in _state["acc"].items()
                },
                "n": {
                    k: {n: v[1] for n, v in a.items()} for k, a in _state["acc"].items()
                },
            },
            f,
        )
    os.replace(tmp, path)


def _layer_hooks(layer):
    attn = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
    moe = getattr(layer, "mlp", None)
    if attn is None or moe is None:
        return False
    layer_type = "gdn" if hasattr(layer, "linear_attn") else "qsa"
    slot = {}

    def layer_pre(mod, args, kwargs):
        if torch.cuda.is_current_stream_capturing():
            slot["entry"] = None
            _state["current"] = None
            return
        kind = "prefill" if _tokens_of(args, kwargs) >= _MIN_TOKENS else "small"
        _state["last_kind"] = kind
        slot["entry"] = {
            "events": [_mark()],
            "bucket": f"{layer_type}/{kind}",
            "kind": kind,
            "pairs": [],
        }
        _state["current"] = slot["entry"]

    def sub_pre(mod, args, kwargs):
        entry = slot.get("entry")
        if entry is not None:
            entry["events"].append(_mark())

    def sub_post(mod, args, output):
        entry = slot.get("entry")
        if entry is not None:
            entry["events"].append(_mark())

    def layer_post(mod, args, output):
        entry = slot.get("entry")
        slot["entry"] = None
        _state["current"] = None
        if entry is None:
            return
        entry["events"].append(_mark())
        if len(entry["events"]) == _LAYER_EVENTS:
            _state["pending"].append(entry)
            _state["calls"] += 1
            if _state["calls"] % _EVERY == 0:
                _dump()

    layer.register_forward_pre_hook(layer_pre, with_kwargs=True)
    attn.register_forward_pre_hook(sub_pre, with_kwargs=True)
    attn.register_forward_hook(sub_post)
    moe.register_forward_pre_hook(sub_pre, with_kwargs=True)
    moe.register_forward_hook(sub_post)
    layer.register_forward_hook(layer_post)

    def child_hooks(section):
        def pre(mod, args, kwargs):
            entry = slot.get("entry")
            if entry is not None:
                entry["pairs"].append([section, _mark(), None])

        def post(mod, args, output):
            entry = slot.get("entry")
            if entry is not None:
                for pair in reversed(entry["pairs"]):
                    if pair[0] == section and pair[2] is None:
                        pair[2] = _mark()
                        break

        return pre, post

    for name, section in _CHILD_SECTIONS.items():
        child = getattr(attn, name, None)
        if isinstance(child, torch.nn.Module):
            pre, post = child_hooks(section)
            child.register_forward_pre_hook(pre, with_kwargs=True)
            child.register_forward_hook(post)
    return True


def maybe_install_section_timers(model):
    """Hook every decoder layer that has attention and MoE submodules."""
    if not _PREFIX or _state["installed"] or not torch.cuda.is_available():
        return
    from vllm.distributed import get_tensor_model_parallel_rank

    try:
        _state["rank"] = get_tensor_model_parallel_rank()
    except Exception:  # noqa: BLE001 - timing works without a rank group too
        _state["rank"] = 0
    hooked = sum(
        1
        for _, module in model.named_modules()
        if type(module).__name__.endswith("DecoderLayer") and _layer_hooks(module)
    )

    def model_pre(mod, args):
        if not torch.cuda.is_current_stream_capturing():
            _state["pending"].append(
                {"events": [_mark()], "kind": _state["last_kind"], "model": True}
            )

    def model_post(mod, args, output):
        for entry in reversed(_state["pending"]):
            if entry.get("model") and len(entry["events"]) == 1:
                entry["events"].append(_mark())
                break

    model.register_forward_pre_hook(model_pre)
    model.register_forward_hook(model_post)
    _state["installed"] = True
    atexit.register(_dump)
    print(
        f"section timers: rank {_state['rank']} hooked {hooked} decoder layers of "
        f"{type(model).__name__} -> {_PREFIX}",
        flush=True,
    )
