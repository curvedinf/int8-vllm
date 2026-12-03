# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-target adapters for ksdraft: where the tapped KV lives and its geometry.

A ksdraft drafter reuses the target's int8_block_g128 KV cache for a few
tap layers. Which layers, how wide the cached K/V is, and where the cache
tensor lives in the target module tree depend on the target architecture,
so both the signal miner and the serving speculator resolve taps through
this module instead of hardcoding one target.

The adapter also travels in the ksdraft export (``config.json`` under
``config.taps``), so a serving speculator needs nothing but the export.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

INKLING_ARCH = "inkling2_loop"
FLINT_ARCH = "flint"
# HF ``model_type`` -> hook strategy.
ARCHITECTURES = {INKLING_ARCH: INKLING_ARCH, "flint": FLINT_ARCH}


@dataclass(frozen=True)
class TargetAdapter:
    name: str
    architecture: str
    hidden_size: int
    vocab_size: int
    kv_dim: int
    n_kv_heads: int
    max_model_len: int
    kv_taps: tuple[tuple[int, int], ...]
    kv_head_size: int = 128
    kv_group: int = 128
    kv_cache_dtype: str = "int8_block_g128"

    @property
    def scale_groups(self) -> int:
        return self.kv_head_size // self.kv_group

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TargetAdapter:
        d = dict(d)
        d["kv_taps"] = tuple(tuple(t) for t in d.get("kv_taps", ()))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kv_taps"] = [list(t) for t in self.kv_taps]
        return d

    def validate_against(self, model: Any) -> None:
        """Fail fast when the adapter does not describe the loaded target."""
        config = getattr(model, "config", None)
        if config is None:
            return
        for field_name, expected in (
            ("hidden_size", self.hidden_size),
            ("vocab_size", self.vocab_size),
        ):
            actual = getattr(config, field_name, None)
            if actual is not None and actual != expected:
                raise ValueError(
                    f"TargetAdapter {self.name}: {field_name} {expected} does not "
                    f"match the target's {actual}"
                )
        text = getattr(config, "text_config", None)
        if text is not None and getattr(text, "hidden_size", None) not in (
            None,
            self.hidden_size,
        ):
            raise ValueError(
                f"TargetAdapter {self.name}: hidden_size {self.hidden_size} does "
                f"not match the target's {text.hidden_size}"
            )


INKLING_2_MINI = TargetAdapter(
    name="inkling-2-mini",
    architecture=INKLING_ARCH,
    hidden_size=2304,
    vocab_size=201024,
    kv_dim=1024,
    n_kv_heads=8,
    max_model_len=1_048_576,
    # prelude tap, two final-pass loop taps, coda tap
    kv_taps=((4, 0), (10, 2), (16, 2), (22, 0)),
)

FLINT_1_1 = TargetAdapter(
    name="flint-1-1",
    architecture=FLINT_ARCH,
    hidden_size=2048,
    vocab_size=150144,
    kv_dim=512,
    n_kv_heads=4,
    max_model_len=262_144,
    # global-attention layers (full-context KV); Flint has no loop, pass 0
    kv_taps=((5, 0), (17, 0), (29, 0), (41, 0)),
)

ADAPTERS: dict[str, TargetAdapter] = {
    INKLING_2_MINI.name: INKLING_2_MINI,
    FLINT_1_1.name: FLINT_1_1,
}


def load_adapter(name_or_path: str | Path | dict[str, Any]) -> TargetAdapter:
    """Resolve an adapter by name, from a JSON file, or from a dict."""
    if isinstance(name_or_path, TargetAdapter):
        return name_or_path
    if isinstance(name_or_path, dict):
        return TargetAdapter.from_dict(name_or_path)
    text = str(name_or_path)
    if text in ADAPTERS:
        return ADAPTERS[text]
    path = Path(text).expanduser()
    if path.is_file():
        return TargetAdapter.from_dict(json.loads(path.read_text()))
    raise ValueError(
        f"Unknown ksdraft target adapter {text!r}; known: {sorted(ADAPTERS)}"
    )


def architecture_of(model: Any) -> str:
    """Hook strategy for a loaded target model."""
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    arch = ARCHITECTURES.get(str(model_type))
    if arch is None:
        raise ValueError(
            f"No ksdraft target adapter for model_type {model_type!r} "
            f"({type(model).__name__}); known: {sorted(ARCHITECTURES)}"
        )
    return arch


def tap_attention(model: Any, layer_idx: int, pass_idx: int = 0) -> Any:
    """The attention module whose cache holds the tapped layer's K/V."""
    arch = architecture_of(model)
    layers = getattr(model, "model", model).layers
    if not 0 <= layer_idx < len(layers):
        raise ValueError(
            f"Tap layer {layer_idx} outside the target's {len(layers)} layers"
        )
    if arch == INKLING_ARCH:
        return layers[layer_idx].attn
    return layers[layer_idx].self_attn.attn


def tap_cache(model: Any, layer_idx: int, pass_idx: int = 0) -> tuple[Any, int, str]:
    """``(kv_cache tensor, head_dim, layer_name)`` for one tap.

    The cache is the int8_block_g128 tensor the backend allocated for the
    layer, with per-head content ``head_dim`` int8 codes followed by one
    fp16 scale per ``kv_group`` dimensions in each of the K and V halves.
    The axis order differs by backend: ``(blocks, kv_heads, block_size,
    content)`` (Inkling) or ``(blocks, block_size, kv_heads, content)``
    (the generic AITER unified cache); callers normalize with
    ``normalize_cache``.
    """
    attn = tap_attention(model, layer_idx, pass_idx)
    if architecture_of(model) == INKLING_ARCH:
        cache = attn.caches[pass_idx]
        return cache.kv_cache, attn.head_dim, cache.prefix
    kv_cache = attn.kv_cache
    tensor = kv_cache[0] if isinstance(kv_cache, (list, tuple)) else kv_cache
    # The generic Attention layer names the per-head width ``head_size``.
    return tensor, getattr(attn, "head_dim", None) or attn.head_size, attn.layer_name


def cache_groups(kv_cache: torch.Tensor, head_size: int) -> int:
    """fp16 group scales per half of an int8_block cache.

    Each half holds ``head_size`` int8 codes, then one fp16 scale per
    group, then alignment padding to 16 bytes; with one scale (g128 over a
    128-wide head) the half is 144 bytes, so the group count is read off
    the content width rather than assumed.
    """
    half = kv_cache.shape[-1] // 2
    if half < head_size + 2:
        raise ValueError(f"KV cache half {half} B holds no scale for {head_size} B")
    return max(1, (half - head_size) // 2)


def normalize_cache(kv_cache: torch.Tensor, n_kv_heads: int) -> torch.Tensor:
    """Return the cache as ``(blocks, kv_heads_per_rank, block_size, content)``.

    Backends disagree on whether heads or block slots come first; the
    per-rank KV head count identifies the axis unambiguously (block sizes
    are >= 16, per-rank head counts <= 8).
    """
    if kv_cache.dim() != 4:
        raise ValueError(f"Unexpected KV cache shape {tuple(kv_cache.shape)}")
    if kv_cache.shape[1] == n_kv_heads:
        return kv_cache
    if kv_cache.shape[2] == n_kv_heads:
        return kv_cache.transpose(1, 2)
    raise ValueError(
        f"KV cache shape {tuple(kv_cache.shape)} has no axis of {n_kv_heads} KV heads"
    )


def iter_taps(adapter: TargetAdapter):
    yield from adapter.kv_taps
