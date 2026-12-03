# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deep-context signal miner: worker-side mixin (worker_extension_cls).

The hooks must live inside each TP worker, where the target model runs. Per
prefill chunk this streams, per rank:
- the tapped layers' K/V as written into the int8_block_g128 cache (post
  short-conv, K clip and V RMSNorm on Inkling; codes int8 + fp16 group
  scales), head shards, concatenated offline;
- per-rank top-32 logits from the LM head (the prompt-logprobs path computes
  logits for every prompt row in 1024-row chunks), merged offline into the
  global top-32 by logit value, probs = softmax over the merged candidates.
No collectives run inside hooks: each rank writes its shard, and the joiner
(scripts/mine_ksdraft_deep.py) assembles the v2 store.
The LM head sees (num_tokens, hidden) chunks; chunks of one row are decode
steps or short prompts and are skipped. Pack mining uses full-length prompts.

Taps and cache geometry come from a TargetAdapter (targets.py): the tap
layers, loop passes, KV head count and head size are the target's, not the
miner's. The default is Inkling-2-Mini, the first served target.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .targets import (
    FLINT_1_1,
    FLINT_ARCH,
    INKLING_2_MINI,
    INKLING_ARCH,
    TargetAdapter,
    architecture_of,
    normalize_cache,
    tap_attention,
    tap_cache,
)

DEFAULT_ADAPTERS = {INKLING_ARCH: INKLING_2_MINI, FLINT_ARCH: FLINT_1_1}

# Default taps (Inkling-2-Mini); overridden by the adapter the miner passes.
TAPS: tuple[tuple[int, int], ...] = INKLING_2_MINI.kv_taps
TOPK = 32


def gather_cache_kv(cache_kv: torch.Tensor, slots: torch.Tensor,
                    head_dim: int, n_kv_heads: int | None = None,
                    groups: int = 1) -> tuple[torch.Tensor, ...]:
    """Read cache-resident K/V rows for ``slots`` (padding rows zeroed).

    ``cache_kv`` is the worker's int8_block_g128 cache in either backend
    axis order (see targets.normalize_cache); per head, each half holds the
    head_dim int8 codes followed by ``groups`` fp16 group scales. Returns
    (kc, ks, vc, vs): codes (T, heads, head_dim) int8 and scales (T, heads,
    groups) fp16, i.e. the exact bytes the deployed drafter reads.
    """
    if n_kv_heads is not None:
        cache_kv = normalize_cache(cache_kv, n_kv_heads)
    key, value = cache_kv.chunk(2, dim=-1)
    block_size = key.shape[2]
    valid = slots >= 0
    s = slots.clamp(min=0).long()
    blk = torch.div(s, block_size, rounding_mode="floor")
    pos = s - blk * block_size
    k = key[blk, :, pos].contiguous()
    v = value[blk, :, pos].contiguous()
    kc, vc = k[..., :head_dim], v[..., :head_dim]
    scale_bytes = 2 * groups
    ks = k[..., head_dim:head_dim + scale_bytes].contiguous().view(
        torch.float16).reshape(*k.shape[:-1], groups)
    vs = v[..., head_dim:head_dim + scale_bytes].contiguous().view(
        torch.float16).reshape(*v.shape[:-1], groups)
    if not bool(valid.all()):
        kc, vc, ks, vs = (t.clone() for t in (kc, vc, ks, vs))
        kc[~valid] = 0
        vc[~valid] = 0
        ks[~valid] = 0
        vs[~valid] = 0
    return kc, ks, vc, vs


class KSDraftMinerMixin:
    def ksdraft_miner_setup(self, out_dir: str, taps=None,
                            adapter: str | dict | None = None) -> dict:
        from vllm.distributed.parallel_state import get_tp_group

        from .targets import load_adapter

        model = self.model_runner.model
        adapter_obj: TargetAdapter = (
            load_adapter(adapter) if adapter is not None
            else DEFAULT_ADAPTERS[architecture_of(model)]
        )
        adapter_obj.validate_against(model)
        taps = tuple(tuple(t) for t in (taps or adapter_obj.kv_taps))
        self._kdm = {
            "adapter": adapter_obj,
            "taps": taps,
            "dir": Path(out_dir),
            "files": {},
            "rank": get_tp_group().rank_in_group,
            "world": get_tp_group().world_size,
        }
        self._kdm["dir"].mkdir(parents=True, exist_ok=True)
        if getattr(self, "_kdm_hooked", False):
            # The hooks are installed once per worker and read self._kdm for
            # the current pack; re-wrapping would capture every chunk once
            # more per pack (pack N captured N+1 times before this guard).
            return {"rank": self._kdm["rank"], "world": self._kdm["world"],
                    "taps": self._kdm["taps"]}
        self._kdm_hooked = True
        arch = architecture_of(model)
        for li, pi in taps:
            if arch == INKLING_ARCH:
                self._hook_inkling(tap_attention(model, li, pi), li, pi)
            else:
                # Flint drives the attention backend directly (the generic
                # Attention.forward is never called), so hook the module
                # that owns the step: the FlintAttention block itself.
                self._hook_generic(
                    getattr(model, "model", model).layers[li].self_attn, li, pi)

        # The logits processor calls lm_head.quant_method.apply directly (it
        # does not go through the module __call__), so wrap the quant method:
        # it returns this rank's raw vocab-shard logits.
        import types

        head = model.lm_head
        qm = head.quant_method
        orig_apply = qm.apply

        def apply_wrap(_mod, *a, **kw):
            out = orig_apply(_mod, *a, **kw)
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(tensor):
                self._kdm_capture_logits(tensor)
            return out

        qm.apply = types.MethodType(lambda _self, mod, *a, **kw:
                                    apply_wrap(mod, *a, **kw), qm)
        return {"rank": self._kdm["rank"], "world": self._kdm["world"],
                "taps": self._kdm["taps"]}

    # ----- streaming captures -----

    def _kdm_open(self, key: str, stems: tuple[str, ...]) -> dict:
        ent = self._kdm["files"].get(key)
        if ent is None:
            base = self._kdm["dir"] / (
                f"tap{key[0]}_{key[1]}_rank{self._kdm['rank']}"
                if isinstance(key, tuple) else f"{key}_rank{self._kdm['rank']}")
            ent = {s: open(str(base) + f"_{s}.bin", "wb") for s in stems}
            self._kdm["files"][key] = ent
        return ent

    def _hook_inkling(self, attn, li: int, pi: int) -> None:
        """Inkling2: the layer's own attention op writes the int8 cache per
        loop pass; capture after the pass we tap."""
        orig = attn._attention

        def wrap(*args, _orig=orig, _li=li, _pi=pi, **kw):
            # (positions, q, r, gate, sinks, k, v, kd, vd, tau, out, pass_idx)
            pass_idx = args[11] if len(args) > 11 else kw.get("pass_idx")
            out = _orig(*args, **kw)
            if pass_idx == _pi:
                # After the prologue: the cache holds the short-convolved,
                # K-clipped, V-normalized int8 K/V the drafter reads.
                self._kdm_capture_kv(_li, _pi)
            return out

        attn._attention = wrap

    def _hook_generic(self, attn, li: int, pi: int) -> None:
        """Flint: capture after the attention block's forward wrote this
        step's K/V slots (the block is a plain nn.Module, so an instance
        ``forward`` shadows the class method under ``__call__``)."""
        orig = attn.forward

        def wrap(*args, _orig=orig, _li=li, _pi=pi, **kw):
            out = _orig(*args, **kw)
            self._kdm_capture_kv(_li, _pi)
            return out

        attn.forward = wrap

    def _kdm_capture_kv(self, li: int, pi: int) -> None:
        """Stream the cache-resident K/V the deployed drafter will read."""
        from vllm.forward_context import get_forward_context

        if getattr(self, "_kdm", None) is None:
            return  # between packs (hooks stay installed for the worker's life)
        model = self.model_runner.model
        adapter: TargetAdapter = self._kdm["adapter"]
        cache_kv, head_dim, layer_name = tap_cache(model, li, pi)
        ctx = get_forward_context()
        slot_mapping = ctx.slot_mapping
        if isinstance(slot_mapping, dict):
            slots = slot_mapping[layer_name]
        else:
            md = ctx.attn_metadata
            per_layer = isinstance(md, dict)
            slots = md[layer_name].slot_mapping if per_layer else slot_mapping
        # Each rank caches its shard of the target's KV heads.
        heads_per_rank = adapter.n_kv_heads // self._kdm["world"]
        kc, ks, vc, vs = gather_cache_kv(
            cache_kv, slots, head_dim, heads_per_rank, adapter.scale_groups)
        ent = self._kdm_open((li, pi), ("kc", "ks", "vc", "vs"))
        for stem, t, dt in (("kc", kc, torch.int8), ("ks", ks, torch.float16),
                            ("vc", vc, torch.int8), ("vs", vs, torch.float16)):
            host = t.to("cpu", non_blocking=False).contiguous().to(dt)
            ent[stem].write(host.numpy().tobytes())

    def _kdm_capture_logits(self, logits: torch.Tensor) -> None:
        if logits.shape[0] <= 1 or getattr(self, "_kdm", None) is None:
            return  # decode rows / short prompts are not pack rows
        lg = logits.detach().float()
        vals, ids = torch.topk(lg, TOPK, dim=-1)
        lse = torch.logsumexp(lg, dim=-1, keepdim=True).squeeze(-1)
        ent = self._kdm_open("topk", ("ids", "vals", "lse"))
        ent["ids"].write(ids.to(torch.int32).cpu().numpy().tobytes())
        ent["vals"].write(vals.cpu().numpy().tobytes())
        ent["lse"].write(lse.cpu().numpy().tobytes())

    def ksdraft_miner_finish(self) -> dict:
        out = {}
        for key, ent in self._kdm["files"].items():
            for f in ent.values():
                f.flush()
                f.close()
            out[str(key)] = {s: str(ent[s].name) for s in ent}
        self._kdm = None
        return {"rank": None, "files": out}
