#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Mine ksdraft training signals at full serving depth (up to 1,048,576).

Boots the deployed W4A8/int8-KV target offline (TP4, eager) with the
KSDraftMinerMixin injected into the workers, prefills each corpus pack as ONE
request (the engine's own chunk-carry computes every position's KV with the
true prefix), and assembles a ksdraft store-v2 directory:

    <out>/k_codes.bin  int8   (rows, taps, kv_dim)      kv_dim = n_kv_heads * 128
    <out>/k_scales.bin fp16   (rows, taps, n_kv_heads)   one g128 scale per head
    <out>/v_codes.bin, v_scales.bin
    <out>/boundaries.pt, meta.json

Taps, KV geometry and mining depth come from a target adapter
(vllm/v1/worker/gpu/spec_decode/ksdraft/targets.py): --adapter inkling-2-mini
(default) or flint-1-1, or a JSON file with the same fields. --dtype bfloat16
mines from the unquantized BF16 checkpoint (the PTQR teacher) while the KV
seam stays the serving int8_block_g128 grid.

Usage:
  PYTHONPATH=$PWD:$PWD/../int8-aiter .venv/bin/python \
    scripts/mine_ksdraft_deep.py --corpus ../ksdraft/runs/inkling_corpus/million \
    --out ../ksdraft/runs/inkling_signals_million --packs 5 --mnbt 8192
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOPK = 32
PACK = 1_048_576


def _env_defaults():
    os.environ.setdefault("ROCM_PATH", "/opt/rocm")
    os.environ.setdefault("HIP_PATH", "/opt/rocm")
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx908")
    os.environ.setdefault("GPU_ARCHS", "gfx908")
    os.environ.setdefault("VLLM_TARGET_DEVICE", "rocm")
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    os.environ.setdefault("VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION", "1")
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if "/opt/rocm/lib" not in ld:
        os.environ["LD_LIBRARY_PATH"] = f"/opt/rocm/lib:{ld}"


def build_llm(args):
    from vllm import LLM

    return LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype=args.dtype,
        kv_cache_dtype="int8_block_g128",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.mnbt,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=True,
        # Prefix caching must be off: a cache hit skips recomputing the
        # request's leading blocks, so their rows are never captured and every
        # later row shifts (packs after the first were misaligned until this
        # was found, 2026-12-03).
        enable_prefix_caching=False,
        worker_extension_cls=(
            "vllm.v1.worker.gpu.spec_decode.ksdraft.miner.KSDraftMinerMixin"
        ),
        disable_log_stats=True,
    )


def join_pack(pack_dir: Path, out_root: Path, rows: int, world: int,
              adapter: dict, meta_src: dict, doc_starts=None,
              fresh_context: bool = False, doc_gen=None,
              pack_tokens=None, min_align: float = 0.1) -> None:
    """Assemble one pack's rank shards into the store layout.

    Every tap of one rank holds ``heads_total // world`` KV head shards of
    ``head_size`` int8 codes plus ``groups`` fp16 scales per token.
    ``doc_starts``: document starts inside the pack (corpus offsets relative
    to the pack); written as the store's boundaries so training windows stay
    inside a document. ``fresh_context``: every document was its own request
    (no text before it in the context), recorded as margin 0 per boundary in
    ``boundary_margins.pt`` so windows may start at the document start.
    """
    taps = [tuple(t) for t in adapter["kv_taps"]]
    heads_total = adapter["n_kv_heads"]
    head_size = adapter["kv_head_size"]
    groups = adapter["kv_head_size"] // adapter["kv_group"]
    kv_dim = adapter["kv_dim"]
    vocab_shard = adapter["vocab_size"] // world
    out_root.mkdir(parents=True, exist_ok=True)

    def openw(name):
        return open(out_root / name, "wb")

    kc_all, ks_all, vc_all, vs_all = [], [], [], []
    for tap in taps:
        # rank files: tap{li}_{pi}_rank{r}_{kc,ks,vc,vs}.bin
        heads = heads_total // world
        row_bytes = {"kc": heads * head_size, "vc": heads * head_size,
                     "ks": heads * groups * 2, "vs": heads * groups * 2}
        shard = {}
        for r in range(world):
            base = pack_dir / f"tap{tap[0]}_{tap[1]}_rank{r}"
            shard[r] = {}
            for st in ("kc", "ks", "vc", "vs"):
                path = str(base) + f"_{st}.bin"
                want = rows * row_bytes[st]
                have = os.path.getsize(path)
                if have < want:
                    raise RuntimeError(
                        f"{path}: {have} bytes < expected {want}")
                if have > want:
                    # the engine can re-forward trailing chunks; capture is
                    # append-only in token order, so extras are a tail
                    # duplication to truncate, never a positional shift
                    with open(path, "r+b") as fh:
                        fh.truncate(want)
                shard[r][st] = np.fromfile(
                    path,
                    dtype=np.int8 if st in ("kc", "vc") else np.float16)
        n = rows
        kc = np.concatenate(
            [shard[r]["kc"].reshape(n, heads, head_size) for r in range(world)],
            axis=1).reshape(n, kv_dim)
        vc = np.concatenate(
            [shard[r]["vc"].reshape(n, heads, head_size) for r in range(world)],
            axis=1).reshape(n, kv_dim)
        ks = np.concatenate(
            [shard[r]["ks"].reshape(n, heads, groups) for r in range(world)],
            axis=1)                           # (n, heads_total, groups)
        vs = np.concatenate(
            [shard[r]["vs"].reshape(n, heads, groups) for r in range(world)],
            axis=1)
        kc_all.append(kc)
        vc_all.append(vc)
        ks_all.append(ks.astype(np.float16))
        vs_all.append(vs.astype(np.float16))
    # store v2 is row-major: (rows, taps, dim) with all taps per row
    kc = np.stack(kc_all, axis=1).reshape(rows, len(taps), kv_dim)
    vc = np.stack(vc_all, axis=1).reshape(rows, len(taps), kv_dim)
    ks = np.stack(ks_all, axis=1).reshape(rows, len(taps), heads_total * groups)
    vs = np.stack(vs_all, axis=1).reshape(rows, len(taps), heads_total * groups)
    for name, arr in (("k_codes.bin", kc), ("k_scales.bin", ks),
                      ("v_codes.bin", vc), ("v_scales.bin", vs)):
        with open(out_root / name, "wb") as f:
            f.write(arr.tobytes())

    # ---- global top-32: merge per-rank candidates, exact probs via LSE sum
    ids_r, val_r, lse = [], [], None
    for r in range(world):
        base = pack_dir / f"topk_rank{r}"
        ids_path = str(base) + "_ids.bin"
        val_path = str(base) + "_vals.bin"
        lse_path = str(base) + "_lse.bin"
        for path, want in ((ids_path, rows * TOPK * 4),
                           (val_path, rows * TOPK * 4),
                           (lse_path, rows * 4)):
            have = os.path.getsize(path)
            if have < want:
                raise RuntimeError(f"{path}: {have} < {want}")
            if have > want:
                with open(path, "r+b") as fh:
                    fh.truncate(want)
        # The LM head hook sees this rank's vocab shard; make the ids global.
        ids_r.append(
            np.fromfile(ids_path, dtype=np.int32).reshape(-1, TOPK)
            + np.int32(r * vocab_shard)
        )
        val_r.append(np.fromfile(val_path, dtype=np.float32)
                     .reshape(-1, TOPK))
        lse_r = np.fromfile(lse_path, dtype=np.float32)
        # full-vocab logsumexp = log(sum_r exp(lse_r))
        lse = lse_r if lse is None else np.logaddexp(lse, lse_r)
    assert all(len(x) == rows for x in ids_r), [len(x) for x in ids_r]
    ids = np.concatenate(ids_r, axis=1)                  # (rows, world*32)
    vals = np.concatenate(val_r, axis=1)
    order = np.argsort(-vals, axis=1)[:, :TOPK]
    top_ids = np.take_along_axis(ids, order, axis=1).astype(np.int32)
    top_lg = np.take_along_axis(vals, order, axis=1)
    probs = np.exp(top_lg - lse[:, None]).astype(np.float16)
    # Alignment gate: row p must hold the teacher's distribution for token
    # p+1. A misaligned pack (duplicated or missing rows) collapses this to
    # chance; it must never enter a store silently.
    if pack_tokens is not None and rows >= 4096:
        t = torch.as_tensor(list(pack_tokens[:rows + 1])).long()
        n_cmp = min(rows, t.numel() - 1)      # the final pack has no token after its last
        align = float((torch.from_numpy(top_ids[:n_cmp, 0].astype(np.int64)) == t[1:1 + n_cmp]).float().mean())
        if align < min_align:
            raise RuntimeError(
                f"{pack_dir}: top-1 == token(p+1) on only {align:.3f} of rows "
                f"(< {min_align}); rows are misaligned, refusing to write the store")
        meta_src = {**meta_src, "align_top1": round(align, 4)}
    torch.save(torch.from_numpy(top_ids.astype(np.int64)),
               out_root / "topk_ids.pt")
    torch.save(torch.from_numpy(probs), out_root / "topk_probs.pt")
    bounds = sorted({0, *map(int, doc_starts or [])})
    bounds = [b for b in bounds if 0 <= b < rows]
    torch.save(torch.tensor(bounds, dtype=torch.long),
               out_root / "boundaries.pt")
    if doc_gen is not None:
        # generated-region start per boundary (doc-local; -1 = none)
        gm = {int(k): int(v) for k, v in zip(doc_starts or [], doc_gen)}
        torch.save(torch.tensor([gm.get(b, -1) for b in bounds], dtype=torch.long),
                   out_root / "gen_starts.pt")
    if fresh_context:
        torch.save(torch.zeros(len(bounds), dtype=torch.long),
                   out_root / "boundary_margins.pt")
    (out_root / "meta.json").write_text(json.dumps({
        "source": meta_src.get("source"), "corpus": meta_src.get("corpus"),
        "tokens": int(rows), "taps": [t[0] for t in taps], "topk": TOPK,
        "format": "ksdraft-kv-int8-v2",
        "kv_grid": "int8_block_g128 codes+scales, exactly as cached by the "
                   "served target (Inkling: post short-conv, K clip, V RMSNorm)",
        "codes_dtype": "int8", "scales_dtype": "fp16",
        "group": adapter["kv_group"], "kv_dim": kv_dim,
        "vocab_size": adapter["vocab_size"],
        "n_kv_heads": heads_total, "kv_head_size": head_size,
        "target": adapter.get("name"), "architecture": adapter.get("architecture"),
        "teacher": meta_src.get("teacher"),
        "align_top1": meta_src.get("align_top1"),
        "depth": "engine prefill at full pack length",
    }, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser(
        "~/models/Inkling-2-Mini-PTQR-W4A8-G128"))
    ap.add_argument("--adapter", default="inkling-2-mini",
                    help="target adapter: a known name (inkling-2-mini, "
                         "flint-1-1) or a JSON file with the adapter fields")
    ap.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16"],
                    help="target dtype; bfloat16 serves the unquantized BF16 "
                         "checkpoint as the teacher (PTQR's target)")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--packs", type=int, default=5)
    ap.add_argument("--start-pack", type=int, default=0)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--mnbt", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="default: the adapter's documented context")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--pack-len", type=int, default=0,
                    help="default: the mining depth (max_model_len - 1)")
    ap.add_argument("--join-only", action="store_true", default=False,
                    help="assemble stores from existing raw captures (no engine)")
    ap.add_argument("--min-align", type=float, default=0.1,
                    help="refuse a pack whose teacher top-1 matches corpus "
                         "token p+1 on fewer than this fraction of rows")
    ap.add_argument("--per-doc-requests", action="store_true", default=False,
                    help="submit every document in a pack as its own request "
                         "(fresh context), rows in document order")
    args = ap.parse_args()
    _env_defaults()
    from vllm.v1.worker.gpu.spec_decode.ksdraft.targets import load_adapter
    adapter = load_adapter(args.adapter).to_dict()
    if not args.max_model_len:
        args.max_model_len = int(adapter["max_model_len"])
    args.pack_len = args.pack_len or min(PACK, args.max_model_len - 1)

    corpus = Path(args.corpus)
    tokens = torch.load(corpus / "tokens.pt", weights_only=True).long()
    meta_src = json.loads((corpus / "meta.json").read_text())

    if not args.join_only:
        llm = build_llm(args)
    from vllm import SamplingParams

    out = Path(args.out)
    packs_root = out / "_packs"
    packs_root.mkdir(parents=True, exist_ok=True)
    # prompt + 1 sampled token must fit max_model_len; the engine caps the
    # deployment at the model card's 1,048,576, so each pack mines that-1 rows
    pack_rows = min(args.pack_len, args.max_model_len - 1)
    # the corpus may carry pack extents aligned to document starts
    extents = None
    ppath = corpus / "packs.pt"
    if ppath.exists():
        extents = torch.load(ppath, weights_only=True).long().tolist()
    n_packs = min(len(extents), args.packs) if extents else args.packs
    total = min(tokens.numel(), args.packs * pack_rows)
    for i in range(args.start_pack, n_packs):
        if extents:
            lo, hi = (int(extents[i][0]), int(extents[i][1])) if i < len(extents) else (None, None)
            if lo is None or hi - lo < 1024:
                break
            if hi - lo > args.max_model_len - 1:
                raise SystemExit(f"pack {i} ({hi - lo} tokens) exceeds max_model_len-1; "
                                 f"rebuild the corpus with --pack-tokens <= {args.max_model_len - 1}")
        else:
            lo = i * pack_rows
            hi = min(lo + pack_rows, total)
            if hi - lo < 1024:
                break
        rows = hi - lo
        pack_dir = packs_root / f"pack{i}"
        pack_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if args.join_only:
            if not (pack_dir / "topk_rank0_ids.bin").exists():
                continue
            info = "join-only"
        else:
            info = llm.collective_rpc("ksdraft_miner_setup",
                                      args=(str(pack_dir), adapter["kv_taps"],
                                            adapter))
        doc_bounds = None
        doc_gen = None
        bpath = corpus / "boundaries.pt"
        if bpath.exists():
            cb = torch.load(bpath, weights_only=True).long()
            gpath = corpus / "gen_starts.pt"
            cg = (torch.load(gpath, weights_only=True).long() if gpath.exists()
                  else torch.full_like(cb, -1))
            sel = (cb > lo) & (cb < hi)
            doc_bounds = (cb[sel] - lo).tolist()
            # the pack's first doc: its gen start if the doc began at the pack start
            first = int(torch.searchsorted(cb, torch.tensor([lo]), right=True) - 1)
            g0 = int(cg[first]) - lo if 0 <= first < cb.numel() and int(cg[first]) >= 0 else -1
            doc_gen = [g0] + [int(g) - lo for g in cg[sel]]
        if args.per_doc_requests and doc_bounds:
            # one fresh-context request per document, submitted in order;
            # max_num_seqs=1 keeps the rows contiguous and positional
            pieces = []
            cuts = [0, *doc_bounds, rows]
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b > a:
                    pieces.append(tokens[lo + a:lo + b].tolist())
        else:
            pieces = [tokens[lo:hi].tolist()]
        sp = SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0,
                            top_k=-1, prompt_logprobs=1,
                            ignore_eos=True, detokenize=False)
        if not args.join_only:
            llm.generate([{"prompt_token_ids": piece} for piece in pieces],
                         sp, use_tqdm=False)
            llm.collective_rpc("ksdraft_miner_finish")
        print(f"pack {i}: mined {rows:,} rows in {time.time() - t0:.0f}s "
              f"({info})", flush=True)
        join_pack(pack_dir, out / f"pack{i}", rows, args.tp, adapter,
                  {"source": meta_src.get("source"), "corpus": str(corpus),
                   "teacher": {"model": args.model, "dtype": args.dtype}},
                  doc_starts=doc_bounds, doc_gen=doc_gen,
                  fresh_context=bool(args.per_doc_requests and doc_bounds),
                  pack_tokens=tokens[lo:hi + 1].tolist(),
                  min_align=args.min_align)
        print(f"pack {i}: store written to {out / f'pack{i}'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
