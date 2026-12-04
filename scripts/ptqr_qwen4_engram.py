# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train Qwen4's rowwise INT8 Engram against its BF16 lexical injection."""

import argparse
import fcntl
import hashlib
import json
import math
from contextlib import suppress
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from scripts.qwen4_teacher import INDEX, SOURCE_ID, SOURCE_REVISION, load_teacher


def row_grid(w):
    """Original weight-only INT8 control, including the serialized FP16 scale."""
    scale = (w.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    q = (w / scale).round().clamp(-127, 127)
    scale = (
        ((w * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min(1))
        .clamp_min(2**-24)
        .half()
        .float()
    )
    return (w / scale).round().clamp(-127, 127), scale


def fit_rows(w, metric, steps):
    """Discrete descent for each lookup row under a calibrated PLE Jacobian."""
    q0, s0 = row_grid(w)
    q = q0.clone()
    residual = (w / s0 - q) @ metric
    diagonal = metric.diagonal()
    for _ in range(steps):
        delta = (q + (residual / diagonal).round()).clamp(-127, 127) - q
        improvement = delta * (2 * residual - delta * diagonal)
        gain, col = improvement.max(-1, keepdim=True)
        move = torch.where(gain > 0, delta.gather(1, col), 0)
        q.scatter_add_(1, col, move)
        residual -= move * metric[col[:, 0]]
    qh = q @ metric
    s = (
        (
            (qh * w).sum(-1, keepdim=True)
            / (qh * q).sum(-1, keepdim=True).clamp_min(1e-12)
        )
        .clamp_min(2**-24)
        .half()
        .float()
    )
    d0, d = w - q0 * s0, w - q * s
    better = ((d @ metric) * d).sum(-1, keepdim=True) < ((d0 @ metric) * d0).sum(
        -1, keepdim=True
    )
    return torch.where(better, q, q0), torch.where(better, s, s0)


def pack(q, s):
    return torch.cat(
        (q.to(torch.int8).view(torch.uint8), s.half().contiguous().view(torch.uint8)),
        -1,
    )


def unpack(rows):
    return rows[:, :-2].view(torch.int8).float(), rows[:, -2:].contiguous().view(
        torch.float16
    ).float()


def fit_by_head(w, heads, metrics, steps):
    result = torch.empty(len(w), w.shape[-1] + 2, dtype=torch.uint8, device=w.device)
    for h in heads.unique().tolist():
        subset = torch.where(heads == h)[0]
        result[subset] = pack(*fit_rows(w[subset], metrics[h], steps))
    return result


class _PrefixComplete(Exception):
    pass


@torch.no_grad()
def capture(model, ple, text, tokenizer, limit):
    ids = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=limit,
        return_tensors="pt",
    ).input_ids.cuda()
    record = {}

    def lookup(module, args, output):
        record["ids"] = args[0][0].detach().cpu()
        record["rows"] = output[0].detach().cpu()

    def stop(module, args, output):
        record["hidden"] = args[0].detach().cpu()
        record["native"] = output.detach().cpu()
        raise _PrefixComplete

    with (
        ple.ple_embedding.ngram_embedding.register_forward_hook(lookup),
        ple.register_forward_hook(stop),
        suppress(_PrefixComplete),
    ):
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    if set(record) != {"ids", "rows", "hidden", "native"}:
        raise ValueError("Incomplete native Engram capture")
    return record


def replay(ple, hidden, embeddings):
    """Replay the PLE projections, gates and dilated convolution with autograd."""
    h, streams = ple.hidden_size, ple.hc_count
    key = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, (streams, h))
    value = ple.value_proj(embeddings)
    query = ple.norm_query(hidden).unflatten(-1, (streams, h))
    score = (key * query).sum(-1, keepdim=True) / math.sqrt(h)
    gate = torch.sigmoid(score.abs().clamp_min(1e-6).sqrt() * score.sign())
    gated = (gate * value.unsqueeze(-2)).flatten(-2)
    normalized = ple.norm_conv(gated)
    weight = ple.conv1d.weight[:, 0].float()
    dilation = ple.conv1d.dilation[0]
    left = (weight.shape[1] - 1) * dilation
    padded = F.pad(normalized.float(), (0, 0, left, 0))
    convolved = sum(
        padded[:, i * dilation : i * dilation + gated.shape[1]] * weight[:, i]
        for i in range(weight.shape[1])
    )
    if ple.conv1d.bias is not None:
        convolved = convolved + ple.conv1d.bias
    return gated + F.silu(convolved).to(gated.dtype)


def relative_mse(pred, target):
    return (
        pred.float() - target.float()
    ).square().mean() / target.float().square().mean().clamp_min(1e-12)


def estimate_metric(ple, train, heads, width, options):
    gram = torch.zeros((heads, width, width), device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(options.seed)
    for doc in train:
        rows = doc["rows"].cuda().float().unsqueeze(0).flatten(-2).requires_grad_()
        output = replay(ple, doc["hidden"].cuda().float(), rows)
        for i in range(options.probes):
            direction = (
                torch.empty_like(output).bernoulli_(0.5, generator=gen).mul_(2).sub_(1)
            )
            (gradient,) = torch.autograd.grad(
                output, rows, direction, retain_graph=i + 1 < options.probes
            )
            g = gradient.reshape(-1, heads, width).transpose(0, 1)
            gram += g.transpose(1, 2) @ g
    gram /= gram.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None].clamp_min(1e-20)
    gram += 0.02 * torch.eye(width, device="cuda")
    if not gram.isfinite().all():
        raise ValueError("Nonfinite Engram calibration metric")
    return gram


def calibrate(options, train_text, held_text):
    from transformers import AutoTokenizer

    model = load_teacher(options.source, ple_prefix=True)
    (ple,) = [
        layer.ple
        for layer in model.model.layers
        if getattr(layer, "ple", None) is not None
    ]
    tokenizer = AutoTokenizer.from_pretrained(
        options.source / "tokenizer-compat", local_files_only=True
    )
    docs = []
    for i, text in enumerate(train_text + held_text):
        docs.append(capture(model, ple, text, tokenizer, options.length))
        if (i + 1) % 16 == 0:
            print(f"Captured {i + 1} native PLE sequences", flush=True)
    # Check the differentiable replay against the frozen native BF16 teacher.
    replay_error = []
    with torch.no_grad():
        for doc in docs[:: max(1, len(docs) // 8)]:
            pred = replay(
                ple, doc["hidden"].cuda(), doc["rows"].cuda().flatten(-2).unsqueeze(0)
            )
            replay_error.append(float(relative_mse(pred, doc["native"].cuda())))
    if max(replay_error) > 0.0005:
        raise ValueError(f"Native BF16 PLE replay mismatch: {replay_error}")
    lookup = ple.ple_embedding.ngram_embedding
    offsets = ple.ple_embedding.ngram_heads_offsets.cpu().long()
    heads, width = docs[0]["rows"].shape[-2:]
    ple.float().requires_grad_(False)
    train = docs[: len(train_text)]
    held = docs[len(train_text) :]
    gram = estimate_metric(ple, train, heads, width, options)
    # Held-out IDs index evaluation. Training uses only the training documents.
    seen = torch.unique(torch.cat([d["ids"].flatten() for d in train])).long()
    all_ids = torch.unique(torch.cat([d["ids"].flatten() for d in docs])).long()
    head_ids = torch.bucketize(all_ids, offsets[1:], right=True).cuda()
    original = lookup(all_ids).cuda().float()
    directional = torch.cat(
        [
            fit_by_head(
                original[i : i + 8192], head_ids[i : i + 8192], gram, options.steps
            )
            for i in range(0, len(all_ids), 8192)
        ]
    )
    q, scale = unpack(directional)
    master = q + (original / scale - q).clamp(-0.49, 0.49)
    start = master.clone()
    log_gain = torch.zeros_like(scale)
    for doc in docs:
        doc["local"] = torch.searchsorted(all_ids, doc["ids"].contiguous()).cuda()
        with torch.no_grad():
            doc["reference"] = replay(
                ple,
                doc["hidden"].cuda().float(),
                doc["rows"].cuda().flatten(-2).unsqueeze(0).float(),
            ).cpu()
    for epoch in range(options.epochs):
        for j in torch.randperm(
            len(train), generator=torch.Generator().manual_seed(options.seed + epoch)
        ).tolist():
            doc = train[j]
            index, inverse = doc["local"].unique(return_inverse=True)
            u = master[index].detach().requires_grad_()
            log_s = log_gain[index].detach().requires_grad_()
            s = scale[index] * log_s.exp()
            s = s + (s.half().float() - s).detach()
            z = u + (u.round().clamp(-127, 127) - u).detach()
            values = (z * s)[inverse].flatten(-2).unsqueeze(0)
            output = replay(ple, doc["hidden"].cuda().float(), values)
            loss = relative_mse(output, doc["reference"].cuda())
            du, ds = torch.autograd.grad(loss, (u, log_s))
            with torch.no_grad():
                step = (
                    0.14
                    * du
                    / du.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-16)
                )
                master[index] = (
                    (u - step)
                    .clamp(start[index] - 2, start[index] + 2)
                    .clamp(-127, 127)
                )
                log_gain[index] = (log_s - 0.0005 * ds.sign()).clamp(-0.015, 0.015)
        print(
            f"Trained Engram lookup weights and scales, epoch {epoch + 1}"
            f"/{options.epochs}",
            flush=True,
        )
    grids = {
        "weight_only": pack(*row_grid(original)),
        "jacobian": directional,
        "direct_ple": pack(master.round().clamp(-127, 127), scale * log_gain.exp()),
    }
    metrics = {}
    with torch.no_grad():
        for name, grid in grids.items():
            qc, sc = unpack(grid)
            values = qc * sc
            metrics[name] = {}
            for split, group in (("train", train), ("eval", held)):
                errors = []
                for doc in group:
                    pred = replay(
                        ple,
                        doc["hidden"].cuda().float(),
                        values[doc["local"]].flatten(-2).unsqueeze(0),
                    )
                    errors.append(float(relative_mse(pred, doc["reference"].cuda())))
                metrics[name][split] = sum(errors) / len(errors)
    # Select the trained variant using reconstruction on unseen documents.
    winner = min(("jacobian", "direct_ple"), key=lambda name: metrics[name]["eval"])
    print("PLE errors", json.dumps(metrics), "selected", winner, flush=True)
    if metrics[winner]["eval"] >= metrics["weight_only"]["eval"]:
        raise ValueError("Trained Engram failed the held-out PLE reconstruction gate")
    pos = torch.searchsorted(all_ids, seen)
    selected = grids[winner][pos.cuda()].cpu()
    return dict(
        metric=gram.cpu(),
        offsets=offsets,
        train_ids=seen,
        overrides=selected,
        selected=winner,
        errors=metrics,
        directly_fitted_rows=len(seen),
        train_tokens=sum(len(d["ids"]) for d in train),
        eval_tokens=sum(len(d["ids"]) for d in held),
        native_bf16_replay_max_relative_mse=max(replay_error),
    )


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export_rank(rank, world, options, pieces):
    torch.cuda.set_device(rank)
    learned = torch.load(
        options.work / "learned.pt", weights_only=True, map_location="cpu"
    )
    metric = learned["metric"].cuda()
    offsets = learned["offsets"]
    seen = learned["train_ids"]
    for i, (key, infile, start, count, width) in enumerate(pieces):
        if i % world != rank:
            continue
        dst = options.work / f"engram-{i:03d}.safetensors"
        meta = dst.with_suffix(".json")
        if dst.is_file() and meta.is_file():
            continue
        out = torch.empty(count, width + 2, dtype=torch.uint8)
        changed = 0
        with safe_open(options.source / infile, "pt") as sf:
            source = sf.get_slice(key)
            for j in range(0, count, options.chunk):
                n = min(options.chunk, count - j)
                w = source[j : j + n].cuda().float()
                row0 = start + j
                h = torch.bucketize(
                    torch.arange(row0, row0 + n), offsets[1:], right=True
                ).cuda()
                block = fit_by_head(w, h, metric, options.steps)
                a, b = torch.searchsorted(seen, torch.tensor([row0, row0 + n])).tolist()
                if a < b:
                    block[(seen[a:b] - row0).cuda()] = learned["overrides"][a:b].cuda()
                control = pack(*row_grid(w))
                changed += int((block != control).any(-1).sum())
                out[j : j + n].copy_(block)
        tmp = dst.with_suffix(".partial")
        save_file({key: out}, tmp, metadata={"format": "pt"})
        tmp.replace(dst)
        tmp.write_text(
            json.dumps(dict(rows=count, changed=changed, sha256=sha256(dst)))
        )
        tmp.replace(meta)
        print(f"Fitted Engram shard {i + 1}/{len(pieces)} on GPU {rank}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("--train-docs", type=int, default=96)
    p.add_argument("--eval-docs", type=int, default=24)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--probes", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--seed", type=int, default=721)
    args = p.parse_args()
    if (
        min(
            args.train_docs,
            args.eval_docs,
            args.length,
            args.probes,
            args.steps,
            args.epochs,
            args.chunk,
        )
        < 1
    ):
        p.error("Positive training counts required")
    args.work.mkdir(parents=True, exist_ok=True)
    data = args.corpus.read_bytes()
    texts = list(
        dict.fromkeys(
            s for line in data.splitlines() if (s := json.loads(line)["text"].strip())
        )
    )
    if len(texts) < args.train_docs + args.eval_docs:
        p.error("Insufficient distinct documents")
    settings = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    settings.update(
        source=SOURCE_ID,
        revision=SOURCE_REVISION,
        corpus_sha256=hashlib.sha256(data).hexdigest(),
        source_index_sha256=sha256(args.source / INDEX),
        format="int8_per_row_ptqr",
    )
    with (args.work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = args.work / "settings.json"
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError("Engram settings changed; use a new work directory")
        config.write_text(json.dumps(settings, indent=2) + "\n")
        learned_path = args.work / "learned.pt"
        if not learned_path.exists():
            learned = calibrate(
                args,
                texts[: args.train_docs],
                texts[args.train_docs : args.train_docs + args.eval_docs],
            )
            tmp = learned_path.with_suffix(".partial")
            torch.save(learned, tmp)
            tmp.replace(learned_path)
            del learned
            torch.cuda.empty_cache()
        idx = json.loads((args.source / INDEX).read_text())["weight_map"]
        names = sorted(
            (k for k in idx if ".ngram_embedding.shard_" in k),
            key=lambda k: int(k.split("shard_")[-1].split(".")[0]),
        )
        pieces = []
        start = 0
        for key in names:
            with safe_open(args.source / idx[key], "pt") as f:
                count, width = f.get_slice(key).get_shape()
            pieces.append((key, idx[key], start, count, width))
            start += count
        if not pieces:
            raise ValueError("No source Engram tables")
        world = torch.cuda.device_count()
        if world < 1:
            raise ValueError("Engram training requires a GPU")
        torch.multiprocessing.spawn(
            export_rank, args=(world, args, pieces), nprocs=world, join=True
        )
        metadata = torch.load(learned_path, weights_only=True)
        output = {
            **settings,
            **{k: v for k, v in metadata.items() if not isinstance(v, torch.Tensor)},
        }
        output.update(
            weight_map={}, shard_sha256={}, rows=start, changed_rows=0, storage_bytes=0
        )
        for i, (key, _, _, count, width) in enumerate(pieces):
            file = f"engram-{i:03d}.safetensors"
            stat = json.loads((args.work / Path(file).with_suffix(".json")).read_text())
            output["weight_map"][key] = file
            output["shard_sha256"][file] = stat["sha256"]
            output["changed_rows"] += stat["changed"]
            output["storage_bytes"] += count * (width + 2)
        output["learned_sha256"] = sha256(learned_path)
        tmp = args.work / "engram.partial"
        tmp.write_text(json.dumps(output, indent=2) + "\n")
        tmp.replace(args.work / "engram.json")
        print(
            f"Exported {output['rows']} retrained rows. "
            f"{output['changed_rows']} differ from weight-only INT8",
            flush=True,
        )


if __name__ == "__main__":
    main()
