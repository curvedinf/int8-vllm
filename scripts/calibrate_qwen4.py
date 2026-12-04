# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture Qwen4 BF16 projection inputs, expert routes and held-out logits."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer

from scripts.calibrate_inkling2 import InputSamples
from scripts.ptqr_qwen4_vision import (
    load_trained_vision,
    load_vision,
    media_split,
    prepare_media,
    sha256,
)
from scripts.qwen4_teacher import (
    DENSE_PROJECTIONS,
    INDEX,
    SOURCE_ID,
    SOURCE_REVISION,
    ShardedEmbedding,
    load_teacher,
)


def quantized_modules(model):
    for name, module in model.named_modules():
        if name.endswith(".mlp.experts") or (
            isinstance(module, torch.nn.Linear) and name.endswith(DENSE_PROJECTIONS)
        ):
            yield name, module


def multimodal_teacher(model, source, vision):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(source, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        wrapper = Qwen4MoeForConditionalGeneration(config)
    wrapper.model.language_model = model.model
    wrapper.model.visual = load_trained_vision(source, vision)
    wrapper.lm_head = model.lm_head
    return wrapper.eval().requires_grad_(False)


def native_lookups(source, text):
    from safetensors import safe_open

    index = json.loads((source / INDEX).read_text())["weight_map"]
    replacements = []
    for name, module in text.named_modules():
        if not isinstance(module, ShardedEmbedding):
            continue
        prefix = "model.language_model." + name
        shards = []
        for i in range(len(module.shards)):
            key = f"{prefix}.shard_{i}.weight"
            with safe_open(source / index[key], "pt") as weights:
                shards.append(weights.get_tensor(key))
        native = ShardedEmbedding(shards, (int(module.ends[-1]), module.width))
        owner, leaf = name.rsplit(".", 1)
        replacements.append((text.get_submodule(owner), leaf, module, native))
    if not replacements:
        raise ValueError("Expected a trained Engram in the multimodal teacher")
    return replacements


@torch.inference_mode()
def media_score(model, processor, path, kind):
    batch = prepare_media(processor, path, kind)
    tensors = {k: v.cuda() for k, v in batch.items() if torch.is_tensor(v)}
    scores = model(**tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    if not scores.isfinite().all():
        raise ValueError(f"Nonfinite {kind} logits for {path.name}")
    return scores.cpu()


@torch.inference_mode()
def collect(model, wrapper, processor, tokenizer, documents, media, split, args):
    samples = InputSamples(args.seed, args.dense_rows, args.routed_rows)
    modules = dict(quantized_modules(model))
    handles = []
    refs = []
    media_refs = []
    for name, module in modules.items():

        def record(mod, inputs, *, key=name):
            samples.observe(key, inputs, experts=key.endswith(".mlp.experts"))

        handles.append(module.register_forward_pre_hook(record))
    try:
        for i, text in enumerate(documents):
            ids = tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=args.length,
                return_tensors="pt",
            ).input_ids
            scores = (
                model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
            if not scores.isfinite().all():
                raise ValueError(f"Nonfinite BF16 logits in {split} document {i}")
            if split == "eval":
                refs.append((ids[0], scores.cpu()))
            if i == 0 or (i + 1) % 8 == 0:
                print(f"{split} document {i + 1}/{len(documents)}", flush=True)
        for kind, paths in media.items():
            for path in paths:
                logits = media_score(wrapper, processor, path, kind)
                if split == "eval":
                    media_refs.append(
                        dict(kind=kind, sha256=sha256(path), logits=logits)
                    )
            print(
                f"{split} decoder activations from {len(paths)} {kind} inputs",
                flush=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    if modules.keys() != samples.rows.keys():
        raise ValueError(
            f"Missing teacher activations: {modules.keys() - samples.rows.keys()}"
        )
    with TemporaryDirectory(dir=args.output) as tmp:
        out = Path(tmp) / split
        out.mkdir()
        for name, (priorities, *fields) in samples.rows.items():
            filled = priorities >= 0
            torch.save([field[filled] for field in fields], out / f"{name}.pt")
        if refs:
            torch.save(refs, out / "reference_logits.pt")
            rows = []
            for ids, logits in refs:
                logp, tokens = logits.log_softmax(-1).topk(20)
                rows.append(
                    dict(ids=ids.tolist(), top=tokens.tolist(), logp=logp.tolist())
                )
            (out / "reference.json").write_text(
                json.dumps(dict(revision=SOURCE_REVISION, rows=rows)) + "\n"
            )
        if media_refs:
            replacements = native_lookups(args.source, model.model)
            trained_visual = wrapper.model.visual
            try:
                wrapper.model.visual = load_vision(args.source)
                for owner, leaf, _, native in replacements:
                    setattr(owner, leaf, native)
                by_hash = {sha256(p): p for paths in media.values() for p in paths}
                for row in media_refs:
                    row["bf16_logits"] = media_score(
                        wrapper, processor, by_hash[row["sha256"]], row["kind"]
                    )
            finally:
                wrapper.model.visual = trained_visual
                for owner, leaf, trained, _ in replacements:
                    setattr(owner, leaf, trained)
            torch.save(media_refs, out / "media_reference_logits.pt")
        out.rename(args.output / split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--engram",
        type=Path,
        required=True,
        help="Directory written by scripts.ptqr_qwen4_engram",
    )
    for name in ("vision", "images", "videos"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-docs", type=int, default=96)
    parser.add_argument("--eval-docs", type=int, default=24)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--dense-rows", type=int, default=768)
    parser.add_argument("--routed-rows", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=721)
    args = parser.parse_args()
    if (
        min(
            args.train_docs,
            args.eval_docs,
            args.length,
            args.dense_rows,
            args.routed_rows,
        )
        < 1
    ):
        parser.error("Sample counts and length must be positive")
    corpus = args.corpus.read_bytes()
    texts = list(
        dict.fromkeys(
            text
            for line in corpus.splitlines()
            if (text := json.loads(line)["text"].strip())
        )
    )
    if len(texts) < args.train_docs + args.eval_docs:
        parser.error("Insufficient distinct nonempty training and validation documents")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another teacher is writing this capture directory")
        calibrate(args, texts, hashlib.sha256(corpus).hexdigest())


def calibrate(args, texts, corpus_sha256):
    from transformers import AutoProcessor

    manifest = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    engram_bytes = (args.engram / "engram.json").read_bytes()
    engram_meta = json.loads(engram_bytes)
    if engram_meta["format"] != "int8_per_row_ptqr":
        raise ValueError("Decoder calibration requires the trained INT8 Engram")
    vision_bytes = (args.vision / "vision.json").read_bytes()
    vision_meta = json.loads(vision_bytes)
    if (
        vision_meta["format"] != "W8A8-G128"
        or vision_meta["revision"] != SOURCE_REVISION
    ):
        raise ValueError("Decoder calibration requires a Qwen4 PTQR vision export")
    groups = media_split(args.images, args.videos, vision_meta["seed"])
    media = {
        split: {kind: groups[kind][split][:count] for kind, count in counts.items()}
        for split, counts in (
            ("train", {"image": 16, "video": 4}),
            ("eval", {"image": 4, "video": 2}),
        )
    }
    media_ids = {
        s: {kind: [sha256(p) for p in paths] for kind, paths in group.items()}
        for s, group in media.items()
    }
    for split, group in media_ids.items():
        if any(
            not set(ids).issubset(vision_meta["media"][kind][split])
            for kind, ids in group.items()
        ):
            raise ValueError(f"Decoder {split} media differ from the vision split")
    manifest.update(
        engram_sha256=hashlib.sha256(engram_bytes).hexdigest(),
        vision_sha256=hashlib.sha256(vision_bytes).hexdigest(),
        media=media_ids,
        source=SOURCE_ID,
        revision=SOURCE_REVISION,
        corpus_sha256=corpus_sha256,
    )
    settings = args.output / "capture.json"
    if settings.exists():
        if json.loads(settings.read_text()) != manifest:
            raise ValueError(
                "Calibration settings changed; use a separate output directory"
            )
    else:
        if any(
            p.name not in (".capture.lock", "capture.partial")
            for p in args.output.iterdir()
        ):
            raise ValueError(
                "Use an empty output directory or an existing matching capture"
            )
        tmp = settings.with_suffix(".partial")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(settings)
    if (args.output / "samples.json").is_file():
        return
    tokenizer = AutoTokenizer.from_pretrained(
        args.source / "tokenizer-compat", local_files_only=True
    )
    model = load_teacher(args.source, engram=args.engram)
    wrapper = multimodal_teacher(model, args.source, args.vision)
    processor = AutoProcessor.from_pretrained(
        args.source, trust_remote_code=True, local_files_only=True
    )
    for split, documents in [
        ("train", texts[: args.train_docs]),
        ("eval", texts[args.train_docs : args.train_docs + args.eval_docs]),
    ]:
        if not (args.output / split).is_dir():
            collect(
                model,
                wrapper,
                processor,
                tokenizer,
                documents,
                media[split],
                split,
                args,
            )
    manifest["modules"] = sorted(dict(quantized_modules(model)))
    tmp = args.output / "samples.partial"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(args.output / "samples.json")


if __name__ == "__main__":
    main()
