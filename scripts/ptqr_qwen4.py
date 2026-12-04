# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retrain and export Qwen4's routed experts and dense projections in W4A8 G128."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from scripts.ptqr_inkling2 import expert_inputs, fit_projection
from scripts.qwen4_teacher import DENSE_PROJECTIONS, INDEX, SOURCE_ID, SOURCE_REVISION


def runtime_name(name):
    parent, leaf = name.removeprefix("model.").rsplit(".", 1)
    merged = {
        "q_proj": "qkv_proj",
        "k_proj": "qkv_proj",
        "v_proj": "qkv_proj",
        "in_proj_qkv": "in_proj_qkvz",
        "in_proj_z": "in_proj_qkvz",
        "gate_proj": "gate_up_proj",
        "up_proj": "gate_up_proj",
    }
    return parent + "." + merged.get(leaf, leaf)


def layer_fit(i, names, index, options, device):
    generator = torch.Generator(device=device).manual_seed(options.seed + i)
    torch.cuda.manual_seed(options.seed + i)
    payload, errors = {}, {}

    def weight(key):
        with safe_open(options.source / index[key], "pt") as f:
            return f.get_tensor(key).to(device)

    def fit(w, train, valid):
        return fit_projection(w, train, valid, options, generator)

    for name in names:
        key = name.replace("model.", "model.language_model.", 1)
        train, valid = [
            torch.load(
                options.samples / split / (name + ".pt"),
                weights_only=True,
                map_location=device,
            )
            for split in ("train", "eval")
        ]
        if not name.endswith(".experts"):
            grid, err = fit(weight(key + ".weight"), train[0], valid[0])
            for suffix, tensor in zip(
                (".weight", ".weight_scale", ".weight_zero"), grid
            ):
                payload[key + suffix] = tensor.cpu()
            errors[name] = err
            continue

        router = weight(key.removesuffix("experts") + "gate.weight")
        gate_up = weight(key + ".gate_up_proj")
        down = weight(key + ".down_proj")
        # Ranking by the difference to each row's kth router logit selects
        # near-boundary teacher inputs when an expert saw few real routes.
        margins = []
        for x, routes in (train, valid):
            logits = F.linear(x.float(), router.float())
            margins.append(
                logits - logits.gather(1, routes.long()).amin(1, keepdim=True)
            )
        errors[name] = []
        for e in range(len(gate_up)):
            x, n = expert_inputs(*train, margins[0], e, options.batch)
            v, m = expert_inputs(*valid, margins[1], e, 1)

            def activate(rows, weight=gate_up[e]):
                gate, up = F.linear(rows.to(weight.dtype), weight).chunk(2, dim=-1)
                return F.silu(gate) * up

            expert_report = {"train_routed": n, "eval_routed": m}
            for proj, w, inputs, held_out in (
                ("gate_up_proj", gate_up[e], x, v),
                ("down_proj", down[e], activate(x), activate(v)),
            ):
                grid, err = fit(w, inputs, held_out)
                expert_report[proj] = err
                for suffix, tensor in zip(("", "_scale", "_zero"), grid):
                    field = key + "." + proj + suffix
                    if field not in payload:
                        payload[field] = torch.empty(
                            (len(gate_up), *tensor.shape), dtype=tensor.dtype
                        )
                    payload[field][e].copy_(tensor)
            errors[name].append(expert_report)
            if (e + 1) % 64 == 0:
                print(
                    f"Layer {i} on {device}: fitted {e + 1}/{len(gate_up)} experts",
                    flush=True,
                )
    stem = f"layer-{i:03d}"
    temp = options.work / (stem + ".partial")
    save_file(payload, temp, metadata={"format": "pt"})
    temp.replace(options.work / (stem + ".safetensors"))
    temp.write_text(json.dumps(errors))
    temp.replace(options.work / (stem + ".json"))
    print(f"Trained layer {i} on {device}", flush=True)


def worker(rank, count, options, modules, index):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    by_layer = defaultdict(list)
    for name in modules:
        by_layer[int(name.split(".")[2])].append(name)
    for i, names in sorted(by_layer.items()):
        if i % count == rank and not (options.work / f"layer-{i:03d}.json").is_file():
            layer_fit(i, names, index, options, device)


def assemble(options, config, index, modules, fit_config):
    # MTP is loaded from a separate checkpoint in the speculative recipe.
    with TemporaryDirectory(dir=options.output.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        mapped = {}
        for i in range(config["text_config"]["num_hidden_layers"]):
            filename = f"layer-{i:03d}.safetensors"
            src = options.work / filename
            with safe_open(src, "pt") as checkpoint:
                mapped.update(dict.fromkeys(checkpoint.keys(), filename))
            if src.stat().st_dev == stage.stat().st_dev:
                os.link(src, stage / filename)
            else:
                shutil.copyfile(src, stage / filename)
        for directory, manifest in (
            (options.engram, options.engram_meta),
            (options.vision, options.vision_meta),
        ):
            for filename in set(manifest["weight_map"].values()):
                src = directory / filename
                if src.stat().st_dev == stage.stat().st_dev:
                    os.link(src, stage / filename)
                else:
                    shutil.copyfile(src, stage / filename)
            mapped.update(manifest["weight_map"])
        for directory, filename in (
            (options.engram, "engram.json"),
            (options.vision, "vision.json"),
        ):
            shutil.copyfile(directory / filename, stage / filename)
        original = set(index) - {key for key in index if key.startswith("mtp.")}
        replaced = set(options.vision_meta["replaced_source_keys"])
        missing = original - mapped.keys() - replaced
        for filename in sorted(set(index.values())):
            with safe_open(options.source / filename, "pt") as checkpoint:
                keep = missing.intersection(checkpoint.keys())
                if not keep:
                    continue
                src = options.source / filename
                if (
                    keep == set(checkpoint.keys())
                    and src.stat().st_dev == stage.stat().st_dev
                ):
                    os.link(src, stage / filename)
                else:
                    tensors = {key: checkpoint.get_tensor(key) for key in sorted(keep)}
                    save_file(tensors, stage / filename, metadata={"format": "pt"})
                    del tensors
                mapped.update(dict.fromkeys(keep, filename))
        if not (original - replaced).issubset(mapped):
            raise ValueError("Unaccounted source weights in Qwen4 export")
        for src in options.source.iterdir():
            if (
                src.name.startswith(".")
                or src.name in (INDEX, "config.json")
                or src.suffix == ".safetensors"
            ):
                continue
            if src.is_dir():
                shutil.copytree(src, stage / src.name)
            else:
                shutil.copyfile(src, stage / src.name)
        fit_config["ngram_storage_bytes"] = options.engram_meta["storage_bytes"]
        config["text_config"]["ple_embedding_dtype"] = "int8_per_row"
        config["vision_config"]["ptqr_position_embedding"] = "int8_per_row"
        config["quantization_config"] = dict(
            quant_method="hy4_neuqi",
            group_size=128,
            quantized_modules={runtime_name(name): 4 for name in modules}
            | {name: 8 for name in options.vision_meta["quantized_modules"]},
        )
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        total = 0
        for filename in set(mapped.values()):
            with (stage / filename).open("rb") as f:
                total += (
                    (stage / filename).stat().st_size
                    - 8
                    - int.from_bytes(f.read(8), "little")
                )
        (stage / INDEX).write_text(
            json.dumps(
                {"metadata": {"total_size": total}, "weight_map": mapped}, indent=2
            )
            + "\n"
        )
        (stage / "ptqr.json").write_text(json.dumps(fit_config, indent=2) + "\n")
        stage.rename(options.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "samples", "work", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--engram", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--row-tile", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=721)
    args = parser.parse_args()
    if min(args.row_tile, args.steps, args.batch) < 1 or args.output.exists():
        parser.error("Use positive fit settings and a new output directory")
    sample_bytes = (args.samples / "samples.json").read_bytes()
    samples = json.loads(sample_bytes)
    if (samples["source"], samples["revision"]) != (SOURCE_ID, SOURCE_REVISION):
        parser.error("Calibration samples do not match the released Qwen4 source")
    digests = {}
    for name, directory, filename in (
        ("engram", args.engram, "engram.json"),
        ("vision", args.vision, "vision.json"),
    ):
        payload = (directory / filename).read_bytes()
        manifest = json.loads(payload)
        if (manifest["source"], manifest["revision"]) != (SOURCE_ID, SOURCE_REVISION):
            parser.error(f"{name} PTQR does not match the Qwen4 source")
        setattr(args, name + "_meta", manifest)
        digests[name + "_sha256"] = hashlib.sha256(payload).hexdigest()
    if any(samples.get(k) != v for k, v in digests.items()):
        parser.error("Decoder calibration did not use these Engram and vision weights")
    config = json.loads((args.source / "config.json").read_text())
    index_bytes = (args.source / INDEX).read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    modules = samples["modules"]
    layers = config["text_config"]["num_hidden_layers"]
    if sum(name.endswith(".experts") for name in modules) != layers:
        parser.error("All Qwen4 expert layers need train and validation inputs")
    suffixes = tuple(name + ".weight" for name in DENSE_PROJECTIONS) + (
        ".mlp.experts.gate_up_proj",
    )
    expected = {
        name.replace("model.language_model.", "model.", 1).rsplit(".", 1)[0]
        for name in index
        if name.startswith("model.language_model.layers.") and name.endswith(suffixes)
    }
    if set(modules) != expected:
        parser.error(
            f"Source and calibration modules differ: {sorted(set(modules) ^ expected)}"
        )
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fit_config = {k: getattr(args, k) for k in ("row_tile", "steps", "batch", "seed")}
    fit_config.update(
        source=SOURCE_ID,
        revision=SOURCE_REVISION,
        samples_sha256=hashlib.sha256(sample_bytes).hexdigest(),
        **digests,
        source_index_sha256=hashlib.sha256(index_bytes).hexdigest(),
        corpus_sha256=samples["corpus_sha256"],
    )
    with (args.work / ".fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another trainer is using this fit directory")
        settings = args.work / "fit.json"
        if settings.exists() and json.loads(settings.read_text()) != fit_config:
            parser.error("Training settings changed; use a separate work directory")
        if not settings.exists():
            tmp = args.work / "fit.partial"
            tmp.write_text(json.dumps(fit_config, indent=2) + "\n")
            tmp.replace(settings)
        ranks = torch.cuda.device_count()
        if not ranks:
            parser.error("Qwen4 PTQR needs a visible GPU")
        torch.multiprocessing.spawn(
            worker, args=(ranks, args, modules, index), nprocs=ranks
        )
        assemble(
            args,
            config,
            index,
            modules,
            {
                **fit_config,
                "dtype": "W4A8-G128",
                "ple_dtype": "int8_per_row_ptqr",
                "vision_dtype": "W8A8-G128",
                "calibration": {
                    field: samples[field]
                    for field in (
                        "train_docs",
                        "eval_docs",
                        "length",
                        "dense_rows",
                        "routed_rows",
                        "media",
                    )
                },
            },
        )


if __name__ == "__main__":
    main()
