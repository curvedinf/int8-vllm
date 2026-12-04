# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extract Qwen4's native BF16 MTP and shared vocabulary weights for comparison."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.qwen4_teacher import INDEX, SOURCE_ID, SOURCE_REVISION


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    index_bytes = (args.source / INDEX).read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    source_hash = hashlib.sha256(index_bytes).hexdigest()
    if args.output.exists():
        record = json.loads((args.output / "mtp.json").read_text())
        if record["source_index_sha256"] != source_hash:
            raise ValueError("MTP directory belongs to another source")
        for shard, digest in record["shard_sha256"].items():
            if file_sha256(args.output / shard) != digest:
                raise ValueError(f"Native MTP shard failed verification: {shard}")
        return
    config = json.loads((args.source / "config.json").read_text())
    selected = {k for k in index if k.startswith("mtp.")}
    text = config["text_config"]
    if text.get("mtp_use_dedicated_embeddings", False) or not selected:
        raise ValueError("Expected Qwen4 native MTP with shared target tables")
    selected.update({"model.language_model.embed_tokens.weight", "lm_head.weight"})
    if not selected.issubset(index) or "quantization_config" in config:
        raise ValueError("Extract MTP from the original BF16 release")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "native-mtp"
        stage.mkdir()
        mapped = {}
        hashes = {}
        total = 0
        for i, src in enumerate(sorted({index[name] for name in selected})):
            filename = f"mtp-{i:03d}.safetensors"
            with safe_open(args.source / src, "pt") as check:
                weights = {
                    k: check.get_tensor(k) for k in sorted(selected) if index[k] == src
                }
                total += sum(v.numel() * v.element_size() for v in weights.values())
                save_file(weights, stage / filename, metadata={"format": "pt"})
                with safe_open(stage / filename, "pt") as exported:
                    for key, value in weights.items():
                        stored = exported.get_tensor(key)
                        if (
                            stored.dtype != value.dtype
                            or stored.shape != value.shape
                            or not torch.equal(
                                stored.view(torch.uint8), value.view(torch.uint8)
                            )
                        ):
                            raise ValueError(f"Native MTP readback differs at {key}")
                hashes[filename] = file_sha256(stage / filename)
                mapped.update(dict.fromkeys(weights, filename))
        for item in args.source.iterdir():
            if (
                item.name.startswith(".")
                or item.name == INDEX
                or item.suffix == ".safetensors"
            ):
                continue
            if item.is_dir():
                shutil.copytree(item, stage / item.name)
            else:
                shutil.copyfile(item, stage / item.name)
        (stage / INDEX).write_text(
            json.dumps(
                dict(metadata=dict(total_size=total), weight_map=mapped), indent=2
            )
            + "\n"
        )
        (stage / "mtp.json").write_text(
            json.dumps(
                dict(
                    source=SOURCE_ID,
                    revision=SOURCE_REVISION,
                    source_index_sha256=source_hash,
                    native_mtp_tensors=len(selected) - 2,
                    shared_vocab_tensors=2,
                    payload_bytes=total,
                    shard_sha256=hashes,
                    verified_source_tensors=len(mapped),
                ),
                indent=2,
            )
            + "\n"
        )
        stage.rename(args.output)
    print(
        f"Extracted {len(selected) - 2} native MTP tensors and both vocabulary tables",
        flush=True,
    )


if __name__ == "__main__":
    main()
