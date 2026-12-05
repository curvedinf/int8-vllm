# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a three-rank layout of the trained Qwen4 target or DFlash2 draft."""

import argparse
import errno
import fcntl
import hashlib
import json
import math
import mmap
import os
import shutil
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Each rank owns eight physical query slots and one KV head. Splitting the
# second GQA group requires its KV channels on both of the last two ranks.
QUERY = (*range(12), *([-1] * 4), *range(12, 16), *([-1] * 4))
KV = (0, 1, 1)
GDN_KEY = (*range(11), -1, *range(11, 16), -1)
GDN_VALUE = tuple(
    v for k in GDN_KEY for v in ((2 * k, 2 * k + 1) if k >= 0 else (-1, -1))
)
EXPERT_GROUP = (0, 1, 2, -1, 3, -1)


def shift(indices, offset):
    return tuple(i + offset if i >= 0 else -1 for i in indices)


GDN_QKV = GDN_KEY + shift(GDN_KEY, 16) + shift(GDN_VALUE, 32)
GATE_UP = EXPERT_GROUP + shift(EXPERT_GROUP, 4)
FORMAT = 1


def layout(name, draft):
    """Return the checkpoint axis and its map of logical heads or G128 groups."""
    if draft:
        if ".self_attn." not in name:
            return None
        # GPTQ stores packed inputs first, outputs second, including zero points.
        for component, axis, order in (
            ("q_proj", 1, QUERY),
            ("k_proj", 1, KV),
            ("v_proj", 1, KV),
            ("o_proj", 0, QUERY),
        ):
            if f".self_attn.{component}." in name:
                return axis, order
        return None
    if ".language_model.layers." not in name:
        return None
    for component, axis, order in (
        (".experts.gate_up_proj", 1, GATE_UP),
        (".experts.down_proj", -1, EXPERT_GROUP),
        (".shared_expert.gate_proj.", 0, EXPERT_GROUP),
        (".shared_expert.up_proj.", 0, EXPERT_GROUP),
        (".shared_expert.down_proj.", -1, EXPERT_GROUP),
        (".linear_attn.in_proj_qkv.", 0, GDN_QKV),
        (".linear_attn.conv1d.", 0, GDN_QKV),
        (".linear_attn.in_proj_z.", 0, GDN_VALUE),
        (".linear_attn.in_proj_a.", 0, GDN_VALUE),
        (".linear_attn.in_proj_b.", 0, GDN_VALUE),
        (".linear_attn.A_log", 0, GDN_VALUE),
        (".linear_attn.dt_bias", 0, GDN_VALUE),
        (".linear_attn.out_proj.", -1, GDN_VALUE),
        (".self_attn.q_proj.", 0, QUERY),
        (".self_attn.k_proj.", 0, KV),
        (".self_attn.v_proj.", 0, KV),
        (".self_attn.o_proj.", -1, QUERY),
    ):
        if component in name:
            return axis, order
    return None


def copy_grid(source, dest, axis, order, fill):
    """Copy consecutive source ranges together, keeping packed channels intact."""
    units = max(order) + 1
    width, remainder = divmod(source.shape[axis], units)
    if remainder or not width or dest.shape[axis] != len(order) * width:
        raise ValueError(f"Incompatible tensor shape {source.shape} along axis {axis}")
    start = 0
    while start < len(order):
        src = order[start]
        end = start + 1
        while end < len(order) and order[end] == (
            src + end - start if src >= 0 else -1
        ):
            end += 1
        target = [slice(None)] * dest.ndim
        target[axis] = slice(start * width, end * width)
        if src == -1:
            dest[tuple(target)] = fill
        else:
            view = list(target)
            view[axis] = slice(src * width, (src + end - start) * width)
            dest[tuple(target)] = source[tuple(view)]
        start = end


def link_file(source, dest):
    try:
        os.link(source, dest)
    except OSError as exc:
        if exc.errno not in (
            errno.EXDEV,
            errno.EROFS,
            errno.EPERM,
            errno.EACCES,
            errno.EOPNOTSUPP,
        ):
            raise
        # The immutable source also stays mounted when the layout cache and
        # model live on different filesystems.
        Path(dest).symlink_to(Path(source).resolve())


def rewrite(source, dest, draft):
    """Stream the new payload into mapped safetensors storage one tensor at a time."""
    import numpy as np

    dtypes = {
        "U8": "u1",
        "I8": "i1",
        "F16": "<f2",
        "BF16": "<u2",
        "F32": "<f4",
        "I32": "<i4",
        "I64": "<i8",
    }
    with source.open("rb") as reader:
        header_size = struct.unpack("<Q", reader.read(8))[0]
        source_header = json.loads(reader.read(header_size))
        metadata = source_header.pop("__metadata__", None)
        names = sorted(source_header, key=lambda n: source_header[n]["data_offsets"][0])
        if not any(layout(n, draft) for n in names):
            link_file(source, dest)
            return sum(
                v["data_offsets"][1] - v["data_offsets"][0]
                for v in source_header.values()
            )
        header = {}
        offset = 0
        for name in names:
            field = source_header[name]
            shape = list(field["shape"])
            mapping = layout(name, draft)
            if mapping:
                axis, order = mapping
                width, remainder = divmod(shape[axis], max(order) + 1)
                if remainder or not width:
                    raise ValueError(f"Incompatible layout for {name}: {shape}")
                shape[axis] = width * len(order)
            size = math.prod(shape) * np.dtype(dtypes[field["dtype"]]).itemsize
            header[name] = dict(
                dtype=field["dtype"], shape=shape, data_offsets=[offset, offset + size]
            )
            offset += size
        if metadata is not None:
            header["__metadata__"] = metadata
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with dest.open("w+b") as writer:
            writer.write(struct.pack("<Q", len(raw)) + raw)
            writer.truncate(8 + len(raw) + offset)
            writer.flush()
            with (
                mmap.mmap(reader.fileno(), 0, access=mmap.ACCESS_READ) as inp,
                mmap.mmap(writer.fileno(), 0) as out,
            ):
                for name in names:
                    before, after = source_header[name], header[name]
                    dtype = dtypes[before["dtype"]]
                    old = np.ndarray(
                        before["shape"],
                        dtype,
                        inp,
                        8 + header_size + before["data_offsets"][0],
                    )
                    new = np.ndarray(
                        after["shape"],
                        dtype,
                        out,
                        8 + len(raw) + after["data_offsets"][0],
                    )
                    mapping = layout(name, draft)
                    if mapping is None:
                        new[...] = old
                    else:
                        # NeUQI's padding uses zero codes and zero affine offsets.
                        # GPTQ encodes zero as byte 128 with stored zero point 127.
                        if name.endswith(".qweight"):
                            fill = -2139062144  # 0x80808080 as signed int32
                        elif name.endswith(".qzeros"):
                            fill = 0x7F7F7F7F
                        elif name.endswith(("scale", "scales")):
                            fill = 1
                        else:
                            fill = 0
                        copy_grid(old, new, *mapping, fill)
                    del old, new
        return offset


def prepare(source, cache_dir=None):
    source = source.resolve()
    marker = "qwen4_tp3_layout.json"
    cfg = json.loads((source / "config.json").read_text())
    if (source / marker).is_file():
        if json.loads((source / marker).read_text())["format"] != FORMAT:
            raise ValueError("Unknown Qwen4 three-rank layout")
        return source
    if not (source / "ptqr.json").is_file():
        raise ValueError("Expected a trained Qwen4 PTQR export")
    draft = cfg["architectures"] == ["DFlash2DraftModel"]
    text = cfg if draft else cfg["text_config"]
    geometry = (
        text["hidden_size"],
        text["num_attention_heads"],
        text["num_key_value_heads"],
    )
    if geometry != (2048, 16, 2) or text["head_dim"] != (128 if draft else 256):
        raise ValueError(f"Unexpected Qwen4 attention geometry {geometry}")
    if not draft:
        expected = dict(
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
        )
        if cfg["architectures"] != ["Qwen4MoeForConditionalGeneration"] or any(
            text[k] != n for k, n in expected.items()
        ):
            raise ValueError("Unexpected Qwen4 target layout")
        text.update(
            linear_num_key_heads=18,
            linear_num_value_heads=36,
            moe_intermediate_size=768,
            shared_expert_intermediate_size=768,
        )
    text.update(num_attention_heads=24, num_key_value_heads=3)
    index_name = "model.safetensors.index.json"
    index_path = source / index_name
    index = json.loads(index_path.read_text()) if index_path.is_file() else None
    files = (
        sorted(set(index["weight_map"].values())) if index else ["model.safetensors"]
    )
    digest = hashlib.sha256()
    for name in ["config.json", "ptqr.json"] + ([index_name] if index else []):
        digest.update((source / name).read_bytes())
    for name in files:
        st = (source / name).stat()
        digest.update(f"{name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    fingerprint = digest.hexdigest()
    if cache_dir is None:
        cache_dir = source.parent
        if not os.access(cache_dir, os.W_OK):
            cache_dir = (
                Path(os.getenv("VLLM_CACHE_ROOT", Path.home() / ".cache" / "vllm"))
                / "qwen4_tp3"
            )
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{source.name}-tp3-v{FORMAT}-{fingerprint[:12]}"
    with dest.with_name(dest.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / marker).is_file():
            return dest
        print(
            f"Preparing three-rank layout for {source.name}",
            file=sys.stderr,
            flush=True,
        )
        with TemporaryDirectory(dir=dest.parent, prefix=".qwen4-tp3-") as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            rewritten = {"config.json", index_name, *files}
            if draft:
                rewritten.add("ptqr.json")
            for item in source.iterdir():
                if item.name in rewritten or item.name.startswith("."):
                    continue
                if item.is_dir():
                    shutil.copytree(item, stage / item.name, copy_function=link_file)
                else:
                    link_file(item, stage / item.name)
            (stage / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            size = sum(rewrite(source / name, stage / name, draft) for name in files)
            if draft:
                manifest = json.loads((source / "ptqr.json").read_text())
                if "weights_sha256" in manifest:
                    manifest["source_layout_weights_sha256"] = manifest[
                        "weights_sha256"
                    ]
                with (stage / "model.safetensors").open("rb") as weights:
                    manifest["weights_sha256"] = hashlib.file_digest(
                        weights, "sha256"
                    ).hexdigest()
                (stage / "ptqr.json").write_text(json.dumps(manifest, indent=2) + "\n")
            if index:
                index.setdefault("metadata", {})["total_size"] = size
                (stage / index_name).write_text(json.dumps(index, indent=2) + "\n")
            meta = dict(
                format=FORMAT,
                source_fingerprint=fingerprint,
                tensor_parallel_size=3,
                role="draft" if draft else "target",
                tensor_storage_bytes=size,
            )
            (stage / marker).write_text(json.dumps(meta, indent=2) + "\n")
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, default=os.getenv("QWEN4_TP3_CACHE_DIR")
    )
    args = parser.parse_args()
    print(prepare(args.checkpoint, args.cache_dir))
