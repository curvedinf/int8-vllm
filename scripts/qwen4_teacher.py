# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the released Qwen4 BF16 text teacher for MI100 PTQR calibration."""

import json
from itertools import accumulate
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

SOURCE_ID = "Qwen/Qwen4-35B-A3B"
SOURCE_REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
INDEX = "model.safetensors.index.json"
DENSE_PROJECTIONS = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".shared_expert.gate_proj",
    ".shared_expert.up_proj",
    ".shared_expert.down_proj",
)


class ShardedEmbedding(nn.Module):
    """Read only the selected rows of the checkpoint's 41 GB n-gram table."""

    def __init__(self, shards, shape, *, packed=False):
        super().__init__()
        if not shards or any(
            s.ndim != 2 or s.shape[1] != shape[1] + 2 * packed for s in shards
        ):
            raise ValueError("Inconsistent Qwen4 n-gram embedding shards")
        self.shards = shards
        self.packed = packed
        self.width = shape[1]
        self.ends = torch.tensor(list(accumulate(len(s) for s in shards)))
        if self.ends[-1].item() != shape[0]:
            raise ValueError("Incomplete Qwen4 n-gram embedding")
        # The HF PLE layer uses weight.device to place lookup IDs.
        self.register_buffer("weight", shards[0].new_empty(0), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1)
        parts = torch.bucketize(flat, self.ends, right=True)
        rows = self.shards[0].new_empty((len(flat), self.shards[0].shape[1]))
        for index in parts.unique().tolist():
            positions = torch.where(parts == index)[0]
            start = self.ends[index - 1] if index else 0
            rows[positions] = self.shards[index][flat[positions] - start]
        if self.packed:
            codes = rows[:, : self.width].view(torch.int8)
            scales = rows[:, self.width :].contiguous().view(torch.float16)
            rows = (codes.float() * scales.float()).bfloat16()
        return rows.view(*ids.shape, self.width)


def load_teacher(source: Path, *, engram: Path | None = None, ple_prefix=False):
    from accelerate import init_empty_weights
    from accelerate.utils import send_to_device
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    config = AutoConfig.from_pretrained(source, local_files_only=True).text_config
    if config.model_type != "qwen4_moe_text":
        raise ValueError(f"Expected Qwen4 MoE, got {config.model_type}")
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    ranks = 1 if ple_prefix else torch.cuda.device_count()
    if not ple_prefix and ranks < 3:
        raise ValueError("The BF16 teacher requires at least three 32 GiB GPUs")
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(config)
    if ple_prefix:
        # Engram fitting needs the native upstream prefix and the PLE block.
        # Its forward hook stops execution at the PLE output.
        model.model.layers = model.model.layers[: max(config.ple_layer_ids)]
        model.lm_head = nn.Identity()
    model.eval().requires_grad_(False)
    engram_meta = json.loads((engram / "engram.json").read_text()) if engram else None
    if engram_meta and (engram_meta["source"], engram_meta["revision"]) != (
        SOURCE_ID,
        SOURCE_REVISION,
    ):
        raise ValueError("Engram source does not match this teacher")

    def device_for(name):
        if name.startswith("model.layers."):
            return torch.device(
                "cuda", int(name.split(".")[2]) * ranks // len(model.model.layers)
            )
        return torch.device("cuda", 0)

    index = json.loads((source / INDEX).read_text())["weight_map"]

    def read(key):
        # HIP may pin a pageable source for a host-to-device copy. Opening each
        # tensor independently releases that mapping as soon as it is uploaded.
        # N-gram tensor views retain their own read-only lookup lifetime.
        with safe_open(source / index[key], "pt") as checkpoint:
            return checkpoint.get_tensor(key)

    # Reading into one pinned buffer avoids pinning private file mappings and
    # faulting model-sized copy-on-write pages into host RAM on gfx908.
    staging = torch.empty(16 << 20, dtype=torch.uint8, pin_memory=True)

    def upload(tensor, device):
        dest = torch.empty_like(tensor, device=device)
        src_bytes = tensor.contiguous().reshape(-1).view(torch.uint8)
        dst_bytes = dest.reshape(-1).view(torch.uint8)
        for offset in range(0, len(src_bytes), len(staging)):
            chunk = src_bytes[offset : offset + len(staging)]
            host = staging[: len(chunk)]
            host.copy_(chunk)
            dst_bytes[offset : offset + len(chunk)].copy_(host, non_blocking=False)
        return dest

    for name, weight in list(model.named_parameters()):
        key = name.replace("model.", "model.language_model.", 1)
        if name.endswith(".mlp.experts.gate_up_proj"):
            print(f"Loading {name} on {device_for(name)}", flush=True)
        if name.endswith(".ngram_embedding.weight"):
            prefix = key.removesuffix("weight")
            shards = []
            for i in range(config.split_ngram_parts):
                shard_key = f"{prefix}shard_{i}.weight"
                if engram_meta is None:
                    shards.append(read(shard_key))
                else:
                    with safe_open(
                        engram / engram_meta["weight_map"][shard_key], "pt"
                    ) as f:
                        shards.append(f.get_tensor(shard_key))
            parent = model.get_submodule(name.removesuffix(".ngram_embedding.weight"))
            parent.ngram_embedding = ShardedEmbedding(
                shards, weight.shape, packed=engram_meta is not None
            )
            continue
        data = read(key)
        if data.shape != weight.shape:
            raise ValueError(f"{key}: {data.shape} != {weight.shape}")
        module, leaf = name.rsplit(".", 1)
        setattr(
            model.get_submodule(module),
            leaf,
            nn.Parameter(upload(data, device_for(name)), requires_grad=False),
        )
    for name, buffer in list(model.named_buffers()):
        if name.endswith(".ngram_embedding.weight"):
            continue
        module, leaf = name.rsplit(".", 1)
        key = name.replace("model.", "model.language_model.", 1)
        data = read(key) if key in index else buffer
        setattr(model.get_submodule(module), leaf, data.to(device_for(name)))

    def place(device):
        def enter(module, args, kwargs):
            return send_to_device(args, device), send_to_device(kwargs, device)

        return enter

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(
            place(device_for(f"model.layers.{i}")), with_kwargs=True
        )
    model.model.hyper_connection_mixer.register_forward_pre_hook(
        place(device_for("lm_head")), with_kwargs=True
    )
    return model
