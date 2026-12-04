# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit and validate the shared Qwen4 image/video tower on native media inputs."""

import argparse
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from scripts.calibrate_inkling2 import InputSamples
from scripts.ptqr_inkling2 import fit_projection
from scripts.ptqr_qwen4_engram import row_grid, sha256
from scripts.ptqr_train_target import act_quant_fake
from scripts.qwen4_teacher import INDEX, SOURCE_ID, SOURCE_REVISION


def media_split(images, videos, seed):
    rng = random.Random(seed)
    groups = {}
    for name, directory, suffixes, train, valid in (
        ("image", images, {".jpg", ".png", ".jpeg", ".webp"}, 48, 12),
        ("video", videos, {".mp4", ".avi", ".mov", ".webm"}, 7, 2),
    ):
        paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in suffixes)
        paths = list({sha256(p): p for p in paths}.values())
        rng.shuffle(paths)
        if len(paths) < train + valid:
            raise ValueError(f"Need {train + valid} distinct {name} inputs")
        groups[name] = {"train": paths[:train], "eval": paths[train : train + valid]}
    return groups


def prepare_media(processor, path, kind):
    """Run the release chat encoder and its real image/video preprocessing."""
    words = (
        "Describe the scene in this image."
        if kind == "image"
        else "Describe what changes during this video."
    )
    messages = [
        {"role": "user", "content": [{"type": kind}, {"type": "text", "text": words}]}
    ]
    ids = processor.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, reasoning_effort="off"
    )
    if kind == "image":
        with Image.open(path) as f:
            image = f.convert("RGB")
            image.thumbnail((512, 512))
        return processor(input_ids=ids, images=[image], return_tensors="pt")
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(reader.get(cv2.CAP_PROP_FPS))
        if total < 2 or fps <= 0:
            raise ValueError(f"Invalid video {path.name}")
        indices = np.linspace(0, total - 1, min(12, total), dtype=int).tolist()
        frames = []
        for i in indices:
            reader.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Cannot read frame {i} of {path.name}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((320, 320))
            frames.append(np.asarray(image))
    finally:
        reader.release()
    meta = dict(
        fps=fps,
        duration=total / fps,
        total_num_frames=total,
        frames_indices=indices,
        video_backend="opencv",
    )
    return processor(
        input_ids=ids,
        videos=[np.stack(frames)],
        video_metadata=[meta],
        do_sample_frames=False,
        return_tensors="pt",
    )


def load_vision(source):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    config = AutoConfig.from_pretrained(source, local_files_only=True).vision_config
    config._attn_implementation = "sdpa"
    model = Qwen4MoeVisionModel(config)
    index = json.loads((source / INDEX).read_text())["weight_map"]
    weights = {}
    for name in model.state_dict():
        key = "model.visual." + name
        with safe_open(source / index[key], "pt") as file:
            weights[name] = file.get_tensor(key)
    model.load_state_dict(weights, assign=True)
    return model.requires_grad_(False).eval().to(device="cuda", dtype=torch.bfloat16)


def media_features(model, batch, kind):
    images = kind == "image"
    pixels = batch["pixel_values" if images else "pixel_values_videos"]
    grid = batch["image_grid_thw" if images else "video_grid_thw"].cuda()
    return model(pixels.cuda().to(torch.bfloat16), grid_thw=grid).pooler_output


def projections(model):
    return {
        name: m
        for name, m in model.named_modules()
        if isinstance(m, (nn.Linear, nn.Conv3d))
    }


def interpolation(model, grid):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        get_vision_interpolation_indices_and_weights,
    )

    ids, weights = get_vision_interpolation_indices_and_weights(
        grid.cuda(),
        num_grid_per_side=model.num_grid_per_side,
        mode=model.interpolation_mode,
        align_corners=model.interpolation_align_corners,
        spatial_merge_size=model.config.spatial_merge_size,
        kwargs={},
    )
    if ids.shape != weights.shape or ids.ndim != 2 or ids.shape[1] != 4:
        raise ValueError("Expected four interpolation coordinates per visual token")
    return ids.cpu(), weights.cpu()


def fit_position(weight, positions, args):
    original = weight.float()
    q, s = row_grid(original)
    units = nn.Parameter(original / s)
    gain = nn.Parameter(torch.zeros_like(s))
    opt = torch.optim.Adam(
        [{"params": [units], "lr": 0.035}, {"params": [gain], "lr": 0.00025}]
    )
    pairs = {
        name: tuple(torch.cat(col).cuda() for col in zip(*samples))
        for name, samples in positions.items()
    }
    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    def interpolate(table, ids, coef):
        return (table[ids] * coef[:, :, None]).sum(1)

    def grid():
        scale = s * gain.exp()
        scale = scale + (scale.half().float() - scale).detach()
        codes = units + (units.round().clamp(-127, 127) - units).detach()
        return codes, scale

    def error(table):
        ids, coef = pairs["eval"]
        total = denom = 0
        for i in range(0, len(ids), 1024):
            take, coeff = ids[i : i + 1024], coef[i : i + 1024]
            ref = interpolate(original, take, coeff)
            total += (ref - interpolate(table, take, coeff)).square().sum()
            denom += ref.square().sum()
        return float(total / denom)

    with torch.no_grad():
        before = error(q * s)
    ids, coefs = pairs["train"]
    for _ in range(args.steps * 6):
        batch = torch.randint(len(ids), (512,), generator=generator, device="cuda")
        i, c = ids[batch], coefs[batch]
        q, s_fit = grid()
        ref = interpolate(original, i, c)
        loss = (
            interpolate(q * s_fit, i, c) - ref
        ).square().mean() / ref.square().mean().clamp_min(1e-12)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        q, s_fit = grid()
        after = error(q * s_fit)
        return (
            q.to(torch.int8).cpu(),
            s_fit.half().cpu(),
            dict(
                initial=before,
                trained=after,
                train_rows=int(ids.unique().numel()),
                rows=len(weight),
            ),
        )


class VisionGrid(nn.Module):
    """Replay the deployed G128 input and weight grids in the HF tower."""

    def __init__(self, q, scale, bias, patch):
        super().__init__()
        self.register_buffer(
            "weight",
            (
                q.cuda().float().unflatten(-1, (-1, 128))
                * scale.cuda().float().unsqueeze(-1)
            ).flatten(-2),
        )
        self.register_buffer("bias", None if bias is None else bias.detach().float())
        self.patch = patch

    def forward(self, x):
        if self.patch:
            x = x.flatten(1)
        x = F.pad(x, (0, self.weight.shape[1] - x.shape[-1]))
        y = F.linear(
            act_quant_fake(x.float(), group_size=128), self.weight, self.bias
        ).to(torch.bfloat16)
        return y[:, :, None, None, None] if self.patch else y


def apply_grid(model, payload, control=False):
    for name, module in projections(model).items():
        key = "model.visual." + name
        if control:
            weights = module.weight.flatten(1).float()
            w = F.pad(weights, (0, -weights.shape[1] % 128)).unflatten(-1, (-1, 128))
            scale = (w.abs().amax(-1) / 127).clamp_min(2**-24).half()
            q = (
                (w / scale.float().unsqueeze(-1))
                .round()
                .clamp(-127, 127)
                .flatten(-2)
                .to(torch.int8)
            )
        else:
            q, scale = payload[key + ".weight"], payload[key + ".weight_scale"]
        parent, leaf = name.rsplit(".", 1)
        setattr(
            model.get_submodule(parent),
            leaf,
            VisionGrid(q, scale, module.bias, isinstance(module, nn.Conv3d)),
        )
    if control:
        q, s = row_grid(model.pos_embed.weight.float())
    else:
        q = payload["model.visual.pos_embed.codes"].cuda()
        s = payload["model.visual.pos_embed.scales"].cuda()
    model.pos_embed.weight.data.copy_(
        (q.float() * s.float()).to(model.pos_embed.weight.dtype)
    )
    return model


def load_trained_vision(source, vision):
    return apply_grid(
        load_vision(source), load_file(vision / "vision-ptqr.safetensors")
    )


def train(args):
    from transformers import AutoProcessor

    groups = media_split(args.images, args.videos, args.seed)
    processor = AutoProcessor.from_pretrained(
        args.source, trust_remote_code=True, local_files_only=True
    )
    model = load_vision(args.source)
    modules = projections(model)
    samples = {}
    eval_batches = []
    pos = {"train": [], "eval": []}
    for split in ("train", "eval"):
        reservoir = InputSamples(args.seed, args.rows, 0)
        handles = []
        for name, module in modules.items():

            def record(m, args, *, name=name, reservoir=reservoir):
                v = args[0].detach()
                if isinstance(m, nn.Conv3d):
                    v = v.flatten(1)
                reservoir.observe(name, (v,))

            handles.append(module.register_forward_pre_hook(record))
        try:
            for kind in groups:
                for path in groups[kind][split]:
                    batch = prepare_media(processor, path, kind)
                    with torch.no_grad():
                        features = media_features(model, batch, kind).cpu()
                    pos[split].append(
                        interpolation(
                            model,
                            batch[
                                "image_grid_thw"
                                if kind == "image"
                                else "video_grid_thw"
                            ],
                        )
                    )
                    if split == "eval":
                        eval_batches.append((kind, batch, features))
                print(f"Captured {split} {kind} features", flush=True)
        finally:
            for h in handles:
                h.remove()
        if set(reservoir.rows) != set(modules):
            raise ValueError("Missing vision projection activations")
        samples[split] = {
            n: vals[1][vals[0] >= 0] for n, vals in reservoir.rows.items()
        }
    payload, errors = {}, {}
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    for i, (name, module) in enumerate(modules.items()):
        w = module.weight.detach().flatten(1)
        pad = -w.shape[1] % 128
        rows = [F.pad(samples[split][name], (0, pad)) for split in ("train", "eval")]
        (q, s), err = fit_projection(F.pad(w, (0, pad)), *rows, args, gen, bits=8)
        key = "model.visual." + name
        payload[key + ".weight"], payload[key + ".weight_scale"] = q.cpu(), s.cpu()
        errors[name] = err
        if (i + 1) % 12 == 0:
            print(f"Fitted {i + 1}/{len(modules)} visual projections", flush=True)
    q, s, pos_report = fit_position(model.pos_embed.weight, pos, args)
    payload["model.visual.pos_embed.codes"] = q
    payload["model.visual.pos_embed.scales"] = s
    feature_report = {}
    for tag, control in (("one_shot", True), ("ptqr", False)):
        student = apply_grid(load_vision(args.source), payload, control)
        by_kind = {}
        with torch.no_grad():
            for kind, batch, features in eval_batches:
                output = media_features(student, batch, kind).float()
                ref = features.cuda().float()
                by_kind.setdefault(kind, []).append(
                    dict(
                        relative_mse=float(
                            (output - ref).square().mean() / ref.square().mean()
                        ),
                        cosine=float(F.cosine_similarity(output, ref, dim=-1).mean()),
                    )
                )
        feature_report[tag] = by_kind
        del student
    if any(
        not math.isfinite(v["relative_mse"]) or v["cosine"] < 0.98
        for rows in feature_report["ptqr"].values()
        for v in rows
    ):
        raise ValueError(f"Visual feature gate failed: {feature_report}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "export"
        folder.mkdir()
        file = "vision-ptqr.safetensors"
        save_file(payload, folder / file, metadata={"format": "pt"})
        info = dict(
            source=SOURCE_ID,
            revision=SOURCE_REVISION,
            format="W8A8-G128",
            weights_sha256=sha256(folder / file),
            weight_map=dict.fromkeys(payload, file),
            quantized_modules=["visual." + n for n in modules],
            replaced_source_keys=["model.visual.pos_embed.weight"],
            steps=args.steps,
            seed=args.seed,
            position_embedding=pos_report,
            projection_errors=errors,
            heldout_features=feature_report,
            media={
                kind: {
                    split: [sha256(p) for p in paths]
                    for split, paths in groups[kind].items()
                }
                for kind in groups
            },
        )
        (folder / "vision.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(args.output)
    print("Held-out visual features", json.dumps(feature_report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "images", "videos", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--row-tile", type=int, default=768)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--seed", type=int, default=721)
    a = p.parse_args()
    if a.output.exists() or min(a.steps, a.row_tile, a.batch, a.rows) < 1:
        p.error("Use positive fit settings and a new export directory")
    train(a)
