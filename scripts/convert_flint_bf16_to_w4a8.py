#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize the Flint 1.1 BF16 checkpoint into the fork's W4A8 G128 layout.

Source: RecursiveSI/flint-v1.1 (BF16 safetensors, HF Flint names: separate
``q/k/v/o_proj``, dense ``mlp.{gate,up,down}_proj`` on layers 0-1,
``mlp.experts.{e}.{gate,up,down}_proj`` per expert, ``mlp.shared_expert.*``,
``mlp.gate``, norms, ``softmax_offset``, ``lm_head``).

Target: ``quant_method: hy4_neuqi`` (vllm/model_executor/layers/quantization/
hy4_neuqi.py) — per linear ``weight`` U8 [N, K/2] (even k in the low nibble),
``weight_scale``/``weight_zero`` F16 [N, K/128] with ``W = (q - zero) *
scale``; experts as ``mlp.experts.{e}.{gate,up,down}_proj``; the router,
norms, sinks, embeddings and the LM head stay BF16. The fit is the shared
per-128-group MSE-refined affine search (see convert_flint_mlx_int4_to_w4a8).

Quantizing the BF16 weights directly avoids the double rounding of the
int4-export path (which re-fits 32-group int4 codes and carries ~8.4%
relative error); this is the basis for a PTQR rung.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.convert_flint_mlx_int4_to_w4a8 import (  # noqa: E402
    COPIES,
    Writer,
    dequant_target,
    requant_g128,
)


def read_header(src: Path):
    header = {}
    for shard in sorted(src.glob("model-*.safetensors")):
        with safe_open(shard, "pt") as f:
            for key in f.keys():  # noqa: SIM118 (safe_open has no __contains__)
                if key != "__metadata__":
                    header[key] = shard
    return header


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="BF16 checkpoint directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-gib", type=float, default=4.5)
    p.add_argument("--validate-every", type=int, default=4)
    p.add_argument("--source", default="RecursiveSI/flint-v1.1")
    p.add_argument("--max-items", type=int, default=0, help="smoke test: first N items")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    header = read_header(args.src)
    handles = {}

    def load(key):
        shard = header[key]
        if shard not in handles:
            handles[shard] = safe_open(shard, "pt")
        return handles[shard].get_tensor(key)

    cfg = json.loads((args.src / "config.json").read_text())
    manifest = {}
    report = defaultdict(lambda: {"tensors": 0, "rel_err": [], "cos": []})
    counter = defaultdict(int)
    writer = Writer(args.out, int(args.shard_gib * 2**30))

    def fit(name, w, cls):
        """w: BF16 [N, K] -> packed/scale/zero (+ validation against w)."""
        ref = w.to(dev, torch.float32)
        packed, scale, zero = requant_g128(ref)
        if counter[cls] % args.validate_every == 0:
            out = dequant_target(packed.to(dev), scale.to(dev), zero.to(dev))
            report[cls]["tensors"] += 1
            report[cls]["rel_err"].append(((out - ref).norm() / ref.norm()).item())
            report[cls]["cos"].append(
                torch.nn.functional.cosine_similarity(
                    out.flatten(), ref.flatten(), dim=0
                ).item()
            )
        counter[cls] += 1
        return {
            name + ".weight": packed.cpu(),
            name + ".weight_scale": scale.cpu(),
            name + ".weight_zero": zero.cpu(),
        }

    def module_name(name):
        short = name.removeprefix("model.")
        if ".self_attn." in name:
            return (
                short.replace(".q_proj", ".qkv_proj")
                .replace(".k_proj", ".qkv_proj")
                .replace(".v_proj", ".qkv_proj")
            )
        return short.replace(".gate_proj", ".gate_up_proj").replace(
            ".up_proj", ".gate_up_proj"
        )

    order = ["model.embed_tokens"]
    for layer in range(cfg["num_hidden_layers"]):
        base = f"model.layers.{layer}"
        order += [f"{base}.input_layernorm.weight"]
        order += [f"{base}.self_attn.{n}.weight" for n in ("q_norm", "k_norm")]
        order += [f"{base}.self_attn.{p}_proj" for p in ("q", "k", "v", "o")]
        order += [f"{base}.self_attn.softmax_offset"]
        if layer in cfg["mlp_only_layers"]:
            order += [f"{base}.mlp.{p}_proj" for p in ("gate", "up", "down")]
        else:
            order += [f"{base}.mlp.gate.weight"]
            order += [
                f"{base}.mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down")
            ]
        order += [f"{base}.post_attention_layernorm.weight"]
    order += ["model.norm.weight", "lm_head.weight"]
    if args.max_items:
        order = order[: args.max_items]

    for name in order:
        if name in (
            "model.embed_tokens",
            "model.norm.weight",
            "lm_head.weight",
        ) or name.endswith((".weight", "softmax_offset")):
            key = (
                name
                if name.endswith(".weight") or name.endswith("softmax_offset")
                else name + ".weight"
            )
            writer.add(key, load(key))
            continue
        w = load(name + ".weight")
        cls = (
            "attn"
            if ".self_attn." in name
            else "dense_mlp"
            if ".mlp." in name and "shared" not in name
            else "shared_expert"
        )
        for out_name, tensor in fit(name, w, cls).items():
            writer.add(out_name, tensor)
        manifest[module_name(name)] = 4

    # Routed experts: per-expert BF16 [N, K]; fit each projection of a layer
    # as one [E*N, K] batch (the search is per 128-group).
    experts = cfg["num_experts"]
    for layer in range(cfg["num_hidden_layers"]):
        if layer in cfg["mlp_only_layers"] or (args.max_items and layer > 2):
            continue
        base = f"model.layers.{layer}.mlp"
        for proj in ("gate", "up", "down"):
            stacked = torch.stack(
                [load(f"{base}.experts.{e}.{proj}_proj.weight") for e in range(experts)]
            )
            e, n, k = stacked.shape
            packed_all, scale_all, zero_all = requant_g128(
                stacked.reshape(e * n, k).to(dev, torch.float32)
            )
            packed_all = packed_all.view(e, n, k // 2).cpu()
            scale_all = scale_all.view(e, n, k // 128).cpu()
            zero_all = zero_all.view(e, n, k // 128).cpu()
            cls = "routed_" + ("w13" if proj in ("gate", "up") else "w2")
            for i in range(0, e, max(1, e // 4)):
                out = dequant_target(
                    packed_all[i].to(dev), scale_all[i].to(dev), zero_all[i].to(dev)
                )
                ref = stacked[i].to(dev, torch.float32)
                report[cls]["tensors"] += 1
                report[cls]["rel_err"].append(((out - ref).norm() / ref.norm()).item())
                report[cls]["cos"].append(
                    torch.nn.functional.cosine_similarity(
                        out.flatten(), ref.flatten(), dim=0
                    ).item()
                )
            for i in range(e):
                name = f"{base}.experts.{i}.{proj}_proj"
                writer.add(name + ".weight", packed_all[i])
                writer.add(name + ".weight_scale", scale_all[i])
                writer.add(name + ".weight_zero", zero_all[i])
            del stacked
        manifest[f"layers.{layer}.mlp.experts"] = 4

    writer.finish()
    for name in COPIES:
        if (args.src / name).exists():
            import shutil

            shutil.copy2(args.src / name, args.out / name)
    out_cfg = dict(cfg)
    out_cfg.pop("quantization_config", None)
    out_cfg["quantization_config"] = {
        "quant_method": "hy4_neuqi",
        "group_size": 128,
        "quantized_modules": dict(sorted(manifest.items())),
    }
    (args.out / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    summary = {
        "source": args.source,
        "source_weight_format": "BF16 safetensors (HF Flint names)",
        "target": "hy4_neuqi W4A8 G128 (W = (q - zero) * scale, fp16 scale/zero)",
        "fit": "per-128-group affine, MSE-refined over 12 shrinks x 7 shifts "
        "against the fp16 scale/zero",
        "quantized_modules": len(manifest),
        "shards": writer.shards,
        "error_by_class": {
            cls: {
                "tensors": len(v["rel_err"]),
                "rel_err_mean": sum(v["rel_err"]) / len(v["rel_err"]),
                "rel_err_max": max(v["rel_err"]),
                "cos_mean": (sum(v["cos"]) / len(v["cos"])) if v["cos"] else None,
            }
            for cls, v in report.items()
        },
    }
    (args.out / "conversion_report.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary["error_by_class"], indent=2))
    print(
        f"wrote {len(writer.shards)} shards, {len(manifest)} quantized modules "
        f"-> {args.out}"
    )


if __name__ == "__main__":
    main()
