#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert RecursiveSI/flint-v1.1-int4 (MLX affine int4, group 32) to the fork's
W4A8 G128 checkpoint (quant_method ``hy4_neuqi``).

Source layout (verified against the published headers): every quantized linear
is ``<module>.weight`` U8 [N, K/2] (even k in the low nibble), ``<module>.scales``
and ``<module>.biases`` BF16 [N, K/32], dequantized as ``W = q * scales + biases``
with q the raw nibble (no code offset). ``model.embed_tokens`` is 8-bit with the
same affine form (one byte per value). Routed experts are fused as
``mlp.switch_mlp.{gate,up,down}_proj`` [E, N, ...].

Target layout (vllm/model_executor/layers/quantization/hy4_neuqi.py): per linear
``weight`` U8 [N, K/2], ``weight_scale`` and ``weight_zero`` F16 [N, K/128] with
``W = (q - zero) * scale``; experts as ``mlp.experts.{e}.{gate,up,down}_proj``;
the router, norms and sinks stay BF16; embeddings and the LM head are stored
dequantized in BF16 (``HY4NeUQIConfig`` leaves ``ParallelLMHead`` unquantized).

The 32-group affine codes are dequantized exactly and re-fit to 128 groups with
an MSE-refined search over scale shrink and zero-point shift; the fp16-rounded
scale and zero are what the codes are fitted against, matching the kernel.
"""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHRINKS = (1.0, 0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.72, 0.68, 0.64, 0.6, 0.56)
SHIFTS = (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)
COPIES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)


def read_header(src: Path):
    header = {}
    for shard in sorted(src.glob("model-*.safetensors")):
        with safe_open(shard, "pt") as f:
            for key in f.keys():  # noqa: SIM118 (safe_open has no __contains__)
                if key != "__metadata__":
                    header[key] = shard
    return header


def unpack4(w: torch.Tensor) -> torch.Tensor:
    return torch.stack(((w & 15).float(), (w >> 4).float()), dim=-1).reshape(
        *w.shape[:-1], w.shape[-1] * 2
    )


def dequant4(w, scales, biases, group=32):
    q = unpack4(w)
    return q * scales.float().repeat_interleave(
        group, dim=-1
    ) + biases.float().repeat_interleave(group, dim=-1)


def requant_g128(x: torch.Tensor):
    """Fit ``x`` [N, K] (K % 128 == 0) to fp16 (scale, zero) per 128-group.

    Groups whose weights are numerically zero (|w| < 1e-6, the source keeps
    pruned rows at ~1e-7) become exact zeros; constant groups take a centered
    code; every other scale stays fp16-representable so the zero point is
    finite.
    """
    n, k = x.shape
    g = x.view(n, k // 128, 128)
    amax = g.abs().amax(-1)
    mn, mx = g.amin(-1), g.amax(-1)
    rng = mx - mn
    dead = amax < 1e-6
    const = ~dead & (rng <= 1e-3 * amax)
    best_err = None
    best_q = best_s = best_z = None
    for shrink in SHRINKS:
        s = (rng * shrink / 15).clamp_min(6e-8).half().float()
        for shift in SHIFTS:
            z = (-mn / s + shift).half().float()
            q = torch.clamp(torch.round(g / s[..., None] + z[..., None]), 0, 15)
            err = ((q - z[..., None]) * s[..., None] - g).pow(2).sum(-1)
            err = torch.nan_to_num(err, nan=float("inf"))
            if best_err is None:
                best_err, best_q, best_s, best_z = err, q, s, z
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_q = torch.where(better[..., None], q, best_q)
                best_s = torch.where(better, s, best_s)
                best_z = torch.where(better, z, best_z)
    if const.any():
        # Centered code 8: scale |c|/8, zero 8 - c/scale (0 or 16 by sign).
        c = g.mean(-1)
        s_c = (c.abs() / 8).clamp_min(6e-8).half().float()
        z_c = (8.0 - c / s_c).half().float()
        q_c = torch.full_like(g, 8.0)
        best_q = torch.where(const[..., None], q_c, best_q)
        best_s = torch.where(const, s_c, best_s)
        best_z = torch.where(const, z_c, best_z)
    if dead.any():
        best_q = torch.where(dead[..., None], torch.zeros_like(best_q), best_q)
        best_s = torch.where(dead, torch.zeros_like(best_s), best_s)
        best_z = torch.where(dead, torch.zeros_like(best_z), best_z)
    codes = best_q.reshape(n, k)
    packed = codes[:, 0::2].to(torch.uint8) | (codes[:, 1::2].to(torch.uint8) << 4)
    return packed, best_s.half(), best_z.half()


def dequant_target(packed, scale, zero):
    q = unpack4(packed)
    return (
        q - zero.float().repeat_interleave(128, dim=-1)
    ) * scale.float().repeat_interleave(128, dim=-1)


class Writer:
    def __init__(self, out: Path, limit_bytes: int):
        self.out, self.limit = out, limit_bytes
        self.shards, self.current, self.size, self.index = [], {}, 0, {}

    def add(self, name, tensor):
        tensor = tensor.contiguous()
        self.current[name] = tensor
        self.size += tensor.numel() * tensor.element_size()
        if self.size >= self.limit:
            self.flush()

    def flush(self):
        if not self.current:
            return
        name = f"model-{len(self.shards):05d}.safetensors"
        save_file(self.current, str(self.out / name), metadata={"format": "pt"})
        for key in self.current:
            self.index[key] = name
        self.shards.append(name)
        self.current, self.size = {}, 0

    def finish(self):
        self.flush()
        (self.out / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": sum(
                            (self.out / s).stat().st_size for s in self.shards
                        )
                    },
                    "weight_map": self.index,
                },
                indent=2,
            )
            + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-gib", type=float, default=4.5)
    p.add_argument(
        "--validate-every",
        type=int,
        default=1,
        help="validate every Nth converted tensor",
    )
    p.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="smoke test: convert only the first N items",
    )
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

    def convert_linear(name, w, s, b, cls):
        ref = dequant4(w, s, b).to(dev)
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

    def keys_for(name):
        return (load(name + ".weight"), load(name + ".scales"), load(name + ".biases"))

    # Non-expert modules in layer order, then the companions.
    order = []
    for layer in range(cfg["num_hidden_layers"]):
        base = f"model.layers.{layer}"
        order += (
            [f"{base}.input_layernorm.weight"]
            + [f"{base}.self_attn.{n}" for n in ("q_norm", "k_norm")]
            + [f"{base}.self_attn.{p}_proj" for p in ("q", "k", "v", "o")]
            + [f"{base}.self_attn.softmax_offset"]
        )
        if layer in cfg["mlp_only_layers"]:
            order += [f"{base}.mlp.{p}_proj" for p in ("gate", "up", "down")]
        else:
            order += [f"{base}.mlp.gate.weight"]
            order += [
                f"{base}.mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down")
            ]
        order += [f"{base}.post_attention_layernorm.weight"]
    order = ["model.embed_tokens"] + order + ["model.norm.weight", "lm_head"]
    if args.max_items:
        order = order[: args.max_items]

    for name in order:
        short = name.removeprefix("model.")
        if name.endswith(".weight") or name.endswith("softmax_offset"):
            writer.add(name, load(name))
            continue
        if name == "model.embed_tokens":
            w, s, b = keys_for(name)
            q = w.float()
            emb = (
                q * s.float().repeat_interleave(32, dim=1)
                + b.float().repeat_interleave(32, dim=1)
            ).to(torch.bfloat16)
            report["embed_tokens"]["tensors"] += 1
            report["embed_tokens"]["rel_err"].append(0.0)
            writer.add(name + ".weight", emb)
            continue
        if name == "lm_head":
            w, s, b = keys_for(name)
            ref = dequant4(w, s, b)
            writer.add(name + ".weight", ref.to(torch.bfloat16))
            report["lm_head"]["rel_err"].append(0.0)
            report["lm_head"]["tensors"] += 1
            continue
        if name.endswith(("q_norm", "k_norm")):
            writer.add(name + ".weight", load(name + ".weight"))
            continue
        w, s, b = keys_for(name)
        cls = (
            "attn"
            if ".self_attn." in name
            else "dense_mlp"
            if ".mlp.gate_proj" in name
            or ".mlp.up_proj" in name
            or ".mlp.down_proj" in name
            else "shared_expert"
        )
        for out_name, tensor in convert_linear(name, w, s, b, cls).items():
            writer.add(out_name, tensor)
        if ".self_attn." in name:
            manifest[
                short.replace(".q_proj", ".qkv_proj")
                .replace(".k_proj", ".qkv_proj")
                .replace(".v_proj", ".qkv_proj")
            ] = 4
        elif ".mlp." in name:
            manifest[
                short.replace(".gate_proj", ".gate_up_proj").replace(
                    ".up_proj", ".gate_up_proj"
                )
            ] = 4

    # Routed experts: fused [E, N, K/2] -> per-expert names.
    for layer in range(cfg["num_hidden_layers"]):
        if layer in cfg["mlp_only_layers"] or (args.max_items and layer > 2):
            continue
        base = f"model.layers.{layer}.mlp"
        for proj in ("gate", "up", "down"):
            w, s, b = keys_for(f"{base}.switch_mlp.{proj}_proj")
            ref = dequant4(w, s, b).to(dev)  # [E, N, K]
            e, n, k = ref.shape
            # One fit over every expert row: the search is per 128-group, so
            # batching the experts only changes the launch count.
            packed_all, scale_all, zero_all = requant_g128(ref.reshape(e * n, k))
            packed_all = packed_all.view(e, n, k // 2).cpu()
            scale_all = scale_all.view(e, n, k // 128).cpu()
            zero_all = zero_all.view(e, n, k // 128).cpu()
            del ref
            cls = "routed_" + ("w13" if proj in ("gate", "up") else "w2")
            source = dequant4(w, s, b)
            for i in range(0, e, max(1, e // 4)):
                out = dequant_target(
                    packed_all[i].to(dev), scale_all[i].to(dev), zero_all[i].to(dev)
                )
                report[cls]["tensors"] += 1
                report[cls]["rel_err"].append(
                    ((out - source[i].to(dev)).norm() / source[i].to(dev).norm()).item()
                )
                report[cls]["cos"].append(
                    torch.nn.functional.cosine_similarity(
                        out.flatten(), source[i].to(dev).flatten(), dim=0
                    ).item()
                )
            for e in range(packed_all.shape[0]):
                name = f"{base}.experts.{e}.{proj}_proj"
                writer.add(name + ".weight", packed_all[e])
                writer.add(name + ".weight_scale", scale_all[e])
                writer.add(name + ".weight_zero", zero_all[e])
        manifest[f"layers.{layer}.mlp.experts"] = 4

    writer.finish()
    for name in COPIES:
        if (args.src / name).exists():
            shutil.copy2(args.src / name, args.out / name)
    out_cfg = {k: v for k, v in cfg.items() if k not in ("quantization", "mlx_export")}
    out_cfg["quantization_config"] = {
        "quant_method": "hy4_neuqi",
        "group_size": 128,
        "quantized_modules": dict(sorted(manifest.items())),
    }
    (args.out / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    summary = {
        "source": "RecursiveSI/flint-v1.1-int4",
        "source_sha256": hashlib.sha256(
            (args.src / "flint-int4.json").read_bytes()
        ).hexdigest()[:16],
        "source_weight_format": "mlx-affine-int4 (group 32, W = q*scales + biases); "
        "embed_tokens 8-bit; lm_head 4-bit -> BF16",
        "target": "hy4_neuqi W4A8 G128 (W = (q - zero) * scale, fp16 scale/zero)",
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
