# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit the RadixArk DFlash2 proposal rows against real Qwen4 target rollouts."""

import argparse
import copy
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from scripts import ptqr_train_draft as backbone
from scripts.ptqr_train_target import (
    PTQRLinear,
    _weight_codes,
    act_quant_fake,
    anneal_tau,
    kv_block_quant_fake,
)
from scripts.qwen4_teacher import INDEX

SOURCE_WEIGHTS_SHA256 = (
    "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
)


class Projection(PTQRLinear):
    """Share one trained weight grid between the draft query and context paths."""

    def __init__(self, weight, quantized_activation, row_parallel):
        super().__init__(weight.float(), group=128)
        self.quantized_activation = quantized_activation
        self.row_parallel = row_parallel
        self.scale.data.clamp_(min=2**-24)

    def grid(self, dtype):
        scale = self.scale + (self.scale.half().float() - self.scale).detach()
        codes = _weight_codes(
            self.weight.unflatten(-1, (-1, 128)).detach(),
            scale.detach(),
            self.weight_bounds,
            self.tau,
        )
        grid = (codes * scale.unsqueeze(-1)).flatten(-2)
        # Retain both the grid-scale gradient and the STE on the weight master.
        return (grid + (self.weight - self.weight.detach())).to(dtype)

    def context(self, x):
        return F.linear(x, self.grid(x.dtype))

    def forward(self, x):
        if not self.quantized_activation:
            return self.context(x)
        shards = 4 if self.row_parallel else 1
        outputs = []
        # AITER CK loads a BF16 view of the group grid, then requantizes
        # each local output row using one FP32 scale. Each TP rank rounds
        # its own activations and returns a BF16 partial before all-reduce.
        for local_x, grid in zip(
            x.chunk(shards, -1), self.grid(x.dtype).chunk(shards, -1)
        ):
            weight = grid.float()
            with torch.no_grad():
                row_scale = weight.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
                ck_weight = (weight / row_scale).round().clamp(-127, 127) * row_scale
            effective = weight + (ck_weight - weight).detach()
            active = act_quant_fake(local_x.float(), self.tau)
            outputs.append(F.linear(active, effective).to(x.dtype))
        if shards == 1:
            return outputs[0]
        return torch.stack(outputs).sum(0, dtype=torch.float32).to(x.dtype)


class ReplayAttention(backbone.DraftAttention):
    def forward(self, query, context, cos, sin, window, qpos=None, cpos=None):
        c, n = len(context), len(query)
        q = self.q_norm(self._heads(self.q_proj(query), self.heads))
        kq = self.k_norm(self._heads(self.k_proj(query), self.kvh))
        vq = self._heads(self.v_proj(query), self.kvh)

        def ctx(proj):
            return (
                proj.context(context) if isinstance(proj, Projection) else proj(context)
            )

        kc = self.k_norm(self._heads(ctx(self.k_proj), self.kvh))
        vc = self._heads(ctx(self.v_proj), self.kvh)
        q = backbone.apply_rope(q, cos[c:], sin[c:])
        kq = backbone.apply_rope(kq, cos[c:], sin[c:])
        kc = backbone.apply_rope(kc, cos[:c], sin[:c])
        # Serving reads the context from its block-G128 cache. Query-block
        # K/V are in the draft attention cache at their own positions too.
        k = kv_block_quant_fake(torch.cat([kc, kq], dim=2), 128)
        v = kv_block_quant_fake(torch.cat([vc, vq], dim=2), 128)
        qidx = torch.arange(c, c + n, device=q.device)
        kidx = torch.arange(c + n, device=q.device)
        distance = qidx[:, None] - kidx[None, :]
        allowed = (distance >= 0) & (distance < window)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[None, None], enable_gqa=True
        )
        return self.o_proj(out.permute(2, 0, 1, 3).reshape(n, query.shape[1], -1))


def build(source, target):
    cfg = json.loads((source / "config.json").read_text())
    spec = cfg["dflash_config"]
    backbone.CFG.update(
        hidden=cfg["hidden_size"],
        inter=cfg["intermediate_size"],
        heads=cfg["num_attention_heads"],
        kv_heads=cfg["num_key_value_heads"],
        hd=cfg["head_dim"],
        layers=cfg["num_hidden_layers"],
        window=cfg["sliding_window"],
        eps=cfg["rms_norm_eps"],
        vocab=cfg["vocab_size"],
        taps=spec["conv_kernel_size"],
        group=spec["conv_group_size"],
        ns=spec["block_size"] - 1,
        mask_token=spec["mask_token_id"],
        rope=cfg["rope_parameters"]["rope_theta"],
        exits=len(spec["target_layer_ids"]),
        block_causal=cfg["is_causal"],
    )
    if (
        not cfg["is_causal"]
        or spec["output_multiplier"] != 1
        or spec["final_logit_softcapping"]
    ):
        raise ValueError("Unexpected Qwen4 DFlash2 numeric contract")
    index = json.loads((target / INDEX).read_text())["weight_map"]

    def read(key):
        with safe_open(target / index[key], "pt") as f:
            return f.get_tensor(key)

    embed = read("model.language_model.embed_tokens.weight")
    head = read("lm_head.weight")
    model = backbone.DraftModel(embed, head)
    for layer in model.layers:
        layer.self_attn = ReplayAttention()
    state = load_file(source / "model.safetensors")
    state = {k.removeprefix("candidate_selector."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if (
        set(missing) != {"mask_embedding", "embed.weight", "lm_head_weight"}
        or unexpected
    ):
        raise ValueError(f"Incorrect draft coverage: {missing}, {unexpected}")
    model = model.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    model.lm_head_weight = head.to(device="cuda", dtype=torch.float16)
    return model, spec


def quantize(teacher):
    model = copy.deepcopy(teacher)
    model.embed = teacher.embed
    model.lm_head_weight = teacher.lm_head_weight
    modules = {}
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, nn.Linear):
            continue
        payload = ".self_attn." in name or ".mlp." in name
        row_parallel = name.endswith((".o_proj", ".down_proj"))
        pq = Projection(linear.weight.detach(), payload, row_parallel)
        owner, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(owner), leaf, pq)
        modules[name] = pq
    if (len(modules), sum(m.quantized_activation for m in modules.values())) != (
        47,
        35,
    ):
        raise ValueError(
            "Expected all 35 GPTQ projections and 12 trained grid surfaces"
        )
    return model, modules


def features(model, row, anchor, rep):
    cfg = backbone.CFG
    context_start = max(row["first"], anchor - cfg["window"])
    context = row[rep][context_start - row["first"] : anchor - row["first"]].cuda()
    fc = model.fc(context.flatten(-2).to(torch.bfloat16))
    context = model.hidden_norm(fc)[:, None]
    token_ids = torch.full(
        (1 + cfg["ns"],), cfg["mask_token"], device="cuda", dtype=torch.long
    )
    token_ids[0] = row["tokens"][anchor]
    # The release uses the target's embedding rows for both the anchor and masks.
    h = model.embed(token_ids)[:, None]
    cos, sin = backbone.rope_cos_sin(
        anchor + len(token_ids), cfg["hd"], cfg["rope"], h.device, torch.float32
    )
    cos, sin = cos[context_start:], sin[context_start:]
    residual = None
    for layer in model.layers:
        h, residual = layer(h, residual, context, cos, sin, cfg["window"])
    # The target supplies the anchor. The seven masked rows [1,8) predict
    # tokens [anchor+1,anchor+8), using the previous chosen token in the walk.
    h = model.norm(h + residual)[1:, 0]
    logits = F.linear(h.to(model.lm_head_weight.dtype), model.lm_head_weight).float()
    return h, logits


def score(model, h, logits, ids, predecessors):
    projected = model.hidden_projection(h).float()
    prev = model.predecessor_codebook[predecessors].float()
    succ = model.successor_codebook[ids].float()
    return logits.gather(-1, ids) + torch.einsum("pr,pkr->pk", prev * projected, succ)


def target_logits(model, row, anchor):
    start = anchor - row["first"]
    states = (
        row["final"][start : start + backbone.CFG["ns"]]
        .cuda()
        .to(model.lm_head_weight.dtype)
    )
    return F.linear(states, model.lm_head_weight).float()


def sampled_target(logits):
    top, ids = logits.topk(20)
    p = top.softmax(-1)
    p = p.masked_fill(p.cumsum(-1) - p >= 0.95, 0)
    out = torch.zeros_like(logits)
    return out.scatter_(-1, ids, p / p.sum(-1, keepdim=True))


@torch.no_grad()
def quality(model, rows, probes, rep):
    grouped = defaultdict(list)
    for name, anchor in probes:
        row = rows[name]
        h, logits = features(model, row, anchor, rep)
        ids = logits.topk(model.selector_top_k).indices
        prev = row["tokens"][anchor : anchor + len(ids)].cuda()
        s = score(model, h, logits, ids, prev)
        t = target_logits(model, row, anchor)
        predicted = ids.gather(1, s.argmax(-1, keepdim=True)).squeeze(-1)
        best = t.argmax(-1)
        data = dict(top1=(predicted == best).float().tolist())
        for temp in (0.7, 1.0, 1.3):
            log_p = (t / temp).log_softmax(-1).gather(-1, ids)
            log_q = (s / temp).log_softmax(-1)
            q = log_q.exp()
            data[f"tv_{temp}"] = (1 - torch.minimum(q, log_p.exp()).sum(-1)).tolist()
            data[f"kl_draft_target_{temp}"] = (q * (log_q - log_p)).sum(-1).tolist()
        data["tv_served"] = (
            1 - torch.minimum(sampled_target(t).gather(-1, ids), s.softmax(-1)).sum(-1)
        ).tolist()
        grouped[name.split("-")[0]].append(data)
    out = {}
    for band, v in grouped.items():
        out[band] = dict(
            anchors=len(v),
            positions=len(v) * len(v[0]["top1"]),
            per_position={
                field: torch.tensor([record[field] for record in v]).mean(0).tolist()
                for field in v[0]
            },
        )
        out[band]["mean"] = {
            k: sum(a) / len(a) for k, a in out[band]["per_position"].items()
        }
    return out


def windows(rows, count, rng):
    result = []
    for name, row in sorted(rows.items()):
        max_anchor = len(row["tokens"]) - backbone.CFG["ns"] - 1
        result.extend(
            (name, i)
            for i in rng.sample(range(row["prompt_len"], max_anchor + 1), count)
        )
    return result


def fit_loss(model, teacher, row, anchor, rep):
    n = backbone.CFG["ns"]
    prev = row["tokens"][anchor : anchor + n].cuda()
    with torch.no_grad():
        h_teacher, l_teacher = features(teacher, row, anchor, rep)
        target = target_logits(teacher, row, anchor)
    h, logits = features(model, row, anchor, rep)
    # Train on the union of both draft heads and target top-k. Mask repeats
    # so overlapping candidate lists do not multiply a token's probability.
    ids = (
        torch.cat(
            (
                logits.detach().topk(16).indices,
                l_teacher.topk(16).indices,
                target.topk(20).indices,
            ),
            dim=-1,
        )
        .sort(-1)
        .values
    )
    unique = torch.ones_like(ids, dtype=torch.bool)
    unique[:, 1:] = ids[:, 1:] != ids[:, :-1]
    with torch.no_grad():
        reference = (
            score(teacher, h_teacher, l_teacher, ids, prev)
            .masked_fill(~unique, -1e4)
            .softmax(-1)
        )
        p_target = target.gather(-1, ids).masked_fill(~unique, -1e4).softmax(-1)
    pred = score(model, h, logits, ids, prev).masked_fill(~unique, -1e4)
    soft = 0.7 * reference + 0.3 * p_target
    kl = F.kl_div(pred.log_softmax(-1), soft, reduction="batchmean")
    feature_loss = (
        h.float() - h_teacher.float()
    ).square().mean() / h_teacher.float().square().mean().clamp_min(1e-8)
    return kl + 0.2 * feature_loss


def export_draft(source, fit, destination):
    from scripts.ptqr_export_gptq import quant_pack

    record = json.loads((fit / "training.json").read_text())
    digest = hashlib.sha256((fit / "training.json").read_bytes()).hexdigest()
    if destination.is_dir():
        current = json.loads((destination / "ptqr.json").read_text())
        with (destination / "model.safetensors").open("rb") as exported:
            actual_sha = hashlib.file_digest(exported, "sha256").hexdigest()
        if current["weights_sha256"] != actual_sha:
            raise ValueError("The existing DFlash2 weights failed SHA-256 verification")
        if current["training_sha256"] != digest:
            raise ValueError(
                "Draft export exists with a different set of trained grids"
            )
        return
    state = torch.load(fit / "draft_final.pt", weights_only=True, mmap=True)
    base = load_file(source / "model.safetensors")
    config = json.loads((source / "config.json").read_text())
    quant = {
        "quant_method": "gptq",
        "bits": 8,
        "group_size": 128,
        "desc_act": False,
        "sym": True,
        "checkpoint_format": "gptq",
        "lm_head": False,
        "format": "gptq",
    }
    config["quantization_config"] = quant
    config["dflash_config"]["qwen4_hc_tap"] = record["tap_representation"]
    payload = dict(base)
    kinds = {}
    changes = {}
    for field in sorted(state):
        if not field.endswith(".scale"):
            continue
        trainer_name = field.removesuffix(".scale")
        name = (
            "candidate_selector.hidden_projection"
            if trainer_name == "hidden_projection"
            else trainer_name
        )
        data = state[trainer_name + ".weight"]
        scale = state[field].half()
        if not scale.isfinite().all() or (scale <= 0).any():
            raise ValueError(f"Invalid trained scales for {name}")
        codes = _weight_codes(data.unflatten(-1, (-1, 128)), scale.float(), (-127, 127))
        grid = (codes * scale.float().unsqueeze(-1)).flatten(-2)
        original = base[name + ".weight"].float().unflatten(-1, (-1, 128))
        initial_scale = (original.abs().amax(-1) / 127).clamp_min(2**-24).half()
        initial_codes = _weight_codes(original, initial_scale.float(), (-127, 127))
        changes[name] = {
            "codes": int((codes != initial_codes).sum()),
            "fp16_scales": int((scale != initial_scale).sum()),
        }
        if not (".self_attn." in name or ".mlp." in name):
            kinds[name] = "bf16_trained_grid"
            payload[name + ".weight"] = grid.bfloat16()
            initial = (initial_codes * initial_scale.float().unsqueeze(-1)).flatten(-2)
            changes[name]["bf16_values"] = int(
                (payload[name + ".weight"] != initial.bfloat16()).sum()
            )
            continue
        kinds[name] = "gptq_int8"
        payload.pop(name + ".weight")
        # Starting on the already projected grid preserves the learned scales
        # through the shared exporter's range-feasibility check.
        qw, qz, sc = quant_pack(grid, scale, 128)
        payload.update(
            {name + ".qweight": qw, name + ".qzeros": qz, name + ".scales": sc}
        )
    if len(kinds) != 47 or len(payload) != len(base) + 2 * 35:
        raise ValueError("Incomplete trained DFlash2 export")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "export"
        folder.mkdir()
        file = folder / "model.safetensors"
        save_file(payload, file, metadata={"format": "pt"})
        # Verify the physical payload for every fitted module by independently
        # reading GPTQ's LSB-first uint8 codes and zero-points from disk.
        with safe_open(file, "pt") as packed:
            for name, kind in kinds.items():
                tr = name.removeprefix("candidate_selector.")
                scale = state[tr + ".scale"].half()
                weights = state[tr + ".weight"].unflatten(-1, (-1, 128))
                expected = _weight_codes(weights, scale.float(), (-127, 127))
                if kind == "gptq_int8":
                    encoded = packed.get_tensor(name + ".qweight").t().contiguous()
                    codes = encoded.view(torch.uint8).to(torch.int16) - 128
                    assert torch.equal(codes, expected.flatten(-2).to(torch.int16)), (
                        name
                    )
                    assert torch.equal(
                        packed.get_tensor(name + ".scales").t(), scale
                    ), name
                    assert (packed.get_tensor(name + ".qzeros") == 0x7F7F7F7F).all(), (
                        name
                    )
                else:
                    ref = (
                        (expected * scale.float().unsqueeze(-1)).flatten(-2).bfloat16()
                    )
                    assert torch.equal(packed.get_tensor(name + ".weight"), ref), name
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (folder / "quantize_config.json").write_text(json.dumps(quant, indent=2) + "\n")
        with file.open("rb") as src:
            weights_hash = hashlib.file_digest(src, "sha256").hexdigest()
        summary = dict(
            source=record["source"],
            revision=record["revision"],
            training_sha256=digest,
            target_ptqr_sha256=record["cache"]["target_ptqr_sha256"],
            weights_sha256=weights_hash,
            trained_surfaces=kinds,
            changed_from_one_shot=changes,
            source_weights_sha256=record["source_weights_sha256"],
            dtype="GPTQ-INT8-W8A8-GS128",
            tap_representation=record["tap_representation"],
            physical_readback="35 GPTQ and 12 bf16 grids verified",
            heldout=record["heldout"],
        )
        (folder / "ptqr.json").write_text(json.dumps(summary, indent=2) + "\n")
        if (source / "LICENSE").exists():
            shutil.copyfile(source / "LICENSE", folder / "LICENSE")
        folder.rename(destination)
    print(f"Verified and exported the trained draft to {destination}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "source", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=32411)
    args = p.parse_args()
    if args.steps < 1:
        p.error("Use a positive step count")
    manifest = json.loads((args.cache / "manifest.json").read_text())
    if (
        hashlib.sha256((args.target / "ptqr.json").read_bytes()).hexdigest()
        != manifest["target_ptqr_sha256"]
    ):
        raise ValueError("Rollouts were collected from another target")
    if (
        hashlib.sha256((args.source / "config.json").read_bytes()).hexdigest()
        != manifest["draft_config_sha256"]
    ):
        raise ValueError("Rollouts were collected for another draft")
    with (args.source / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE_WEIGHTS_SHA256:
            raise ValueError("Draft weights differ from the pinned RadixArk release")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(
        cache=hashlib.sha256((args.cache / "manifest.json").read_bytes()).hexdigest(),
        steps=args.steps,
        seed=args.seed,
    )
    setting_path = args.out / "settings.json"
    if setting_path.is_file() and json.loads(setting_path.read_text()) != settings:
        raise ValueError("This work directory belongs to a different fit")
    if not setting_path.exists() and any(args.out.iterdir()):
        raise ValueError("Choose an empty directory for a new draft fit")
    setting_path.write_text(json.dumps(settings, indent=2) + "\n")
    if (args.out / "training.json").exists():
        export_draft(args.source, args.out, args.export)
        return
    teacher, spec = build(args.source, args.target)
    if spec["target_layer_ids"] != manifest["layers"]:
        raise ValueError("Draft taps and target captures differ")
    rows = {"train": {}, "eval": {}}
    for item in manifest["sequences"]:
        group = rows[item["split"]]
        path = args.cache / item["split"] / item["name"]
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != item["sha256"] or path.stem in group:
            raise ValueError(f"Invalid target trajectory: {path}")
        group[path.stem] = torch.load(path, weights_only=True, mmap=True)
    for split, group in rows.items():
        if len(group) != sum(manifest[split + "_sequences"]):
            raise ValueError(f"Missing {split} trajectories")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tune = windows(rows["train"], 1, rng)
    evaluation = windows(rows["eval"], 6, rng)
    with torch.no_grad():
        inside = []
        for name, anchor in evaluation:
            row = rows["eval"][name]
            truth = row["tokens"][anchor + 1 : anchor + 1 + backbone.CFG["ns"]].cuda()
            p = sampled_target(target_logits(teacher, row, anchor))
            inside.extend(p.gather(-1, truth[:, None])[:, 0].gt(0).tolist())
        alignment = sum(inside) / len(inside)
        if alignment < 0.95:
            raise ValueError(f"Target hidden states miss sampled tokens: {alignment}")
    layouts = {}
    for rep in ("mean", "mixed"):
        layouts[rep] = quality(teacher, rows["train"], tune, rep)
        print(
            "Native tap diagnostic",
            rep,
            json.dumps({k: v["mean"] for k, v in layouts[rep].items()}),
            flush=True,
        )

    def average(report, key):
        return sum(v["mean"][key] for v in report.values()) / len(report)

    rep = min(layouts, key=lambda name: average(layouts[name], "tv_served"))
    native = quality(teacher, rows["eval"], evaluation, rep)
    model, modules = quantize(teacher)
    one_shot = quality(model, rows["eval"], evaluation, rep)
    opt = torch.optim.Adam(
        [
            {"params": [m.weight for m in modules.values()], "lr": 1e-6},
            {"params": [m.scale for m in modules.values()], "lr": 3e-8},
        ],
        foreach=False,
    )
    selected_step = 0
    best = float("inf")
    train_report = []
    for step in range(args.steps):
        for layer in modules.values():
            layer.tau = anneal_tau(step, args.steps, 1.2, 0.3)
        band = "long" if step % 3 == 0 else "short"
        name = rng.choice([n for n in rows["train"] if n.startswith(band)])
        row = rows["train"][name]
        anchor = rng.randrange(
            row["prompt_len"], len(row["tokens"]) - backbone.CFG["ns"]
        )
        opt.zero_grad(set_to_none=True)
        loss = fit_loss(model, teacher, row, anchor, rep)
        if not loss.isfinite():
            raise ValueError("Nonfinite DFlash training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]],
            1.0,
            error_if_nonfinite=True,
        )
        opt.step()
        with torch.no_grad():
            for layer in modules.values():
                layer.scale.clamp_(min=2**-24)
        if (step + 1) % 10 == 0 or step + 1 == args.steps:
            for layer in modules.values():
                layer.tau = 0.0
            report = quality(model, rows["train"], tune, rep)
            criterion = average(report, "tv_served")
            train_report.append(
                dict(step=step + 1, loss=float(loss.detach()), tv=criterion)
            )
            print("Draft PTQR", train_report[-1], flush=True)
            if criterion < best:
                best, selected_step = criterion, step + 1
                state = {
                    name + "." + field: getattr(m, field).detach().cpu()
                    for name, m in modules.items()
                    for field in ("weight", "scale")
                }
                tmp = args.out / "draft.partial"
                torch.save(state, tmp)
                tmp.replace(args.out / "draft_final.pt")
    state = torch.load(args.out / "draft_final.pt", mmap=True, weights_only=True)
    with torch.no_grad():
        for name, m in modules.items():
            m.weight.copy_(state[name + ".weight"])
            m.scale.copy_(state[name + ".scale"])
            m.tau = 0.0
    fitted = quality(model, rows["eval"], evaluation, rep)
    output = dict(
        source="RadixArk/Qwen4-35B-A3B-Dflash2",
        revision="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7",
        source_weights_sha256=SOURCE_WEIGHTS_SHA256,
        cache=manifest,
        seed=args.seed,
        steps=args.steps,
        selected_step=selected_step,
        tap_representation=rep,
        training_layout_comparison=layouts,
        projection_replay=(
            "BF16 GS128 context, AITER CK per-channel query weights and "
            "per-token INT8 activations, TP4 partials"
        ),
        target_sample_inside_replayed_served_support=alignment,
        condition=(
            "Each mask is conditioned on the preceding target token. "
            "TV uses full target softmax and the served top-k=20, top-p=0.95. "
            "Serving measures the realized proposal histories."
        ),
        training_checkpoints=train_report,
        heldout=dict(bf16=native, one_shot=one_shot, ptqr=fitted),
    )
    tmp = args.out / "training.partial"
    tmp.write_text(json.dumps(output, indent=2) + "\n")
    tmp.replace(args.out / "training.json")
    export_draft(args.source, args.out, args.export)
    print(
        "Held-out",
        json.dumps(
            {
                k: {band: r["mean"] for band, r in v.items()}
                for k, v in output["heldout"].items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
