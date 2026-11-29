#!/usr/bin/env python3
"""Inkling-2-Mini DFlash2 draft PTQR training (port of ptqr_train_draft_flint_ptqr.py).

Same program: student = dense draft with the deployed quantization in the loop
(G128 PTQR linears + per-token round act quant), teacher = frozen bf16 copy,
CE + candidate-KLD on cached target exit states. Differences from the Flint
draft: hidden 2304 / inter 6912 / vocab 201024 / rope 1e4 / mask 200056 /
block 8 (ns 7) / 4 exit layers [5, 23, 41, 48] (cache from
scripts/calibrate_inkling2mini_dflash2.py); embed/unembed/embed_norm come from
the bf16 source target and the query embeddings pass through embed_norm as the
serving path does. Two corrections to the inherited program, verified against
the served drafter's recorded backbone (cos 0.996): the block is non-causal
within itself (is_causal=false), and the loss anchors on the token at the first
block position and scores the final exit (serving semantics), not layer 0.

Every nn.Linear trains PTQR (fc included); the EXPORT decides which surfaces
deploy quantized -- the 35 attention/MLP linears go GPTQ, the conv
kernel_projections / fc / selector hidden_projection keep bf16 masters on the
trained grid, and codebooks / base kernels are never quantized.
Usage:
  PYTHONPATH=scripts:. .venv/bin/python scripts/ptqr_train_draft_inkling_ptqr.py \
      --steps 60 --lr 1e-5 --out ~/models/inkling_dflash2_ptqr_r1
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import ptqr_train_draft as D  # noqa: E402
from ptqr_train_draft import CFG, DraftModel, RMSNorm  # noqa: E402
from ptqr_train_target import PTQRLinear, anneal_tau, attach_weight_sgd_hooks  # noqa: E402

DRAFT = os.path.expanduser("~/models/Inkling-2-Mini-DFlash2")
TARGET = os.path.expanduser("~/models/Inkling-2-Mini-source")
with open(f"{DRAFT}/config.json") as _f:
    _tcfg = json.load(_f)
_dfl = _tcfg["dflash_config"]
EXITS = len(_dfl["target_layer_ids"])
# GS128 at TP4 needs every row-parallel input slice in whole 128-groups; the
# MLP intermediate 6912 gives 1728 per rank (13.5 groups), so the MLP is
# zero-padded to a multiple of 4 x 128 (7168): gate/up gain zero rows and
# down_proj zero columns, which leaves the math unchanged.
INTER = int(_tcfg["intermediate_size"])
INTER_PADDED = -(-INTER // 512) * 512
PAD_GROUPS = (INTER_PADDED - INTER) // 128
CFG.update(
    hidden=_tcfg["hidden_size"],
    inter=INTER_PADDED,
    heads=_tcfg["num_attention_heads"],
    kv_heads=_tcfg["num_key_value_heads"],
    hd=_tcfg["head_dim"],
    layers=_tcfg["num_hidden_layers"],
    window=_tcfg["sliding_window"],
    eps=_tcfg["rms_norm_eps"],
    vocab=_tcfg["vocab_size"],
    taps=_dfl["conv_kernel_size"],
    group=_dfl["conv_group_size"],
    ns=_dfl["block_size"] - 1,
    mask_token=_dfl["mask_token_id"],
    rope=_tcfg["rope_parameters"]["rope_theta"],
    exits=EXITS,
    block_causal=bool(_tcfg.get("is_causal", True)),
    head_exit=-1,
)
D.DRAFT_DIR = DRAFT


def load_target_tables():
    """Embed / unembed / embed_norm from the bf16 source checkpoint (what the
    export carries; deployed serving applies its own int8 gather / W8A8)."""
    from safetensors import safe_open

    names = (
        "model.llm.embed.weight",
        "model.llm.unembed.weight",
        "model.llm.embed_norm.weight",
    )
    out = {}
    with safe_open(
        f"{TARGET}/model-00001-of-00001.safetensors", framework="pt", device="cpu"
    ) as sf:
        for name in names:
            out[name] = sf.get_tensor(name).to(torch.bfloat16)
    return (
        out["model.llm.embed.weight"],
        out["model.llm.unembed.weight"],
        out["model.llm.embed_norm.weight"],
    )


def load_padded_draft(model):
    from safetensors.torch import load_file

    sd = dict(load_file(f"{DRAFT}/model.safetensors"))
    for src, dst in (
        ("candidate_selector.hidden_projection.weight", "hidden_projection.weight"),
        ("candidate_selector.predecessor_codebook", "predecessor_codebook"),
        ("candidate_selector.successor_codebook", "successor_codebook"),
    ):
        if src in sd:
            sd[dst] = sd.pop(src)
    pad = INTER_PADDED - INTER
    for name in list(sd):
        if pad and (".mlp.gate_proj." in name or ".mlp.up_proj." in name):
            sd[name] = torch.nn.functional.pad(sd[name], (0, 0, 0, pad))
        elif pad and ".mlp.down_proj." in name:
            sd[name] = torch.nn.functional.pad(sd[name], (0, pad))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [
        m
        for m in missing
        if not m.startswith(("lm_head_weight", "embed.weight", "mask_embedding"))
    ]
    assert not missing, f"missing: {missing[:6]}"
    assert not unexpected, f"unexpected: {unexpected[:6]}"
    return model


def build_model(embed, lm, embed_norm_w):
    m = load_padded_draft(DraftModel(embed, lm))
    norm = RMSNorm(CFG["hidden"])
    with torch.no_grad():
        norm.weight.copy_(embed_norm_w.float())
    norm.weight.requires_grad_(False)
    m.embed_norm = norm
    return m


def quantize_model_(m, group=128):
    replaced = {}
    for name, mod in list(m.named_modules()):
        for cn, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear) and child.weight.dim() == 2:
                pq = PTQRLinear(child.weight, group=group)
                pq.tau = 0.0
                setattr(mod, cn, pq)
                replaced[f"{name}.{cn}" if name else cn] = pq
    return replaced


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--group", type=int, default=128)
    p.add_argument("--probe_every", type=int, default=8)
    p.add_argument("--temp_start", type=float, default=0.001)
    p.add_argument("--temp_end", type=float, default=0.001)
    p.add_argument(
        "--cache", default=os.path.expanduser("~/models/inkling_dflash2_cache")
    )
    p.add_argument(
        "--out", default=os.path.expanduser("~/models/inkling_dflash2_ptqr_r1")
    )
    p.add_argument("--eval-probes", type=int, default=64)
    p.add_argument(
        "--device",
        default="cuda:0",
        help="Training device; cpu works (pure-torch fake quant) when the GPUs "
        "are busy",
    )
    args = p.parse_args()
    dev = torch.device(args.device)
    if dev.type == "cpu":
        # Zen2 has no bf16 GEMM path; fp32 is a lossless upcast of the bf16
        # teacher weights and runs an order of magnitude faster.
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    t_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    embed, lm, embed_norm_w = load_target_tables()
    teacher = build_model(embed, lm, embed_norm_w).to(t_dtype).to(dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    student = build_model(embed, lm, embed_norm_w).to(dev)
    replaced = quantize_model_(student, group=args.group)
    if PAD_GROUPS:
        for pq in replaced.values():
            # Zero-padded rows/columns form all-zero groups: any nonzero scale
            # reproduces them, and the 1e-8 floor underflows to 0 in fp16 (0/0).
            with torch.no_grad():
                zero = (
                    pq.weight.detach()
                    .abs()
                    .reshape(pq.scale.shape[0], -1, pq.group)
                    .amax(-1)
                    == 0
                )
                pq.scale[zero] = 1.0
    import types as _types

    for pq in replaced.values():
        _f = pq.forward

        def _fwd(self, x, _f=_f):
            return _f(x.to(self.weight.dtype)).to(x.dtype)

        pq.forward = _types.MethodType(_fwd, pq)
    n_hook = attach_weight_sgd_hooks(replaced, args.lr, args.lr)
    print(
        f"student: {len(replaced)} PTQR linears, {n_hook} SGD hooks "
        f"(cfg hidden={CFG['hidden']} inter={INTER}->{INTER_PADDED} "
        f"vocab={CFG['vocab']} exits={EXITS} ns={CFG['ns']} group={args.group})",
        flush=True,
    )
    cache = sorted(glob.glob(f"{args.cache}/seq*.pt"))
    print(f"cache: {len(cache)} sequences", flush=True)
    assert cache, "run scripts/calibrate_inkling2mini_dflash2.py first"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def probes(d, tau):
        """Teacher/student top-1 on the first drafted position at sampled
        anchors: returns (agree_count, total, mean teacher rank of student top-1)."""
        tokens, states = d["tokens"].to(dev), d["states"].to(dev)
        C = states.shape[0]
        agree = total = 0
        for pos in range(64, C - 2, max(args.probe_every, (C - 64) // 8)):
            toks = torch.full(
                (1 + CFG["ns"],), CFG["mask_token"], dtype=torch.long, device=dev
            )
            toks[0] = tokens[pos + 1]
            ctx = states[: pos + 1]
            ctx_t = [ctx[:, i, :].unsqueeze(1).to(t_dtype) for i in range(EXITS)]
            ctx_s = [ctx[:, i, :].unsqueeze(1).to(torch.float32) for i in range(EXITS)]
            with torch.no_grad():
                for pq in replaced.values():
                    pq.tau = tau
                _, _, t_info = teacher(toks, ctx_t)
                _, _, s_info = student(toks, ctx_s)
            agree += int(t_info[-1][0][0, 0] == s_info[-1][0][0, 0])
            total += 1
            if total >= args.eval_probes:
                break
        return agree, total

    step = 0
    si = 0
    while step < args.steps:
        d = torch.load(cache[si % len(cache)], weights_only=True)
        si += 1
        tokens, states = d["tokens"].to(dev), d["states"].to(dev)
        C = states.shape[0]
        tau = anneal_tau(step, args.steps, args.temp_start, args.temp_end)
        for pq in replaced.values():
            pq.tau = tau
        positions = list(range(64, C - 2, args.probe_every))
        losses = []
        for pos in positions:
            # Serving anchors the block on the token sampled for position
            # pos+1 (the first slot after the context) and drafts pos+2..;
            # the trainer scores the final exit (the hidden serving feeds
            # the head), not the first layer's.
            anchor = tokens[pos + 1]
            toks = torch.full(
                (1 + CFG["ns"],), CFG["mask_token"], dtype=torch.long, device=dev
            )
            toks[0] = anchor
            ctx = states[: pos + 1]  # [C', exits, H]
            ctx_t = [ctx[:, i, :].unsqueeze(1).to(t_dtype) for i in range(EXITS)]
            ctx_s = [ctx[:, i, :].unsqueeze(1).to(torch.float32) for i in range(EXITS)]
            with torch.no_grad():
                _, _, t_info = teacher(toks, ctx_t)
            _, _, s_info = student(toks, ctx_s)
            truth = tokens[pos + 2]
            t_topi, t_sc = t_info[-1]
            s_topi, s_sc = s_info[-1]
            s_hit = s_topi[0] == truth
            if s_hit.any():
                j = s_hit.nonzero().flatten()[0]
                ce = -F.log_softmax(s_sc[0].float(), -1)[j]
            else:
                ce = s_sc[0].float().mean() * 0.0
            t_dense = torch.full(
                (CFG["vocab"],), float("-inf"), device=dev, dtype=torch.float32
            )
            s_dense = torch.full(
                (CFG["vocab"],), float("-inf"), device=dev, dtype=torch.float32
            )
            t_dense[t_topi[0]] = t_sc[0].float()
            s_dense[s_topi[0]] = s_sc[0].float()
            both = torch.isfinite(t_dense) & torch.isfinite(s_dense)
            if both.any():
                tp = F.softmax(t_dense[both], -1)
                slp = F.log_softmax(s_dense[both], -1)
                kl = F.kl_div(slp, tp, reduction="sum")
            else:
                kl = s_sc[0].float().sum() * 0.0
            losses.append(ce + 2.0 * kl)
            if len(losses) >= 8:
                break
        loss = torch.stack(losses).mean()
        loss.backward()
        for pq in replaced.values():
            if pq.weight.grad is not None:
                with torch.no_grad():
                    g = pq.weight.grad
                    gn = g.norm()
                    if gn > 1.0:
                        g = g / gn
                    pq.weight.data.add_(-args.lr * g.float().to(pq.weight.dtype))
                    pq.weight.grad = None
        if step % 5 == 0:
            print(f"step {step} tau {tau:.4f} loss {loss.item():.4f}", flush=True)
        if step > 0 and step % 20 == 0:
            torch.save(student.state_dict(), out_dir / f"draft_step{step}.pt")
        step += 1
    torch.save(student.state_dict(), out_dir / "draft_final.pt")
    for tag, ck in (("cache-last", cache[-1]),):
        d = torch.load(ck, weights_only=True)
        a, n = probes(d, 0.0)
        print(f"eval {tag}: student/teacher top-1 agree {a}/{n}", flush=True)
    print("INKLING DFLASH2 DRAFT TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
