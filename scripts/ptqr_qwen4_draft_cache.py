# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect actual Qwen4 W4 target states and on-policy tokens for DFlash2 PTQR."""

import argparse
import hashlib
import json
import random
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import torch


def start_capture(wrapper, *, start, end, layers):
    from vllm.distributed import get_tensor_model_parallel_rank

    target = wrapper.language_model.model
    if target.use_hc_sequence_parallel:
        raise ValueError("Use replicated token rows for offline capture")
    if get_tensor_model_parallel_rank() != 0:
        return False
    h = target.config.hidden_size
    state = target.embed_tokens.weight.new_empty(
        (end - start, 2 * len(layers) + 1, h), dtype=torch.float16
    )
    seen = torch.zeros(state.shape[:2], device="cuda", dtype=torch.bool)
    handles = []
    frame = {}

    def indices(module, args, kwargs):
        pos = kwargs["positions"] if "positions" in kwargs else args[1]
        if pos.ndim == 2:
            pos = pos[0]
        take = torch.where((pos >= start) & (pos < end))[0]
        frame["take"], frame["out"] = take, pos[take].long() - start

    def store(values, column):
        idx = frame["out"]
        state[idx, column] = values.to(state.dtype)
        seen[idx, column] = True

    def tap(layer, args, output, *, slot, following):
        residual, mlp, injection = (t[frame["take"]] for t in output)
        if not len(residual):
            return
        materialized = layer.mlp_hyper_connection.combine(residual, mlp, injection)
        uniform = materialized.unflatten(-1, (target.config.hc_count, h)).mean(-2)
        store(uniform, slot)
        # Some Qwen4 trainers tap the following block's learned HC mixer.
        # Capture both representations and establish the release's convention
        # using its unquantized draft on independent target rollouts.
        _, mixed, _ = following.attn_hyper_connection.mix(materialized)
        store(mixed, len(layers) + slot)

    def finish_hidden(module, args, output):
        store(output[frame["take"]], 2 * len(layers))

    # The inner decoder's support_torch_compile wrapper calls forward directly
    # in eager mode. The multimodal root takes the same positions, returns the
    # actual LM-head input and dispatches standard PyTorch hooks.
    handles.append(wrapper.register_forward_pre_hook(indices, with_kwargs=True))
    for slot, layer_id in enumerate(layers):
        handles.append(
            target.layers[layer_id].register_forward_hook(
                partial(tap, slot=slot, following=target.layers[layer_id + 1])
            )
        )
    handles.append(wrapper.register_forward_hook(finish_hidden))
    target._draft_calibration = (state, seen, handles)
    return True


def save_capture(wrapper, *, tokens, first, prompt_len, path):
    from vllm.distributed import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() != 0:
        return 0
    target = wrapper.language_model.model
    state, seen, handles = target._draft_calibration
    for handle in handles:
        handle.remove()
    del target._draft_calibration
    # Generation emits the last token after its predecessor's forward pass.
    count = len(tokens) - 1 - first
    if not seen[:count].all():
        raise ValueError(f"Missing target hidden states for {path}")
    splits = (state.shape[1] - 1) // 2
    values = state[:count].cpu()
    row = dict(
        tokens=torch.tensor(tokens, dtype=torch.long),
        first=first,
        prompt_len=prompt_len,
        mean=values[:, :splits].contiguous(),
        mixed=values[:, splits : 2 * splits].contiguous(),
        final=values[:, -1].contiguous(),
    )
    tmp = Path(path).with_suffix(".partial")
    torch.save(row, tmp)
    tmp.replace(path)
    return count


def prompts(tokenizer, docs, limit, rng):
    parts, count = [], 0
    order = list(docs)
    rng.shuffle(order)
    for text in order:
        parts.append(text)
        count += len(tokenizer.encode(text, add_special_tokens=False))
        if count >= limit + 256:
            break
    if count < limit:
        raise ValueError("Need more text in the calibration split")
    messages = [
        {
            "role": "system",
            "content": "Read the reference material and answer precisely.",
        },
        {
            "role": "user",
            "content": "\n\n".join(parts)
            + "\n\nSummarize the final passage and explain three details.",
        },
    ]
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, reasoning_effort="off"
    )
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    cut = len(ids) - limit
    if cut < 0:
        raise ValueError("Chat prompt is too short")
    mid = limit // 2
    return ids[:mid] + ids[mid + cut :]


def main():
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft_source", "corpus", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=38217)
    p.add_argument("--generated", type=int, default=128)
    args = p.parse_args()
    if args.generated < 32:
        p.error("Capture at least 32 on-policy generation positions")
    cfg = json.loads((args.draft_source / "config.json").read_text())
    target_fit = (args.target / "ptqr.json").read_bytes()
    fits = json.loads(target_fit)
    for frontend in ("engram", "vision"):
        manifest = args.target / (frontend + ".json")
        if not manifest.is_file() or hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest() != fits.get(frontend + "_sha256"):
            p.error(f"Target {frontend} does not match the decoder's PTQR fit")
    layers = cfg["dflash_config"]["target_layer_ids"]
    window = int(cfg["sliding_window"])
    text = args.corpus.read_bytes()
    docs = list(
        dict.fromkeys(
            t for line in text.splitlines() if (t := json.loads(line)["text"].strip())
        )
    )
    # Reserve target PTQR documents and separate the draft validation documents.
    docs = docs[fits["calibration"]["train_docs"] + fits["calibration"]["eval_docs"] :]
    pivot = 2 * len(docs) // 3
    splits = {"train": docs[:pivot], "eval": docs[pivot:]}
    # A checkpoint digest alone cannot distinguish captures from the earlier
    # unordered wide-cache attention backend.
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx908

        chronological_qsa = on_gfx908()
    else:
        chronological_qsa = False
    settings = dict(
        qsa_selection=(
            "score_then_earlier_block_in_causal_order"
            if chronological_qsa
            else "backend_default"
        ),
        target_ptqr_sha256=hashlib.sha256(target_fit).hexdigest(),
        draft_config_sha256=hashlib.sha256(
            (args.draft_source / "config.json").read_bytes()
        ).hexdigest(),
        corpus_sha256=hashlib.sha256(text).hexdigest(),
        seed=args.seed,
        generated=args.generated,
        layers=layers,
        window=window,
        sampling=dict(temperature=1.0, top_p=0.95, top_k=20),
        contexts=[4096, 32768],
        train_sequences=[12, 4],
        eval_sequences=[4, 2],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    info = args.out / "capture.json"
    if info.exists() and json.loads(info.read_text()) != settings:
        p.error("Capture settings differ from the existing directory")
    info.write_text(json.dumps(settings, indent=2) + "\n")
    llm = LLM(
        model=str(args.target),
        tensor_parallel_size=4,
        max_num_seqs=16,
        max_model_len=34816 + args.generated,
        max_num_batched_tokens=4096,
        block_size=16,
        dtype="float16",
        kv_cache_dtype="int8_block_g128",
        mamba_ssm_cache_dtype="float32",
        engram_config={"cpu_offload": True},
        mm_encoder_tp_mode="data",
        trust_remote_code=True,
        tokenizer_mode="qwen4",
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.84,
    )
    tok = llm.get_tokenizer()
    rng = random.Random(args.seed)
    sampled = []
    for split in ("train", "eval"):
        group = args.out / split
        group.mkdir(exist_ok=True)
        for band, number, length in zip(
            ("short", "long"), settings[split + "_sequences"], settings["contexts"]
        ):
            for index in range(number):
                n = length + rng.randrange(512)
                ids = prompts(tok, splits[split], n, rng)
                seed = rng.randrange(2**31)
                dest = group / f"{band}-{index:02d}.pt"
                sampled.append(
                    dict(
                        split=split,
                        name=dest.name,
                        prompt_tokens=n,
                        seed=seed,
                        prompt_sha256=hashlib.sha256(
                            torch.tensor(ids, dtype=torch.int32).numpy().tobytes()
                        ).hexdigest(),
                    )
                )
                if dest.exists():
                    old = torch.load(dest, weights_only=True, mmap=True)
                    if (
                        old["prompt_len"] != n
                        or old["first"] != n - window
                        or old["tokens"][:n].tolist() != ids
                        or len(old["tokens"]) != n + args.generated
                    ):
                        raise ValueError(f"Existing trajectory differs: {dest}")
                    with dest.open("rb") as f:
                        sampled[-1]["sha256"] = hashlib.file_digest(
                            f, "sha256"
                        ).hexdigest()
                    continue
                first = n - window
                flags = llm.apply_model(
                    partial(
                        start_capture,
                        start=first,
                        end=n + args.generated,
                        layers=layers,
                    )
                )
                if sum(flags) != 1:
                    raise RuntimeError("Expected exactly one capture rank")
                (result,) = llm.generate(
                    [{"prompt_token_ids": ids}],
                    SamplingParams(
                        max_tokens=args.generated,
                        ignore_eos=True,
                        seed=seed,
                        **settings["sampling"],
                    ),
                    use_tqdm=False,
                )
                chosen = result.outputs[0].token_ids
                assert len(chosen) == args.generated
                llm.apply_model(
                    partial(
                        save_capture,
                        tokens=ids + list(chosen),
                        first=first,
                        prompt_len=n,
                        path=str(dest),
                    )
                )
                with dest.open("rb") as f:
                    sampled[-1]["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
                print(f"Captured {split} {dest.name} at {n} tokens", flush=True)
    tmp = args.out / "manifest.partial"
    tmp.write_text(json.dumps(dict(**settings, sequences=sampled), indent=2) + "\n")
    tmp.replace(args.out / "manifest.json")


if __name__ == "__main__":
    main()
