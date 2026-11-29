"""Capture on-policy target exit states for the Inkling-2-Mini DFlash2 PTQR.

Boots the deployed W4A8/int8-KV target offline (TP4, eager, deployed
additional-config and expert counts) and writes the draft trainer's cache
contract: one ``seqNNNNN.pt`` per sequence with ``tokens`` [T] and
``states`` [T-1, K, H] bf16 at the draft's ``target_layer_ids`` (the same
AttnRes partial-block taps the stock DSpark reads). Mirrors
scripts/calibrate_inkling2mini_dspark.py without its Markov-head extras.
"""

import argparse
import json
import os
from pathlib import Path

import torch


def enable_capture(worker, exits):
    from vllm.distributed import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() != 0:
        return
    holder = worker.get_model().get_language_model().model
    holder._set_aux_hidden_state_layers(tuple(exits))
    holder.ptqr_rows = []

    def capture(module, args, output):
        hidden, taps = output
        positions = args[0]
        holder.ptqr_rows.append(
            (
                positions.detach().cpu(),
                torch.stack([*taps], dim=1).to(torch.bfloat16).cpu(),
            )
        )
        return hidden

    holder.register_forward_hook(capture)


def save_sequence(worker, dest, tokens, exits):
    from vllm.distributed import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() != 0:
        return
    holder = worker.get_model().get_language_model().model
    positions, states = map(torch.cat, zip(*holder.ptqr_rows))
    if (
        not torch.equal(positions, torch.arange(len(tokens) - 1))
        or states.shape[1] != exits
        or not states.isfinite().all()
    ):
        raise ValueError(
            f"Incomplete target state sequence: {positions.shape} {states.shape}"
        )
    tmp = dest.with_suffix(".tmp")
    torch.save(dict(tokens=tokens, states=states), tmp)
    tmp.replace(dest)
    holder.ptqr_rows.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "draft", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--output-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=17011)
    parser.add_argument(
        "--additional-config",
        default="{}",
        help="Serving additional-config overlay, so the capture runs under the "
        "deployed numerics",
    )
    parser.add_argument("--expert-rank-counts", type=int, nargs="+")
    args = parser.parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from tokenizers import Tokenizer

    from vllm import LLM, SamplingParams

    exits = json.loads((args.draft / "config.json").read_text())["dflash_config"][
        "target_layer_ids"
    ]
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    corpus = [json.loads(line)["text"] for line in args.corpus.read_text().splitlines()]
    if args.count > len(corpus):
        raise ValueError("Each capture needs a distinct input")
    args.output.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=4,
        max_num_seqs=12,
        max_model_len=args.context + 512,
        max_num_batched_tokens=1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        load_format="ais",
        kv_cache_dtype="int8_block_g128",
        block_size=16,
        dtype="float16",
        tokenizer_mode="inkling",
        limit_mm_per_prompt={"image": 0},
        additional_config={
            "inkling2_rank_cache": False,
            **json.loads(args.additional_config),
        },
        **(
            {"expert_rank_counts": args.expert_rank_counts}
            if args.expert_rank_counts
            else {}
        ),
    )
    llm.collective_rpc(enable_capture, args=(exits,))
    for i in range(args.count):
        index = args.start_index + i
        dest = args.output / f"seq{index:05d}.pt"
        if dest.exists():
            continue
        text = "\n\n".join(corpus[i :: args.count])
        ids = tokenizer.encode(text, add_special_tokens=False).ids[: args.context - 128]
        msg = (
            "Explain the main ideas in this material and give one concrete example.\n\n"
            + tokenizer.decode(ids)
        )
        reply = llm.chat(
            [{"role": "user", "content": msg}],
            sampling_params=SamplingParams(
                temperature=1,
                seed=args.seed + index,
                max_tokens=args.output_tokens,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )[0]
        tokens = torch.tensor(
            list(reply.prompt_token_ids) + list(reply.outputs[0].token_ids)
        )
        llm.collective_rpc(save_sequence, args=(dest, tokens, len(exits)))
        print(f"Saved sequence {index} with {len(tokens)} tokens", flush=True)


if __name__ == "__main__":
    main()
