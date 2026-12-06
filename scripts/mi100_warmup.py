#!/usr/bin/env python3
"""Warm a serving recipe at every request count before it takes real traffic.

Wait for ``/health``, then answer a short request set at each concurrency from 1
to ``--max-concurrency`` in both greedy and recipe sampling, and finally a prompt
longer than one prefill chunk. Kernels and graphs that a stack prepares lazily
at a shape's first use are thereby exercised before the first real request at
that count pays for them. Each step prints one JSON line with its wall time; the
last line summarises the pass. The pass is also a probe: run it twice and the
first pass's times are the cold first-request latencies a warm-up removes.

Standard library only, so any recipe's Python can run it.
"""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FILLER = "The quick brown fox jumps over the lazy dog while the river runs past the old mill. "
FILLER_TOKENS = 17
MODES = {
    "greedy": {"temperature": 0},
    "sampled": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
}


def api_key(args) -> str:
    if args.api_key_env:
        import os

        return os.environ.get(args.api_key_env, "")
    if args.api_key_file:
        with open(args.api_key_file) as source:
            return source.read().strip()
    return ""


def wait_for_health(args, headers) -> None:
    deadline = time.time() + args.timeout
    url = f"http://{args.host}:{args.port}/health"
    while True:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=5
            ) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        if time.time() > deadline:
            sys.exit(f"server not healthy after {args.timeout} s")
        time.sleep(2)


def chat(args, headers, body) -> None:
    request = urllib.request.Request(
        f"http://{args.host}:{args.port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        response.read()


def emit(record: dict) -> None:
    print(json.dumps(record), flush=True)


def run_step(args, headers, label, bodies) -> float:
    start = time.time()
    with ThreadPoolExecutor(len(bodies)) as pool:
        list(pool.map(lambda body: chat(args, headers, body), bodies))
    seconds = time.time() - start
    emit({"step": label, "requests": len(bodies), "seconds": round(seconds, 3)})
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-file")
    parser.add_argument("--api-key-env", help="read the key from this environment variable")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument(
        "--long-prompt-tokens",
        type=int,
        default=0,
        help="length of the chunked-prefill prompt; 0 = one chunk plus 10 %",
    )
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument(
        "--mode",
        choices=("full", "long-only"),
        default="long-only",
        help="'long-only' (default) sends only the chunked-prefill prompt: on MI100 "
        "the per-concurrency steps are already warm after graph capture, and the "
        "first >chunk prompt otherwise pays ~5.7 s of sparse-prefill JIT compiles",
    )
    args = parser.parse_args()

    key = api_key(args)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    started = time.time()
    wait_for_health(args, headers)
    health_seconds = time.time() - started

    total = 0.0
    if args.mode == "full":
        for count in range(1, args.max_concurrency + 1):
            for mode, sampling in MODES.items():
                bodies = [
                    {
                        "model": args.model,
                        "max_tokens": args.max_tokens,
                        "ignore_eos": True,
                        **sampling,
                        "messages": [
                            {"role": "user", "content": f"Count from {i} to {i + 40}."}
                        ],
                    }
                    for i in range(count)
                ]
                total += run_step(args, headers, f"c{count}-{mode}", bodies)

    long_tokens = args.long_prompt_tokens or math.ceil(args.prefill_chunk * 1.1)
    prompt = FILLER * math.ceil(long_tokens / FILLER_TOKENS) + "Summarise this."
    for mode, sampling in MODES.items():
        total += run_step(
            args,
            headers,
            f"long-{mode}",
            [
                {
                    "model": args.model,
                    "max_tokens": 16,
                    "ignore_eos": True,
                    **sampling,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ],
        )

    emit(
        {
            "warmup_seconds": round(time.time() - started, 1),
            "health_wait_seconds": round(health_seconds, 1),
            "request_seconds": round(total, 1),
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
