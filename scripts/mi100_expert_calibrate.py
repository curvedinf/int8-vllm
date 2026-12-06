#!/usr/bin/env python3
"""Balance expert counts across the cards before serving: boot, measure, plan.

With expert parallelism each rank owns whole experts. Under a fixed power
budget the cards run at different loaded clocks once hot, so the even split
makes the group wait on the slowest rank. This driver boots the recipe's
server with expert parallelism at a trial split, drives it to its hot steady
state, sends a calibration prompt set, reads each rank's expert GEMM time
(VLLM_HY4_EXPERT_HIST_TIMING=1), fits per-rank speeds, re-plans the counts
with scripts/mi100_expert_balance.py and repeats until the ranks' expert
time is balanced within --tolerance. The result is cached under
~/.cache/vllm/expert_balance/ and the launcher boots with it.

    scripts/mi100_expert_calibrate.py --recipe qwen4 --model <dir> \
        --served-name qwen4-35b-a3b [--prompts prompts.json] [--iterations 2]

--prompts is a JSON list of strings, or {"prompts": [...]} (each item may
also be {"prompt": "..."}). Without it a filler prompt is used, which is
NOT representative routing: pass real prompts for a production split.
--if-missing exits 0 at once when the cache already holds a split.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BALANCE = ROOT / "scripts/mi100_expert_balance.py"
FILLER = (
    "The quick brown fox jumps over the lazy dog while the river runs past "
    "the old mill and the keeper counts the sacks of grain in the barn. "
)
EXPERT_COUNT_KEYS = ("num_experts", "num_routed_experts", "n_routed_experts")


def sensors():
    out = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        dev = card / "device"
        try:
            if (dev / "device").read_text().strip() != "0x738c":
                continue
            hw = next(dev.glob("hwmon/hwmon*"))
            out.append(round(int((hw / "temp1_input").read_text()) / 1000, 1))
        except (OSError, StopIteration, ValueError):
            continue
    return out


def num_experts(model_dir):
    """Routed expert count from config.json (top level or text_config)."""
    config = json.loads((Path(model_dir) / "config.json").read_text())
    for section in (config, config.get("text_config", {})):
        for key in EXPERT_COUNT_KEYS:
            if isinstance(section.get(key), int):
                return section[key]
    sys.exit(f"no routed expert count in {model_dir}/config.json")


def cached(model, tp):
    return subprocess.run(
        [
            sys.executable,
            str(BALANCE),
            "show",
            "--model",
            model,
            "--tp",
            str(tp),
            "--counts-only",
        ],
        capture_output=True,
        text=True,
    )


def http_json(url, body, timeout):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


def wait_health(host, port, timeout):
    deadline = time.time() + timeout
    url = f"http://{host}:{port}/health"
    while True:
        try:
            if http_json(url, None, 5)[0] == 200:
                return
        except (urllib.error.URLError, OSError):
            pass
        if time.time() > deadline:
            sys.exit(f"server not healthy after {timeout:.0f} s")
        time.sleep(3)


def run_round(args, prompts):
    def chat(prompt):
        http_json(
            f"http://{args.host}:{args.port}/v1/chat/completions",
            {
                "model": args.served_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": 0,
            },
            args.timeout,
        )

    start = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(chat, prompts))
    return time.time() - start


def read_ranks(prefix):
    files = sorted(
        Path(prefix).parent.glob(Path(prefix).name + ".rank*.json"),
        key=lambda p: int(p.name.rsplit("rank", 1)[1].split(".")[0]),
    )
    return [json.loads(f.read_text()) for f in files]


def start_server(args, counts):
    env = dict(os.environ)
    env.update(
        MI100_RECIPE=args.recipe,
        MI100_EP="1",
        EXPERT_RANK_COUNTS=" ".join(str(c) for c in counts),
        VLLM_HY4_EXPERT_HIST=str(args.workdir / "hist.json"),
        VLLM_HY4_EXPERT_HIST_EVERY="40",
        VLLM_HY4_EXPERT_HIST_TIMING="1",
    )
    for f in args.workdir.glob("hist.json.rank*.json"):
        f.unlink()
    subprocess.run([str(ROOT / "scripts/mi100-serve.sh"), "start"], env=env, check=True)
    wait_health(args.host, args.port, args.boot_timeout)


def stop_server(args):
    subprocess.run(
        [str(ROOT / "scripts/mi100-serve.sh"), "stop"],
        env=dict(os.environ, MI100_RECIPE=args.recipe),
        check=True,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        busy = subprocess.run(
            ["pgrep", "-f", "[V]LLM::"], capture_output=True, text=True
        ).stdout.strip()
        if not busy:
            return
        time.sleep(2)
    sys.exit("workers still alive 120 s after stop")


def load_prompts(args):
    if not args.prompts:
        print(
            "WARNING: no --prompts; filler routing is not representative",
            file=sys.stderr,
        )
        return [FILLER * args.filler_repeat] * args.concurrency
    data = json.loads(Path(args.prompts).read_text())
    if isinstance(data, dict):
        data = data["prompts"]
    out = [item["prompt"] if isinstance(item, dict) else item for item in data]
    while len(out) < args.concurrency:
        out += out
    return out


def precondition(args, prompts):
    """Drive the cards to their hot steady state (clock steps follow edge temp)."""
    previous = None
    for round_no in range(1, args.precondition_rounds + 1):
        seconds = run_round(args, prompts)
        temps = sensors()
        hottest = max(temps) if temps else float("nan")
        stable = previous is not None and hottest - previous < 0.5
        print(
            json.dumps(
                {
                    "precondition_round": round_no,
                    "seconds": round(seconds, 1),
                    "edge_c": temps,
                    "stable": stable,
                }
            ),
            flush=True,
        )
        if round_no >= 3 and stable:
            return
        previous = hottest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--model", required=True, help="model dir (cache key)")
    parser.add_argument("--tp", type=int, default=int(os.environ.get("TPS", 4)))
    parser.add_argument("--served-name", default=os.environ.get("SERVED_NAME"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8020)))
    parser.add_argument("--prompts", help="JSON prompt set for calibration")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--filler-repeat", type=int, default=400)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1.03)
    parser.add_argument("--weights", default="0.73,0.27")
    parser.add_argument("--precondition-rounds", type=int, default=12)
    parser.add_argument("--boot-timeout", type=float, default=3600.0)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--if-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.served_name is None:
        sys.exit("--served-name (or SERVED_NAME) is required")
    if not 0 < args.tolerance <= 1.3:
        sys.exit("--tolerance must be in (0, 1.3]")
    if args.if_missing and cached(args.model, args.tp).returncode == 0:
        print("expert split cached; nothing to calibrate")
        return
    digest = hashlib.sha256(
        (Path(args.model) / "config.json").read_bytes()
    ).hexdigest()[:12]
    args.workdir = (
        Path(
            os.environ.get(
                "VLLM_EXPERT_BALANCE_CACHE", Path.home() / ".cache/vllm/expert_balance"
            )
        )
        / f"calibration-{digest}-tp{args.tp}"
    )
    args.workdir.mkdir(parents=True, exist_ok=True)
    experts = num_experts(args.model)
    base, rem = divmod(experts, args.tp)
    counts = [base + (1 if r < rem else 0) for r in range(args.tp)]
    prompts = load_prompts(args)

    for iteration in range(1, args.iterations + 1):
        print(json.dumps({"iteration": iteration, "counts": counts}), flush=True)
        if args.dry_run:
            return
        start_server(args, counts)
        try:
            precondition(args, prompts)
            for f in args.workdir.glob("hist.json.rank*.json"):
                f.unlink()
            seconds = run_round(args, prompts)
            time.sleep(2)
        finally:
            stop_server(args)
        ranks = read_ranks(str(args.workdir / "hist.json"))
        if len(ranks) != args.tp:
            sys.exit(f"expected {args.tp} rank records, got {len(ranks)}")
        if any(r["timed"] == 0 for r in ranks):
            sys.exit("rank records carry no expert GEMM time")
        per_call = [r["gemm_us"] / r["timed"] for r in ranks]
        gap = max(per_call) / min(per_call)
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "seconds": round(seconds, 1),
                    "expert_gemm_us_per_layer_call": [round(x, 1) for x in per_call],
                    "max_over_min": round(gap, 4),
                }
            ),
            flush=True,
        )
        if gap <= args.tolerance:
            break
        subprocess.run(
            [
                sys.executable,
                str(BALANCE),
                "fit",
                "--hist",
                str(args.workdir / "hist.json"),
                "--counts",
                ",".join(str(c) for c in counts),
                "--weights",
                args.weights,
                "--model",
                args.model,
                "--tp",
                str(args.tp),
                "--note",
                f"calibration iteration {iteration}",
            ],
            check=True,
        )
        planned = [int(c) for c in cached(args.model, args.tp).stdout.split()]
        if planned == counts or iteration == args.iterations:
            break
        counts = planned


if __name__ == "__main__":
    main()
