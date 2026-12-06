#!/usr/bin/env python3
"""Balance expert counts across the cards of a tensor-parallel group.

Expert parallelism gives each rank whole experts; `--expert-rank-counts`
fixes how many each rank owns, as contiguous ranges in expert-id order.
Cards under a fixed power budget run at different loaded clocks, so an
even split makes the TP group wait on the slowest card at every
all-reduce. This tool plans counts that equalize the per-rank expert
time, reads the measured expert time back, and caches the result:

  plan   --hist <prefix> --speeds a,b,c,d [--weights prefill,decode]
         DP over the expert order minimizing the slowest rank's share.
  fit    --hist <prefix> --counts a,b,c,d
         Per-rank speeds from the expert GEMM time each rank measured
         (VLLM_HY4_EXPERT_HIST_TIMING=1) at the given counts.
  show   --model <dir> [--tp N]
         Print the cached split.

`--hist` is the VLLM_HY4_EXPERT_HIST prefix: rank r writes
<prefix>.rank<r>.json with per-layer expert token counts and, with
timing on, the summed expert GEMM microseconds. Speeds may also come
from a clock-sampler record (--clocks clocks-1hz.jsonl: median loaded
MHz per GPU over the last --clock-seconds) or --speeds directly.

The cache lives at ~/.cache/vllm/expert_balance/<digest>-tp<N>.json,
keyed by the model's config.json digest; a launcher reads it with
`show --counts-only` and passes the result to --expert-rank-counts.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

_CACHE_DEFAULT = Path.home() / ".cache/vllm/expert_balance"
CACHE_DIR = Path(os.environ.get("VLLM_EXPERT_BALANCE_CACHE", _CACHE_DEFAULT))


def model_digest(model_dir):
    config = Path(model_dir) / "config.json"
    if not config.is_file():
        raise SystemExit(f"{config} not found")
    return hashlib.sha256(config.read_bytes()).hexdigest()[:12]


def cache_path(model_dir, tp):
    return CACHE_DIR / f"{model_digest(model_dir)}-tp{tp}.json"


def load_hist(prefix):
    """Per-rank records from the histogram prefix; ranks in index order."""
    files = sorted(
        Path(prefix).parent.glob(Path(prefix).name + ".rank*.json"),
        key=lambda p: int(p.name.rsplit("rank", 1)[1].split(".")[0]),
    )
    if not files:
        raise SystemExit(f"no {prefix}.rank*.json")
    ranks = [json.loads(f.read_text()) for f in files]
    counts = [sum(sum(v) for v in r["layers"].values()) for r in ranks]
    per_expert = [0] * len(next(iter(ranks[0]["layers"].values())))
    for layer in ranks[0]["layers"].values():
        per_expert = [a + b for a, b in zip(per_expert, layer)]
    return ranks, per_expert, counts


def speeds_from_clocks(path, seconds):
    text = Path(path).read_text()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows:
        raise SystemExit("empty clock record")
    last = rows[-1]["epoch"]
    sel = [r for r in rows if r["epoch"] >= last - seconds]
    n = len(sel[0]["gpus"])
    speeds = []
    for g in range(n):
        loaded = [r["gpus"][g]["mhz"] for r in sel if r["gpus"][g].get("mhz", 0) > 400]
        speeds.append(
            median(loaded) if loaded else median(r["gpus"][g]["mhz"] for r in sel)
        )
    return speeds


def rank_counts(counts, num_experts):
    """(start, count) per rank, validating the split."""
    out, start = [], 0
    for c in counts:
        c = int(c)
        if c <= 0:
            raise SystemExit("expert counts must be positive")
        out.append((start, c))
        start += c
    if start != num_experts:
        raise SystemExit(f"counts sum to {start}, model has {num_experts} experts")
    return out


def segment_cost(mass, lo, hi, total_mass, wp, wd, speed, decode_speed=1.0):
    span = (hi - lo) / len(mass)
    prefill = wp * (sum(mass[lo:hi]) / total_mass if total_mass else span)
    return prefill / speed + wd * span / decode_speed


def plan_counts(mass, speeds, wp, wd, decode_speeds=None):
    """Contiguous ranges in expert order minimizing the slowest rank's share.

    best[j][r] = smallest achievable max share when ranks 0..r-1 cover
    experts [0, j); the per-rank share is the routed-token mass (prefill,
    compute-bound) plus the expert count (decode, weight-read-bound),
    divided by the rank's speed; the decode share (expert count) is divided
    by the rank's decode speed (bandwidth-bound, default equal).
    """
    decode_speeds = decode_speeds or [1.0] * len(speeds)
    e, n = len(mass), len(speeds)
    total = sum(mass)
    inf = float("inf")
    best = [[inf] * (e + 1) for _ in range(n)]
    cut = [[0] * (e + 1) for _ in range(n)]
    best[0][0] = 0.0
    for r in range(n):
        for j in range(1, e + 1):
            if r == 0:
                best[0][j] = segment_cost(
                    mass, 0, j, total, wp, wd, speeds[0], decode_speeds[0]
                )
                continue
            for i in range(r, j):
                if best[r - 1][i] == inf:
                    continue
                value = max(
                    best[r - 1][i], segment_cost(mass, i, j, total, wp, wd, speeds[r])
                )
                if value < best[r][j]:
                    best[r][j] = value
                    cut[r][j] = i
    bounds, j = [e], e
    for r in range(n - 1, 0, -1):
        j = cut[r][j]
        bounds.append(j)
    bounds.append(0)
    bounds = bounds[::-1]
    counts = [bounds[r + 1] - bounds[r] for r in range(n)]
    costs = [
        segment_cost(
            mass, bounds[r], bounds[r + 1], total, wp, wd, speeds[r], decode_speeds[r]
        )
        for r in range(n)
    ]
    return counts, costs


def evaluate(mass, counts, speeds, wp, wd, decode_speeds=None):
    total = sum(mass)
    decode_speeds = decode_speeds or [1.0] * len(speeds)
    costs, start = [], 0
    for c, s, d in zip(counts, speeds, decode_speeds):
        costs.append(segment_cost(mass, start, start + c, total, wp, wd, s, d))
        start += c
    return costs


def report(counts, costs, label):
    mean = sum(costs) / len(costs)
    print(f"{label}: counts {counts}")
    for r, (c, v) in enumerate(zip(counts, costs)):
        print(f"  rank {r}: {c:4d} experts  share {v / mean:6.3f}x mean")
    print(f"  slowest rank {max(costs) / mean:.3f}x mean")


def write_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--hist", help="VLLM_HY4_EXPERT_HIST prefix (rank files)")
        p.add_argument("--speeds", help="relative per-rank speeds, comma separated")
        p.add_argument(
            "--decode-speeds",
            help="speeds for the weight-read-bound decode term (default: 1 per "
            "rank, since HBM bandwidth does not follow the shader clock)",
        )
        p.add_argument("--clocks", help="clock-sampler clocks-1hz.jsonl")
        p.add_argument(
            "--clock-seconds",
            type=int,
            default=900,
            help="window at the end of the clock record (hot state)",
        )
        p.add_argument(
            "--weights",
            default="0.73,0.27",
            help="prefill,decode share of the workload's expert time",
        )
        p.add_argument("--model", required=True, help="model directory (cache key)")
        p.add_argument("--tp", type=int, default=4)
        p.add_argument("--num-experts", type=int, help="default: from the histogram")
        p.add_argument("--note", default="", help="provenance note stored in the cache")
        p.add_argument("--dry-run", action="store_true", help="do not write the cache")

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="DP over the expert order")
    p_fit = sub.add_parser(
        "fit", help="speeds from measured expert GEMM time, then plan"
    )
    for p in (p_plan, p_fit):
        common(p)
    p_fit.add_argument(
        "--counts", required=True, help="counts used in the measured boot"
    )
    p_show = sub.add_parser("show", help="print the cached split")
    p_show.add_argument("--model", required=True)
    p_show.add_argument("--tp", type=int, default=4)
    p_show.add_argument("--counts-only", action="store_true")

    a = ap.parse_args()
    if a.cmd == "show":
        path = cache_path(a.model, a.tp)
        if not path.is_file():
            print(f"no cache at {path}", file=sys.stderr)
            sys.exit(1)
        cached = json.loads(path.read_text())
        print(
            " ".join(str(c) for c in cached["counts"])
            if a.counts_only
            else json.dumps(cached, indent=1)
        )
        return

    wp, wd = (float(x) for x in a.weights.split(","))
    ranks, mass, routes = load_hist(a.hist)
    n = len(ranks)
    if a.tp and a.tp != n:
        raise SystemExit(f"{n} rank files but --tp {a.tp}")
    speeds = (
        [float(x) for x in a.speeds.split(",")]
        if a.speeds
        else speeds_from_clocks(a.clocks, a.clock_seconds)
        if a.clocks
        else None
    )
    measured = None
    if a.cmd == "fit":
        counts = [int(x) for x in a.counts.split(",")]
        if len(counts) != n:
            raise SystemExit(f"--counts needs {n} entries")
        rank_counts(counts, len(mass))
        if any(r.get("timed", 0) == 0 for r in ranks):
            raise SystemExit(
                "rank files carry no expert GEMM time; boot with "
                "VLLM_HY4_EXPERT_HIST_TIMING=1"
            )
        # Work per rank is the routed rows its experts received; time is the
        # summed expert GEMM time over the same window.
        ranges = rank_counts(counts, len(mass))
        work = [
            sum(sum(layer[s : s + c]) for layer in r["layers"].values())
            for r, (s, c) in zip(ranks, ranges)
        ]
        per_call = [r["gemm_us"] / r["timed"] for r in ranks]
        fitted = [w / t if t else 0.0 for w, t in zip(work, per_call)]
        top = max(fitted)
        speeds = [s / top for s in fitted]
        measured = {
            "counts": counts,
            "gemm_us_per_call": per_call,
            "local_routes": work,
            "fitted_speeds": speeds,
        }
        print(
            "measured expert GEMM us per layer call:", [round(x, 1) for x in per_call]
        )
        print("fitted speeds:", [round(x, 3) for x in speeds])
    if not speeds or len(speeds) != n:
        raise SystemExit("need --speeds or --clocks with one entry per rank")
    top = max(speeds)
    speeds = [s / top for s in speeds]

    decode_speeds = (
        [float(x) for x in a.decode_speeds.split(",")] if a.decode_speeds else None
    )
    if decode_speeds is not None and len(decode_speeds) != n:
        raise SystemExit(f"--decode-speeds needs {n} entries")
    counts, costs = plan_counts(mass, speeds, wp, wd, decode_speeds)
    even, rem = len(mass) // n, len(mass) % n
    even_counts = [even + (1 if r < rem else 0) for r in range(n)]
    report(
        even_counts, evaluate(mass, even_counts, speeds, wp, wd, decode_speeds), "even"
    )
    report(counts, costs, "planned")
    payload = {
        "version": 1,
        "model_digest": model_digest(a.model),
        "tp": n,
        "num_experts": len(mass),
        "counts": counts,
        "speeds": speeds,
        "decode_speeds": decode_speeds or [1.0] * n,
        "weights": [wp, wd],
        "predicted_share": [c / (sum(costs) / n) for c in costs],
        "histogram_sha": hashlib.sha256(json.dumps(mass).encode()).hexdigest()[:12],
        "hist_calls": [r["calls"] for r in ranks],
        "measured": measured,
        "note": a.note,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if a.dry_run:
        print(json.dumps(payload, indent=1))
    else:
        write_cache(cache_path(a.model, n), payload)


if __name__ == "__main__":
    main()
