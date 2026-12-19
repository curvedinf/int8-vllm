#!/usr/bin/env python3
"""Summarize gemm_gpuN.log (gemm_bench.py output) into markdown tables.

One table per shape: rows = M, columns = kind (TOPS, mean MHz, W).
A second table gives GB/s for the weight-streaming (small M) regime.
Usage: gemm_summary.py gemm_gpu1.log [gemm_gpu2.log ...]
"""
import re, sys, os, collections

ROW = re.compile(r"^(ck|lt|mm_bf16|mm_fp16)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s+([\d.]+)\s*\|\s*(\d+)\s+(\d+)\s+(\d+)\s*\|\s*([\d.]+)\s+([\d.]+)\s*\|\s*(yes|no)\s+(.*)$")
HDR = re.compile(r"^gfx908 GEMM bench\s+(\S+ \S+)\s+ROCR GPU (\d+)\s+PCI (\S+)\s+rsmi idx (\d+)")
KINDS = ["ck", "lt", "mm_bf16", "mm_fp16"]
TITLE = {"ck": "aiter gemm_a8w8_CK (untuned, splitK=0 heuristic)", "lt": "hipBLASLt int8 (torch._int_mm)",
         "mm_bf16": "rocBLAS bf16 (torch.mm)", "mm_fp16": "rocBLAS fp16 (torch.mm)"}


def parse(path):
    run = None
    for ln in open(path).read().split("\n"):
        m = HDR.match(ln)
        if m:
            run = {"head": m.groups(), "rows": []}
            continue
        m = ROW.match(ln)
        if m and run:
            kind, shape, M, N, K, us, tops, gbs, avg, lo, hi, pw, pmax, graph, note = m.groups()
            run["rows"].append(dict(kind=kind, shape=shape, M=int(M), N=int(N), K=int(K), us=float(us), tops=float(tops),
                                    gbs=float(gbs), avg=float(avg), lo=int(lo), hi=int(hi), pw=float(pw), pmax=float(pmax),
                                    graph=graph, note=note.strip()))
    return run


def table(hdr, rows):
    s = "| " + " | ".join(hdr) + " |\n|" + "|".join("---" for _ in hdr) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def main():
    out = []
    for path in sys.argv[1:]:
        run = parse(path)
        if not run or not run["rows"]:
            print(f"{path}: no rows")
            continue
        (ts, gpu, pci, idx), rows = run["head"], run["rows"]
        out.append(f"\n### GPU {gpu} (PCI {pci}), run {ts}\n")
        by = collections.defaultdict(dict)
        for r in rows:
            by[(r["shape"], r["N"], r["K"])][(r["M"], r["kind"])] = r
        for (shape, N, K), d in by.items():
            ms = sorted(set(m for m, _ in d))
            out.append(f"\n#### {shape}: N={N}, K={K} (TP4 shard)  TOPS / mean MHz / W\n")
            out.append(table(["M"] + [TITLE[k] for k in KINDS],
                             [[m] + [f"{d[(m, k)]['tops']:.1f} / {d[(m, k)]['avg']:.0f} / {d[(m, k)]['pw']:.0f}" if (m, k) in d else "-" for k in KINDS] for m in ms]))
        small = [m for m in sorted(set(r["M"] for r in rows)) if m <= 64]
        out.append("\n#### Weight-streaming regime (M <= 64): GB/s moved (activations + weights + output)\n")
        out.append(table(["shape", "M"] + [TITLE[k] for k in KINDS],
                         [[shape, m] + [f"{d[(m, k)]['gbs']:.0f}" if (m, k) in d else "-" for k in KINDS]
                          for (shape, N, K), d in by.items() for m in small]))
    md = "\n".join(out) + "\n"
    dest = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "GEMM_LIBRARIES.md")
    open(dest, "w").write(md)
    print(md)
    print(f"written: {dest}")


if __name__ == "__main__":
    main()
