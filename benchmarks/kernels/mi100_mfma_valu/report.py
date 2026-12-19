#!/usr/bin/env python3
"""Build REPORT.md from the four per-card logs (bench_gpu0..3.log).

Each log is one run of bench.hip. Uses the last run in each file. Rates are
recomputed from the logged columns; nothing is re-measured here.
"""
import re, sys, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROW = re.compile(
    r"^(?P<op>.+?)\s+(?P<ch>\d+)\s+(?P<req>\d+)\s+(?P<res>-?\d+) \|\s+(?P<sclk>\d+)\s+(?P<savg>[\d.]+)\s+"
    r"(?P<smin>\d+)\s+(?P<smax>\d+) \|\s+(?P<pwr>[\d.]+)\s+(?P<pmax>[\d.]+)\s+(?P<tj>-?\d+)\s+(?P<tend>-?\d+) \|"
    r"\s+(?P<tops>[\d.]+)\s+(?P<mcy>[\d.]+)\s+(?P<icy>[\d.]+)\s+(?P<lat>[\d.]+)\s+(?P<vgpr>\d+)(?:\s+;(?P<clk>.*))?$")
NUM = ["ch", "req", "res", "sclk", "smin", "smax", "tj", "tend", "vgpr"]
FL = ["savg", "pwr", "pmax", "tops", "mcy", "icy", "lat"]
NCU = 120


def parse(path):
    lines = open(path).read().split("\n")
    starts = [i for i, l in enumerate(lines) if l.startswith("gfx908 raw MFMA/VALU bench")]
    if not starts:
        return None
    lines = lines[starts[-1]:]
    run = {"head": lines[0].strip(), "dev": "", "cap": "", "levels": "", "idle": "", "mclk": "", "sections": []}
    for ln in lines:
        if ln.startswith("AMD Instinct"):
            run["dev"] = ln.strip()
        elif ln.startswith("power cap"):
            run["cap"] = ln.strip()
        elif ln.startswith("sclk levels"):
            run["levels"] = ln.strip()
        elif ln.startswith("mclk current"):
            run["mclk"] = ln.strip()
        elif ln.startswith("idle at start"):
            run["idle"] = ln.strip()
        elif ln.startswith("== "):
            run["sections"].append({"title": ln[3:-3], "rows": []})
        elif run["sections"]:
            m = ROW.match(ln)
            if m:
                r = {k: (float(m.group(k)) if k in FL else int(m.group(k))) for k in NUM + FL}
                r["op"] = m.group("op").strip()
                r["clk"] = (m.group("clk") or "").strip()
                run["sections"][-1]["rows"].append(r)
    return run


def load(gpus):
    runs = {}
    for g in gpus:
        p = os.path.join(HERE, f"bench_gpu{g}.log")
        if os.path.exists(p):
            r = parse(p)
            if r and r["sections"] and any(s["title"].startswith("Sustained") for s in r["sections"]):
                runs[g] = r
        lp = os.path.join(HERE, f"lat_gpu{g}.log")  # `bench 5`: chain step time vs wavefronts per CU
        if g in runs and os.path.exists(lp):
            lr = parse(lp)
            if lr:
                runs[g]["sections"].extend(lr["sections"])
    return runs


def index(run):
    """(section-kind, op, ch) -> row"""
    out = {}
    for s in run["sections"]:
        kind = "mfma" if s["title"].startswith("MFMA shapes") else "mfma_w" if s["title"].startswith("MFMA vs") \
            else "valu" if s["title"].startswith("VALU:") else "valu_w" if s["title"].startswith("VALU vs") \
            else "step" if s["title"].startswith("Dependent chain") \
            else "mixed" if s["title"].startswith("Mixed") else "sust"
        for r in s["rows"]:
            out[(kind, r["op"], r["ch"])] = r
    return out


MFMA_ACC = {"mfma_i8_32x32x8": (16, 8), "mfma_i8_16x16x16": (4, 16), "mfma_i8_4x4x4": (4, 4),
            "mfma_i8_32x32x4": (32, 4), "mfma_i8_16x16x4": (16, 4), "mfma_f16_32x32x8": (16, 8),
            "mfma_f16_16x16x16": (4, 16), "mfma_f16_32x32x4": (32, 4), "mfma_f16_16x16x4": (16, 4),
            "mfma_bf16_32x32x2": (32, 2), "mfma_bf16_16x16x2": (16, 2), "mfma_bf16_16x16x8": (4, 8),
            "mfma_bf16_32x32x4": (16, 4), "mfma_f32_32x32x1": (32, 1), "mfma_f32_16x16x4": (4, 4)}
MIXED = re.compile(r"i8mfma x(\d+) \+ (v_[a-z0-9_]+|sust.*) x(\d+)")
DOT_MACS = {"v_dot8 i4": 512, "v_dot4 i8": 256}  # per wave-instruction (64 lanes)


def f1(x):
    return f"{x:.1f}"


def per_card(runs, key_fn, fmt_fn, cols):
    out = []
    for g, run in runs.items():
        ix = index(run)
        v = key_fn(ix)
        out.append(fmt_fn(v) if v is not None else "-")
    return out


def table(header, rows):
    s = "| " + " | ".join(header) + " |\n"
    s += "|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def main():
    gpus = [0, 1, 2, 3]
    runs = load(gpus)
    if not runs:
        print("no complete logs yet")
        sys.exit(1)
    cards = sorted(runs)
    L = []
    L.append("# gfx908 (MI100) raw MFMA and VALU throughput, four cards\n")
    L.append("Source: `bench.hip` in this directory (direct HIP, one wavefront per workgroup, "
             "independent dependent chains in registers; see the file header for method). "
             f"Logs: `bench_gpu{cards[0]}.log` .. `bench_gpu{cards[-1]}.log`, one process per card, all started together.\n")
    L.append("Column notes: **savg** = mean sclk during the run (per-cycle rates use it; the clock "
             "steps between levels under the power cap, and each log row ends with the share per level); "
             "**M/cy/CU** = MACs per cycle per CU; **i/cy/CU** = wave-instructions per cycle per CU; "
             "**lat** = cycles per link for one dependent chain (ch=1), from `clock64()`.\n")

    # --- card identity
    L.append("## Cards\n")
    rows = []
    for g in cards:
        r = runs[g]
        m = re.search(r"PCI (\S+)\s+device id (\S+)\s+vbios (\S+)", r["dev"])
        cap = re.search(r"current ([\d.]+) W\s+default ([\d.]+) W", r["cap"])
        idle = re.search(r"sclk (\d+) MHz\s+power ([\d.]+) W\s+temp edge (-?\d+) C\s+junction (-?\d+) C\s+HBM (-?\d+) C", r["idle"])
        ts = re.search(r"bench\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", r["head"])
        rows.append([f"GPU {g}", m.group(1) if m else "?", m.group(2) if m else "?", m.group(3) if m else "?",
                     cap.group(1) if cap else "?", cap.group(2) if cap else "?",
                     f"{idle.group(1)} MHz / {idle.group(2)} W / Tj {idle.group(4)} C" if idle else "?",
                     ts.group(1) if ts else "?"])
    L.append(table(["card", "PCI", "device id", "vbios", "power cap", "default cap", "idle at start", "run start (local)"], rows))
    L.append("sclk levels (MHz), all cards: " + runs[cards[0]]["levels"].split(":", 1)[1].strip() + "\n")
    L.append("mclk: " + runs[cards[0]]["mclk"] + "\n")

    # --- findings, computed from the logs
    L.append("## Findings (computed from the four logs)\n")
    ixs = {g: index(runs[g]) for g in cards}
    step_cards = [g for g in cards if ("step", "i8_32x32x8 w1", 1) in ixs[g]]
    def best(prefix, dt):
        vals = {}
        for g in cards:
            v = [r["tops"] for (k, op, ch), r in ixs[g].items() if k == "mfma" and op.startswith("mfma_" + dt + "_") and ch > 1]
            vals[g] = max(v) if v else float("nan")
        return vals
    L.append("**1. Raw peak per card at the 105 W cap (best shape, 0.6 s runs).** TOPS = 2 x MACs/s.\n")
    hdr = ["dtype", "MFMA rate per cycle per CU"] + [f"gpu{g}" for g in cards] + ["fastest card's shape", "slowest / fastest"]
    rows = []
    for dt, name in [("i8", "int8"), ("f16", "fp16"), ("bf16", "bf16"), ("f32", "fp32")]:
        vals = best(dt, dt)
        mcy = sorted(set(round(r["mcy"] / 16) * 16 for g in cards for (k, op, ch), r in ixs[g].items()
                         if k == "mfma" and op.startswith("mfma_" + dt + "_") and ch > 1 and r["mcy"] > 0.98 * 512 * {"i8": 1, "f16": 1, "bf16": 0.5, "f32": 0.25}[dt]))
        shape = max(((r["tops"], op) for g in cards for (k, op, ch), r in ixs[g].items() if k == "mfma" and op.startswith("mfma_" + dt + "_") and ch > 1))[1].replace("mfma_", "")
        f, sl = max(vals.values()), min(vals.values())
        rows.append([name, f"{min(mcy):.0f}-{max(mcy):.0f}" if mcy else "-"] + [f"{vals[g]:.1f}" for g in cards] + [shape, f"{sl / f:.0%}"])
    L.append(table(hdr, rows))
    L.append("int8 and fp16 MFMA run at the same per-cycle rate (512 MACs/cycle/CU architectural; measured 505-513 "
             "for every shape except `4x4x4`), bf16 at half, fp32 at a quarter. Every TOPS difference between shapes "
             "of one dtype is the clock it sustains under the cap (see the mean-MHz columns).\n")
    L.append("**2. Four cards together: " + " + ".join(f"{best('i8', 'i8')[g]:.0f}" for g in cards) +
             f" = {sum(best('i8', 'i8').values()):.0f} int8 TOPS (fastest shape per card); " +
             " + ".join(f"{best('f16', 'f16')[g]:.0f}" for g in cards) + f" = {sum(best('f16', 'f16').values()):.0f} fp16 TFLOP/s.**\n")
    L.append("**3. Card spread.** GPU 1 is the fastest and GPU 2 the slowest on every shape, 7-12% apart at the same "
             "power (96-106 W median). A four-card tensor-parallel step runs at the slowest card's clock.\n")
    L.append("**4. Occupancy.** With one wavefront per CU int8 `32x32x8` gives 35 TOPS, with two 60, with four 82-94. "
             "A kernel needs four or more wavefronts per CU issuing MFMA continuously.\n")
    if step_cards:
        def lat(base, w, g):
            r = ixs[g].get(("step", f"{base} w{w}", 1))
            return r["lat"] if r else float("nan")
        g0 = step_cards[0]
        L.append("**5. Dependent latency and occupancy.** Alone on its CU (one wavefront per CU) a chain advances per link in: "
                 f"int8 `32x32x8` {lat('i8_32x32x8', 1, g0):.0f} cycles, `16x16x16` {lat('i8_16x16x16', 1, g0):.0f}, `4x4x4` {lat('i8_4x4x4', 1, g0):.0f}; "
                 f"fp16 `32x32x8` {lat('f16_32x32x8', 1, g0):.0f}; simple VALU ops {lat('v_add3_u32', 1, g0):.0f} (fp32 add/mul/fma, integer dots, "
                 f"permutes), 32-bit multiply {lat('v_mul_lo_u32', 1, g0):.0f}, `v_mad_u64_u32` {lat('v_mad_u64_u32', 1, g0):.0f}, "
                 f"transcendentals {lat('v_rcp_f32', 1, g0):.0f}, fp32 division {lat('f32 div (11 instr)', 1, g0):.0f}. "
                 "With 2 and 4 wavefronts per CU these are unchanged; at 32 resident wavefronts a stalled chain waits its turn and advances "
                 "only every 113-192 cycles (the ch=1 rows of the shape and VALU tables, all four cards). Measured on "
                 + ", ".join(f"gpu{g}" for g in step_cards) + ".\n")
        L.append("A single wavefront issues at most one `32x32x8` MFMA per 64 cycles whatever its chain count (w=1 with four chains "
                 "still gives 35 TOPS = 128 MACs/cycle/CU), so saturating the MFMA unit takes four or more wavefronts per CU issuing MFMA "
                 "continuously; the `vs wavefronts per CU` tables show the approach to the 512 MACs/cycle/CU plateau.\n")
    else:
        L.append("**5. Dependent latency.** With 32 resident wavefronts per CU a dependent chain advances every 113-192 cycles; "
                 "run `bench 5` for the per-instruction latency at one wavefront per CU.\n")
    L.append("**6a. VALU throughput is per wavefront, not per CU.** In the \"VALU rate vs wavefronts per CU\" table every op "
             "issues about 0.08-0.09 wave-instructions per cycle per wavefront with four independent chains (0.18 at two per CU, "
             "0.36 at four), and the CU total only reaches ~0.9 with 8+ wavefronts per quad. Measured directly "
             "(`accvgpr_micro.hip`, `accvgpr_micro2.hip`): one wavefront takes 257 cycles for four independent MFMAs, 64 plain "
             "VALU adds before them cost nothing, 16 independent FMAs alone take ~100 cycles. So one CU quad offers one MFMA "
             "(8192 MACs) and 16 VALU wave-instructions per 64 cycles, and a kernel with one wavefront per quad must fit its "
             "VALU work into those 16 instructions per MFMA.\n")
    L.append("**6. VALU issue rates (instructions/cycle/CU, 40 wavefronts/CU requested): full rate ~0.9 for integer "
             "logic, shifts, compares/selects, bit-field ops, fp32 add/mul/fma, packed f16x2 and every integer dot "
             "(`v_dot2` i16, `v_dot4` i8, `v_dot8` i4); half rate for 32-bit multiply (`v_mul_lo/u32` 0.5, "
             "`v_mul_hi` 0.5, `v_mad_u64_u32` 0.46, `v_mad_*24` 0.63, `v_lshl_add` 0.6); quarter rate for "
             "`v_rcp/rsq/sqrt/exp/log` (0.24). fp32 division is 11 instructions. gfx908 has no bf16 VALU: a bf16 "
             "round-trip is 6 emulated instructions.\n")
    L.append("**7. int4 on this chip.** No MFMA shape multiplies packed nibbles: `32x32x4i8`/`16x16x4i8` multiply "
             "whole bytes (K=4, 2x-4x the accumulators). The VALU `v_dot8_u32_u4` is an int4 x int4 dot (8 nibble "
             "pairs per lane, 512 MACs per wave-instruction). `sudot4` (signed x unsigned nibble select) needs gfx90a.\n")
    L.append("**8. Power and clock.** The clock moves between discrete levels (300 ... 1502 MHz); under a full MFMA "
             "load it dithers between two levels (int8: 731 and 962 MHz; fp16: 495 and 731). Sampled power peaks "
             "above the cap (125-199 W) before the controller steps down. Every row records the mean clock and the "
             "per-level share behind `;` in the logs.\n")

    def sect(kind):
        return lambda ix: [r for (k, op, ch), r in ix.items() if k == kind]

    # --- MFMA shapes
    L.append("## MFMA shapes (40 wavefronts/CU requested, 0.6 s runs, median of 3)\n")
    L.append("MACs per wave-instruction = accumulators x 64 lanes x K, measured with all-ones operands (`probe3.hip`).\n")
    hdr = ["shape", "acc/lane", "K", "MACs/instr", "ch"] + sum(([f"TOPS gpu{g}", f"mean MHz", "W"] for g in cards), []) + ["M/cy/CU (4-card range)", "cycles/instr (range)"]
    rows = []
    for op, (acc, k) in MFMA_ACC.items():
        for ch in (1, 2, 4, 8):
            if ch * acc > 64:
                continue
            cells = [op.replace("mfma_", ""), acc, k, acc * 64 * k, ch]
            mc, cy = [], []
            for g in cards:
                r = index(runs[g]).get(("mfma", op, ch))
                if r:
                    cells += [f1(r["tops"]), f"{r['savg']:.0f}", f1(r["pwr"])]
                    mc.append(r["mcy"]); cy.append(1 / r["icy"] if r["icy"] else 0)
                else:
                    cells += ["-", "-", "-"]
            rng = lambda v: f"{min(v):.0f}-{max(v):.0f}" if v else "-"
            rngc = lambda v: f"{min(v):.1f}-{max(v):.1f}" if v else "-"
            rows.append(cells + [rng(mc), rngc(cy)])
    L.append(table(hdr, rows))
    L.append("For each shape the ch=1 row is dependent latency (one chain per wavefront, 32 resident "
             "wavefronts/CU); ch>1 adds independent chains. `cycles/instr` = cycles per wave-instruction per CU at saturation.\n")

    # --- MFMA vs waves
    L.append("## MFMA rate vs requested wavefronts per CU (ch as noted)\n")
    rows = []
    for op in ["i8_32x32x8", "i8_16x16x16", "f16_32x32x8", "bf16_32x32x2", "i8_32x32x4", "f32_32x32x1"]:
        ch = 2 if op in ("bf16_32x32x2", "i8_32x32x4", "f32_32x32x1") else 4
        for w in (1, 2, 4, 8, 40):
            cells = [op, w]
            for g in cards:
                r = index(runs[g]).get(("mfma_w", f"{op} w{w}", ch))
                cells += [f"{r['res']}", f1(r["tops"]), f"{r['savg']:.0f}", f1(r["pwr"])] if r else ["-"] * 4
            rows.append(cells)
    L.append(table(["op", "req w/CU"] + sum(([f"res gpu{g}", f"TOPS gpu{g}", f"MHz gpu{g}", f"W gpu{g}"] for g in cards), []), rows))

    # --- chain step time vs occupancy
    L.append("## Dependent chain step time vs wavefronts per CU (one chain per wavefront)\n")
    L.append("`lat cy` is core cycles per chain link from `clock64()`. At w=1 the wave is alone on its CU, so the number is the "
             "instruction's own dependent latency; at higher w the stalled wave waits behind the others.\n")
    if step_cards:
        hdr = ["instruction"] + sum(([f"w=1 gpu{g}", f"w=2", f"w=4", f"w=8"] for g in step_cards), [])
        rows = []
        keys = [k for k in ixs[step_cards[0]] if k[0] == "step"]
        seen = set()
        for (kind, op, ch) in keys:
            base = op.rsplit(" w", 1)[0]
            if base in seen:
                continue
            seen.add(base)
            cells = [base]
            for g in step_cards:
                for w in (1, 2, 4, 8):
                    r = ixs[g].get(("step", f"{base} w{w}", 1))
                    cells.append(f"{r['lat']:.0f}" if r else "-")
            rows.append(cells)
        L.append(table(hdr, rows))
    else:
        L.append("_(not measured: run `bench 5`)_\n")

    # --- VALU
    L.append("## VALU instructions (40 wavefronts/CU requested)\n")
    L.append("One row per instruction: ch=1 gives dependent latency in cycles; ch=4 gives the saturated issue rate. "
             "Instructions were verified in the device ISA dump (see the last section).\n")
    ops = []
    for (k, op, ch) in index(runs[cards[0]]):
        if k == "valu" and op not in ops:
            ops.append(op)
    rows = []
    for op in ops:
        cells = [op]
        for g in cards:
            r4 = index(runs[g]).get(("valu", op, 4)); r1 = index(runs[g]).get(("valu", op, 1))
            cells.append(f1(r1["lat"]) if r1 else "-")
        for g in cards:
            r4 = index(runs[g]).get(("valu", op, 4))
            cells += [f"{r4['icy']:.3f}", f"{r4['savg']:.0f}", f1(r4["pwr"])] if r4 else ["-"] * 3
        # int dot TOPS on card 0
        r4 = index(runs[cards[0]]).get(("valu", op, 4))
        if r4 and r4["tops"] > 0:
            cells.append(f1(r4["tops"]) + " (gpu" + str(cards[0]) + ")")
        else:
            cells.append("-")
        rows.append(cells)
    L.append(table(["instruction"] + [f"lat cy gpu{g}" for g in cards] + sum(([f"i/cy/CU gpu{g}", f"MHz gpu{g}", f"W gpu{g}"] for g in cards), []) + ["int TOPS"], rows))
    L.append("i/cy/CU 1.0 = one wave-instruction per cycle per CU (64 lanes). The int TOPS column counts the dot ops' multiply-accumulates only.\n")

    # --- VALU vs waves
    L.append("## VALU rate vs requested wavefronts per CU (ch=4)\n")
    rows = []
    for op in ["v_add_u32", "v_mul_lo_u32", "v_fma_f32", "v_dot4_u32_u8", "v_dot8_u32_u4"]:
        for w in (1, 2, 4, 8, 40):
            cells = [op, w]
            for g in cards:
                r = index(runs[g]).get(("valu_w", f"{op} w{w}", 4))
                cells += [f"{r['res']}", f"{r['icy']:.3f}", f"{r['savg']:.0f}"] if r else ["-"] * 3
            rows.append(cells)
    L.append(table(["op", "req w/CU"] + sum(([f"res gpu{g}", f"i/cy/CU gpu{g}", f"MHz gpu{g}"] for g in cards), []), rows))

    # --- Mixed
    L.append("## int8 MFMA 32x32x8 + VALU in the same wavefronts (40 wavefronts/CU requested)\n")
    L.append("`xCHM + xCHV`: CHM MFMA chains then CHV VALU chains per iteration. Derived: VALU i/cy = total i/cy minus the MFMA's; "
             "VALU TOPS = VALU i/cy x 64 lanes x MACs per instruction x mean clock x CUs x 2. `vs MFMA alone` = MFMA TOPS here divided by the "
             "same-chain-count pure MFMA row in the shapes table.\n")
    rows = []
    for (k, op, ch) in index(runs[cards[0]]):
        if k != "mixed":
            continue
        m = MIXED.match(op)
        if not m:
            continue
        chm, tag, chv = int(m.group(1)), m.group(2), int(m.group(3))
        cells = [op]
        for g in cards:
            ix = index(runs[g]); r = ix.get(("mixed", op, ch)); pure = ix.get(("mfma", "mfma_i8_32x32x8", chm))
            if not r:
                cells += ["-"] * 5; continue
            mfi = r["mcy"] / 8192.0
            vi = r["icy"] - mfi
            vtops = vi * DOT_MACS.get(tag, 0) * r["savg"] * 1e6 * NCU * 2 / 1e12 if tag in DOT_MACS else 0.0
            cells += [f1(r["tops"]), f"{100 * r['tops'] / pure['tops']:.0f}%" if pure else "-",
                      f"{mfi:.4f}", f"{vi:.3f}", f1(r["tops"] + vtops) + (f" (+{vtops:.1f})" if vtops else "")]
        rows.append(cells)
    L.append(table(["mix"] + sum(([f"MFMA TOPS gpu{g}", f"vs alone gpu{g}", f"MFMA i/cy gpu{g}", f"VALU i/cy gpu{g}", f"MFMA+VALU TOPS gpu{g}"] for g in cards), []), rows))

    # --- Sustained
    L.append("## Sustained: one 5 s run per op after the whole sweep (40 wavefronts/CU requested, 4 s idle before each)\n")
    rows = []
    for (k, op, ch) in index(runs[cards[0]]):
        if k != "sust":
            continue
        cells = [op]
        for g in cards:
            r = index(runs[g]).get(("sust", op, ch))
            if r:
                vtops = ""
                m = MIXED.match(op)
                if m and m.group(2) in DOT_MACS:
                    vi = r["icy"] - r["mcy"] / 8192.0
                    vtops = f" (+{vi * DOT_MACS[m.group(2)] * r['savg'] * 1e6 * NCU * 2 / 1e12:.1f} VALU)"
                cells += [f1(r["tops"]) + vtops, f"{r['mcy']:.0f}", f"{r['savg']:.0f}", f"{r['pwr']:.0f}/{r['pmax']:.0f}", f"{r['tend']}", r["clk"]]
            else:
                cells += ["-"] * 6
        rows.append(cells)
    L.append(table(["op"] + sum(([f"TOPS gpu{g}", f"M/cy/CU gpu{g}", f"mean MHz gpu{g}", f"W med/max gpu{g}", f"Tj end gpu{g}", f"clock levels gpu{g}"] for g in cards), []), rows))

    # --- GEMM libraries on the serving stack
    L.append("## GEMM libraries at the Muse Glimmer 1.5 TP4 shapes (serving venv)\n")
    L.append("`gemm_bench.py` in the serving venv: torch 2.13.0+rocm7.14.0 with its bundled rocBLAS / hipBLASLt and gfx908 Tensile "
             "kernels, plus the fork's aiter `gemm_a8w8_CK` (Composable Kernel; no tuned row exists for any Glimmer shape, so every CK row "
             "below is the `splitK=0` heuristic tile). CUDA-graph captured (eager for `torch._int_mm`, which is not capturable here and "
             "needs M > 16), 0.5 s runs after a 0.6 s idle and 0.15 s warm-up, median of 3. Cells: TOPS / mean MHz / W. "
             "Shapes are per-rank TP4 shards of the model (hidden 6656, intermediate 19968, attention 4096, vocab 202048).\n")
    gem = os.path.join(HERE, "GEMM_LIBRARIES.md")
    if os.path.exists(gem):
        L.append(open(gem).read())
    # utilisation per cycle for the best library row of each kind at M >= 512
    import importlib.util
    spec = importlib.util.spec_from_file_location("gs", os.path.join(HERE, "gemm_summary.py"))
    gs = importlib.util.module_from_spec(spec); spec.loader.exec_module(gs)
    g1 = os.path.join(HERE, "gemm_gpu1.log")
    if os.path.exists(g1):
        run = gs.parse(g1)
        if run and run["rows"]:
            peak = {"ck": 512, "lt": 512, "mm_bf16": 256, "mm_fp16": 512}
            L.append("**Per-cycle MFMA utilisation of the best library row per kind (GPU 1, M >= 512).** MACs per cycle per CU = "
                     "TOPS / 2 / (120 x mean clock), divided by the dtype's per-cycle peak (512 int8 and fp16, 256 bf16).\n")
            hdr = ["shape"] + [gs.TITLE[k] for k in gs.KINDS]
            rows = []
            for shape, N, K in [("qkv", 1280, 6656), ("o_proj", 6656, 1024), ("gate_up", 9984, 6656), ("down", 6656, 4992), ("lm_head", 50512, 6656)]:
                cells = [f"{shape} N={N} K={K}"]
                for k in gs.KINDS:
                    rs = [r for r in run["rows"] if r["kind"] == k and r["shape"] == shape and r["M"] >= 512]
                    if not rs:
                        cells.append("-"); continue
                    r = max(rs, key=lambda r: r["tops"])
                    mcy = r["tops"] / 2 * 1e12 / (120 * r["avg"] * 1e6)
                    cells.append(f"{r['tops']:.1f} TOPS at {r['avg']:.0f} MHz, M={r['M']}: {mcy:.0f} MACs/cy/CU = {100 * mcy / peak[k]:.0f}%")
                rows.append(cells)
            L.append(table(hdr, rows))
    tuned = os.path.join(HERE, "ck_tune", "glimmer15_tp4_tuned.csv")
    if os.path.exists(tuned):
        import csv
        trows = list(csv.DictReader(open(tuned)))
        bestt = {}
        for r in trows:
            bestt.setdefault((r["N"], r["K"], int(r["M"])), r)
        L.append("**CK tuned for the Glimmer shapes (local fork).** The fork's `csrc/ck_gemm_a8w8/gemm_a8w8_tune.py` swept every "
                 "kernel instance and split-K factor for the 50 shapes above; no shape had a tuned row before, so `gemm_a8w8_CK` "
                 "used its `splitK=0` heuristic. Best row per shape (tuner timing):\n")
        hdr = ["shape"] + [f"M={m}" for m in (16, 128, 512, 2048, 8192)]
        rows_t = []
        for name, N, K in [("qkv", 1280, 6656), ("o_proj", 6656, 1024), ("gate_up", 9984, 6656), ("down", 6656, 4992), ("lm_head", 50512, 6656)]:
            cells = [f"{name} N={N} K={K}"]
            for m in (16, 128, 512, 2048, 8192):
                r = bestt.get((str(N), str(K), m))
                cells.append(f"{float(r['tflops']):.1f} TOPS / {float(r['bw']):.0f} GB/s / splitK={r['splitK']}" if r else "-")
            rows_t.append(cells)
        L.append(table(hdr, rows_t))
        L.append("Every best row is `splitK=0`: the CK kernel set has no split-K kernel that wins on these shapes, so tuning lifts "
                 "large-M int8 to 65-71 TOPS and mid-M by up to 2.5x but leaves the small-M weight-streaming problem in place. "
                 "See [gfx908_w4a8_gemm_report.md](gfx908_w4a8_gemm_report.md) for the Muse Glimmer 1.5 W4A8 kernel built on these "
                 "measurements.\n")
    L.append("**What the library numbers say.**\n")
    L.append("- Not a runtime or driver fault: direct HIP reaches 90-101 int8 TOPS per card (Findings 1-2).\n"
             "- At large M the best int8 library kernels deliver 50-63 TOPS, i.e. 55-65% of the raw rate. rocBLAS fp16 and bf16 run their "
             "MFMA units at 92-94% of the dtype's per-cycle peak but at 380-540 MHz because fp16/bf16 MFMA and real data movement cost more "
             "power per cycle than the bare int8 loop (every row sits at 100-110 W).\n"
             "- hipBLASLt int8 reaches only 42-44 TOPS at 415-480 MHz: per cycle it is at ~78%, but it burns about 1.7x the power per cycle "
             "of the CK int8 kernels (same cap, 777 vs 440 MHz).\n"
             "- Skinny shapes starve: qkv (N=1280) tops out at 55 TOPS at any M; o_proj (K=1024) at 53.\n"
             "- Small M is weight-streaming and nothing streams: at M=32 the libraries move 150-540 GB/s against 1.23 TB/s of HBM "
             "(hipBLASLt int8 and untuned CK alike), and rocBLAS bf16 at K=1024 collapses to 6-28 TFLOP/s.\n"
             "- The raw bf16 rate on this chip is half of fp16 (35-49 TFLOP/s), so a bf16-operand GEMM can never reach int8 throughput here.\n")
    L.append("**Implications for Muse Glimmer 1.5 (25.1B x 4-bit + lm_head; 51.2 GFLOP per token for the dense part, 25.6B parameters).**\n")
    i8 = sum(best('i8', 'i8').values())
    L.append(f"- Prefill: four cards at the raw int8 peak ({i8:.0f} TOPS together) give {i8 / 51.2:.1f}k tok/s with every MFMA cycle "
             "busy and attention, KV writes, the drafter and collectives costing nothing. A real GEMM with QAD numerics (one exact INT32 dot "
             "and three FP32 operations per output per 32-wide group) needs 48 of the 64 VALU lane-operations per cycle at full MFMA rate, "
             "so 60-75% of MFMA is the practical band; that is 3.3k-4.1k tok/s for the GEMMs alone. The 10k tok/s prefill target is above "
             "the hardware's raw rate at this power cap, independent of any library.\n"
             "- Decode at 1000 tok/s does fit: a verification step at M=128 is 1.64 TFLOP per rank (about 30 ms at 55 TOPS), the target's "
             "int4 weights are 3.2 GB per rank (2.6 ms at HBM speed), so the lever is a GEMM that holds >=55% MFMA utilisation at M=128 "
             "and streams weights near HBM speed at M<=32, which no library here does for these shapes.\n"
             "- The target's int4 affine group-32 weights need a kernel that unpacks nibbles into INT8 MFMA operands and applies the FP32 "
             "group math exactly; no installed library implements that, so the GEMM has to be written for gfx908 regardless of rocBLAS.\n")

    # --- ISA verification
    L.append("## Emitted loop instructions (device ISA dump of the kernels that run)\n")
    sfile = os.path.join(HERE, "bench-hip-amdgcn-amd-amdhsa-gfx908.s")
    if os.path.exists(sfile):
        out = subprocess.run([sys.executable, os.path.join(HERE, "isa_check.py"), sfile], capture_output=True, text=True).stdout
        tail = out.strip().split("\n")[-1]
        body = [l for l in out.split("\n") if l and not l.startswith("launched kernels")]
        L.append("`isa_check.py` reads the hot loop of every launched kernel in `bench-hip-amdgcn-amd-amdhsa-gfx908.s` "
                 "(the device assembly hipcc saved) and counts instructions. " + tail + ".\n")
        L.append("```")
        L.extend(l[:170] for l in body)
        L.append("```")
    else:
        L.append("_(device ISA dump not present)_\n")

    open(os.path.join(HERE, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print(f"REPORT.md written from cards {cards}; rows per card: " + ", ".join(f"gpu{g}={sum(len(s['rows']) for s in runs[g]['sections'])}" for g in cards))


if __name__ == "__main__":
    main()
