#!/usr/bin/env python3
"""Loop-body check of the gfx908 device ISA dump for the kernels the bench
actually launches: MFMA with ACC_ELEMS x CH <= 64, VALU at CH 1/4, all mixed.
Prints each launched kernel's hot-loop instruction histogram and flags
scratch/global traffic or s_waitcnt inside the loop."""
import re, subprocess, sys
src = sys.argv[1]
lines = open(src).read().split("\n")
label = re.compile(r"^([A-Za-z_][$A-Za-z0-9_.]*):"); mn = re.compile(r"^\s+([a-z][a-z0-9_]+)")
ACC = {"I8_32x32x8": 16, "I8_16x16x16": 4, "I8_4x4x4": 4, "I8_32x32x4": 32, "I8_16x16x4": 16,
       "F16_32x32x8": 16, "F16_16x16x16": 4, "F16_32x32x4": 32, "F16_16x16x4": 16,
       "BF16_32x32x2": 32, "BF16_16x16x2": 16, "BF16_16x16x8": 4, "BF16_32x32x4": 16,
       "F32_32x32x1": 32, "F32_16x16x4": 4}
cur = None; inloop = False; hist = {}
for ln in lines:
    m = label.match(ln)
    if m:
        cur = m.group(1); inloop = False; continue
    if cur is None: continue
    if "This Inner Loop Header" in ln: inloop = True; continue
    if inloop:
        if ln.startswith(("L", ".L", ";")): inloop = False; continue
        m = mn.match(ln)
        if m and m.group(1) != "s_cbranch_scc1":
            hist.setdefault(cur, {})[m.group(1)] = hist.setdefault(cur, {}).get(m.group(1), 0) + 1
launched = 0; flagged = 0
for k, h in hist.items():
    dem = subprocess.run(["c++filt", k], capture_output=True, text=True).stdout.strip().replace(" ", "")
    m = re.search(r"<([A-Za-z0-9_]+)(?:,[A-Za-z0-9_]+)?,([0-9]+)(?:,[0-9]+)?", dem)
    kind = "mfma" if "mfma_kernel" in dem else "valu" if "valu_kernel" in dem else "mixed"
    if kind == "mixed":
        m2 = re.search(r"<([0-9]+),([0-9]+),([0-9]+)>", dem); nm = f"mixed<{m2.group(1)},{m2.group(2)},{m2.group(3)}>"; ch = 1
    else:
        op, ch = m.group(1), int(m.group(2))
        if kind == "mfma" and ch * ACC[op] > 64: continue
        if kind == "valu" and ch not in (1, 4): continue
        nm = f"{kind[0]} {op} ch={ch}"
    launched += 1
    bad = [i for i in h if i.startswith(("buffer_", "scratch_", "flat_", "global_", "ds_", "s_waitcnt"))]
    if bad: flagged += 1
    top = ", ".join(f"{i}x{c}" for i, c in sorted(h.items(), key=lambda kv: (-kv[1], kv[0])) if not i.startswith(("s_add", "s_cmp")))
    print(f"{nm:30s} | {'!! ' + ','.join(sorted(bad)) + '  ' if bad else ''}{top[:140]}")
print(f"\nlaunched kernels: {launched}; with in-loop scratch/global/waitcnt: {flagged}")
