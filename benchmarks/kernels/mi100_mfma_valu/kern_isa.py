#!/usr/bin/env python3
"""Loop analysis of one kernel in a gfx908 device ISA dump.
Usage: kern_isa.py <file.s> <mangled-prefix> [mfma-count]"""
import re, sys, collections
src, pref = sys.argv[1], sys.argv[2]
want = int(sys.argv[3]) if len(sys.argv) > 3 else 16
L = open(src).read().split("\n")
a = next(i for i, l in enumerate(L) if l.startswith(pref) and ":" in l and not l.strip().startswith(".") and ".type" not in l)
b = next(i for i in range(a, len(L)) if L[i].startswith(".Lfunc_end"))
body = L[a:b]
mn = re.compile(r"^\s+([a-z][a-z0-9_]+)")
h = collections.Counter(mn.match(x).group(1) for x in body if mn.match(x))
spill = sum(1 for x in body if "Spill" in x or "Reload" in x)
print(f"kernel {pref}: {sum(h.values())} instrs; scratch spill/reload ops: {spill}; LDS-byte meta: " +
      str([l.strip() for l in L[b:b+40] if "group_segment_fixed_size" in l or "next_free_vgpr" in l or "next_free_sgpr" in l]))
lab = re.compile(r"^(\.L[A-Za-z0-9_]+):"); targets = collections.defaultdict(list)
for i, l in enumerate(body):
    m = lab.match(l)
    if m: targets[m.group(1)].append(i)
br = re.compile(r"\s(s_branch|s_cbranch_\w+)\s+(\.L[A-Za-z0-9_]+)")
best = None
for i, l in enumerate(body):
    m = br.search(l)
    if m and m.group(2) in targets and targets[m.group(2)][0] < i:
        t = targets[m.group(2)][0]; seg = body[t:i+1]
        nm = sum(1 for x in seg if "v_mfma" in x)
        if nm == want and (best is None or len(seg) < len(best[1])):
            best = (t, seg)
if not best:
    print("no loop with", want, "MFMAs found"); sys.exit(0)
t, seg = best
ins = [x.strip() for x in seg if x.strip() and not x.strip().startswith((";", ".", "/*"))]
pos = [k for k, x in enumerate(ins) if "v_mfma" in x]
hh = collections.Counter(mn.match(x).group(1) for x in ins if mn.match(x))
print(f"hot loop: {len(ins)} instrs; MFMA positions: {pos}")
print("  instrs between consecutive MFMAs:", [pos[k+1]-pos[k]-1 for k in range(len(pos)-1)])
print("  ", dict(hh.most_common(18)))
print("  waits:", collections.Counter(x.split()[1] for x in ins if "s_waitcnt" in x))
w0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
for k in range(max(0, pos[0]-2), min(len(ins), pos[0]+60)): print("     ", ins[k][:100])
