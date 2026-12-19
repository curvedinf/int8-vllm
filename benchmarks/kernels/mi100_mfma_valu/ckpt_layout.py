#!/usr/bin/env python3
"""Report the quantization layout of a packed q4_zpf16 checkpoint: group sizes and tensor
shapes for one decoder layer, lm_head and the embedding.
Usage: ckpt_layout.py <model-dir>"""
import json, os, struct, sys

d = sys.argv[1]
c = json.load(open(os.path.join(d, "config.json")))
q = c.get("quantization_config") or c.get("text_config", {}).get("quantization_config")
print("quantization_config:", json.dumps(q)[:1200] if q else None)
for k in ("quantization", "q4_zpf16", "group_size", "ignored_layers", "modules_to_not_convert"):
    if k in c:
        print(f"config[{k!r}]:", json.dumps(c[k])[:600])
idxf = os.path.join(d, "model.safetensors.index.json")
wm = json.load(open(idxf))["weight_map"] if os.path.exists(idxf) else {}
pats = sys.argv[2:] or ["layers.3.self_attn", "layers.3.mlp.down_proj", "layers.3.mlp.gate_proj", "lm_head", "embed_tokens"]
names = [k for k in wm if any(p in k for p in pats) and "vision" not in k and "audio" not in k]
files = sorted(set(wm[k] for k in names))
shapes = {}
for f in files:
    with open(os.path.join(d, f), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k in names:
        if wm.get(k) == f:
            shapes[k] = (h[k]["dtype"], tuple(h[k]["shape"]))
for k in sorted(shapes):
    print(f"  {k}: {shapes[k]}")
# derive group sizes: scale shape [N, G] with K = 2 * qdata.shape[1]
by = {}
for k, (dt, sh) in shapes.items():
    base = ".".join(p for p in k.split(".") if p not in ("scale", "offset", "qdata", "weight", "zeros", "scales"))
    by.setdefault(base, {})[k.split(".")[-1]] = (dt, sh)
print("\nderived:")
for base, parts in sorted(by.items()):
    qd = next((v for n, v in parts.items() if "qdata" in n or "weight" in n), None)
    sc = next((v for n, v in parts.items() if "scale" in n), None)
    if qd and sc and len(qd[1]) == 2 and len(sc[1]) == 2:
        print(f"  {base}: qdata {qd[1]} {qd[0]}, scale {sc[1]} {sc[0]} -> K={2 * qd[1][1]}, G={sc[1][1]}, group size={2 * qd[1][1] // sc[1][1]}")
    else:
        print(f"  {base}: {parts}")
