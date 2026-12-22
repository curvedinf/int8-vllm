# Why the weight-streaming GEMM reads at a third of the card's read rate

Three stand-alone benches on the shape of `gate_up`'s per-rank weight in Muse
Glimmer 1.5 30B INT4 (9984 x 3328 bytes, K = 6656 in 4-bit codes), one MI100 at
the 105 W cap. They locate the limit of `w4a8_stream.hip` and show the inner
loop that lifts it. Build and run on an idle card:

```bash
for f in wpattern wpattern2 wpattern3; do
  /opt/rocm/bin/hipcc -O3 --offload-arch=gfx908 -o /tmp/opencode/$f $f.hip && HIP_VISIBLE_DEVICES=3 /tmp/opencode/$f
done
PYTHONPATH="$PWD:$PWD/../int8-aiter" HIP_VISIBLE_DEVICES=3 .venv/bin/python \
  benchmarks/kernels/mi100_w4a8_qad/stream_gemm_bench.py      # the served kernel, a shape a line
```

| kernel | GB/s | what it reads |
|---|---|---|
| the served GEMM at M = 4-16 (`stream_gemm_bench.py`) | 247-272 | weights and activations, the kernel's own loop |
| `wpattern.hip`: the loads alone at the kernel's address sequence | 731 | 624 wavefronts, a column's two 64-byte lines a block; a contiguous stream reads 750; more wavefronts read slower (631 at 1248, 480 at 2496) |
| `wpattern2.hip`: the kernel's structure around the same loads | 312-368 | a wait, LDS staging, a barrier and eight MFMAs a half-block; one wavefront a block and a four-deep ring give 368; two to eight times the wavefronts give 248-331 |
| `wpattern3.hip`: four half-blocks an iteration | 583 | one wavefront a block, a four-deep ring, one barrier, 32 MFMAs from two independent groups |

So neither the memory pattern nor the occupancy limits the kernel: its serial
chain does. Each half-block is about 1.7 us a KB a wavefront with 1.3 wavefronts
a SIMD to hide nothing. Working four half-blocks (4 KB) an iteration overlaps
the MFMAs' latencies and outlasts the memory latency. The arithmetic is the
kernel's: the per-group int32 dot is exact under any grouping, so a restructured
kernel is bit for bit with the served one. `wpattern3.hip` also keeps two
variants that are not designs (its header says which and why).

`stream_split_bench.py` sweeps the K split on the served kernel (more splits slow the wide layers
and speed `down` and `qkv`; the split is Meta's rule, so it is not a lever). The measurements and
the plan are in `agents/scratch/glimmer15.md`.
