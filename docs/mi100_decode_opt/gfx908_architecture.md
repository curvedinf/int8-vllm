# MI100 (gfx908) capabilities measured on this host

Hardware facts and measured arithmetic/interconnect rates that the Qwen4
kernel work on this fork is built on. Everything below was measured on the
four MI100s of the reference host under the fixed 105 W cap; the numbers are
in MACs per cycle per compute unit (clock-independent) wherever a clock is
involved, because the loaded shader clock moves between 495 and 962 MHz with
temperature and power. Sources: `benchmarks/kernels/gfx908/` (build and run
instructions in each file); raw sweep output in
[`gfx908-pipe-sweep.txt`](gfx908-pipe-sweep.txt).

## Compute unit and memory system

| Property | Value | Source |
| --- | --- | --- |
| Compute units | 120, four SIMDs each, 64-lane wavefronts | `rocminfo` |
| Workgroup | up to 1024 threads | `rocminfo` |
| Local data share (LDS) | 64 KiB per CU (Triton reports a 65536-byte limit) | kernel compile |
| L2 cache | 8 MiB | `rocminfo` |
| VGPR spill behaviour | the sparse-attention kernel compiles with 32 KiB shared, no spills | Triton kernel metadata |
| Clock under load | 962 MHz cool, 731 MHz at ~70 C, 495 MHz on the worse-leakage card at ~80 C; the cap binds at 101-118 W in every sustained kernel | sweep `W`/`MHz` columns, 1 Hz clock records |

## Arithmetic pipes

Rates are MACs per cycle per CU; peak is the instruction's architectural rate,
measured is what a loop of independent chains attains with 1920 waves in
flight.

| Pipe | Instruction | Peak | Measured | Note |
| --- | --- | --- | --- | --- |
| Matrix core (MFMA), fp16 | `v_mfma_f32_32x32x8f16`, `v_mfma_f32_16x16x16f16` | 512 | 448-510 | 184.6 TFLOPS at 1.5 GHz; 89.8 TMAC/s at 731 MHz, 60.7 at 495 MHz |
| Matrix core, int8 | `v_mfma_i32_32x32x8i8`, `v_mfma_i32_16x16x16i8` | 512 | 483-532 | same rate as fp16 (gfx908 int8 has the fp16 K-depth; the wider 32x32x16 / 16x16x32 shapes are CDNA2+ only) |
| Matrix core, 4x4x4 shapes | `v_mfma_*_4x4x4*` | 32 | 28 | 18x slower than 32x32x8: never tile at M=4 |
| VALU fp32 FMA | `v_fma_f32` | 64 | 54 | |
| VALU packed fp16 FMA | `v_pk_fma_f16` | 128 | 106 | |
| VALU fp16 dot | `v_dot2_f32_f16` | 128 | 107 | |
| VALU int8 dot | `v_dot4_i32_i8` | 256 | 220 | |
| VALU int4 dot | `v_dot8_u32_u4` | 512 | 411 | int4 dot on the vector ALU equals the matrix-core rate |

The matrix core and the VALU issue independently, so an int4 dot stream can
run under an MFMA stream. Measured overlap (MFMA + `v_dot8_u32_u4`):

| Mix (MFMA : dot8 per iteration) | MFMA | VALU | Sum | Power |
| --- | --- | --- | --- | --- |
| f16 32x32x8 alone | 493 | 0 | 493 | 180 W burst, 912 MHz (cool) |
| f16 32x32x8 + dot8, 1:8 | 415 | 208 | 623 | 105 W, 567 MHz |
| f16 32x32x8 + dot8, 2:4 | 533 | 67 | 600 | 102 W, 559 MHz |
| i8 32x32x8 + dot8, 1:8 | 380 | 190 | 571 | 118 W, 754 MHz |
| i8 16x16x16 + dot8, 2:8 | 409 | 204 | 613 | 112 W, 782 MHz |

Dual issue adds up to about +25% aggregate MACs per cycle, and the extra
switching draws the card to its power cap, which lowers the clock and keeps
part of that gain. VALU fp16 work (`v_pk_fma_f16`, `v_dot2_f32_f16`) under
MFMA gains nothing: 393-460 + 49-58 is within noise of MFMA alone, because
both compete for the same power and the fp16 VALU rate is a quarter of the
matrix core's. The int4 pipe therefore only pays when there is int4 data to
multiply (W4 weights against 4-bit activations); it cannot accelerate fp16
math such as the hyper-connection projections or the sparse attention.

## Interconnect

All four GPUs are one XGMI hop apart (full mesh, `rocm-smi --showtopo`
weight 15 for every pair). Peer copy bandwidth measured with 64 MiB
`copy_` between GPU 0 and each peer: **52-55 GB/s** per direction
(`xgmi_bench.py`). The custom all-reduce's one-shot and two-shot variants
in this fork are tuned against that number (`VLLM_TP_CAR_MAX_BYTES`).

## What this means for the Qwen4 kernels

- The sparse-attention Triton kernel achieves about 21 MACs/cycle/CU at
  the production shape (68.8 GMAC in 27.8 ms at 962 MHz), far below even
  the 128 that its 4-valid-row MFMA tiles allow (BLOCK_M=16 with the four
  query heads of a token, 25% of a 32x32x8's rows). It is bound by the
  vector work around the MFMA (int8 to fp16 dequantisation of every K and
  V element, two VALU ops per MAC at a 54-106 MACs/cycle/CU VALU rate), not
  by the matrix core. A faster version must cut VALU work per MAC: fold
  the G128 scales into per-group partial products instead of multiplying
  every element, and keep K and V dequantisation out of the inner loop.
- The hyper-connection projections are fp16 MFMA work replicated on every
  rank (141 GFLOP per layer per rank at M=8192), already near the matrix
  core's rate at the capped clock; the elementwise combine/norm/gate-mix
  kernels around them are memory-bound and are where the slow card loses
  twice the time.
- int8 W8A8 for the hyper-connection or indexer weights would not be
  faster: on gfx908 int8 MFMA runs at the fp16 rate and those weights are
  small, so no bandwidth is saved. It would only change numerics.

## MFMA register layout (fp16 16x16x16, measured)

`mfma16_layout_probe.cpp` runs the instruction with one-hot operands and
reads the result back per lane. For the 64-lane wave, each lane holding four
elements `i = 0..3`:

| Operand | Element held by lane `l`, element `i` |
| --- | --- |
| A (16 rows x 16 k) | row `l % 16`, k `(l // 16) * 4 + i` |
| B (16 k x 16 columns) | column `l % 16`, k `(l // 16) * 4 + i` |
| C / D (16 rows x 16 columns, fp32) | column `l % 16`, row `(l // 16) * 4 + i` |

So for a QK^T tile both the Q row and the key column need four consecutive
k values per lane (8-byte loads), and the score of (row, column) lives in
lane `column` at element `row // 4` of register group `row % 4`. The
32x32x8 shape uses the same lane rule with 32 rows and columns over the
lane's 16 accumulators.

## MFMA issue latency and the wavefront count that feeds the pipe (measured)

`mfma_latency_bench.py` (483 blocks x 256 threads, one 16x16x16 fp16 MFMA per
step, 16 steps per iteration) separates the pipe's throughput from the
per-instruction latency:

| Configuration | ns per wavefront-MFMA per CU | rate per CU |
| --- | --- | --- |
| 4 wavefronts per CU, one dependent chain | ~13.2 | 310 GMAC/s |
| 4 wavefronts per CU, 4 or 8 independent chains | ~13.2 | 310 GMAC/s |
| B operand from LDS (hoisted or just-in-time) vs registers | no difference | |

Two facts follow. (1) One MFMA retires only after roughly 200-300 cycles, so a
wavefront that depends on the previous result issues one MFMA per latency;
the pipe reaches its throughput only with enough independent work in flight.
The pipe sweep above reaches 512 MACs/cycle/CU because every iteration issues
many independent accumulations across 4 wavefronts. (2) In a 4-wavefront
block the per-wavefront instruction rate, not LDS bandwidth, is what limits a
dependent chain; feeding B from LDS costs nothing extra.

Inside a full attention kernel the same 16-step MFMA phase ran at ~65 ns per
wavefront-MFMA per CU even with eight independent chains (QSA union
attention, `qsa_union_attn.cu`), five times the isolated rate: the LDS reads,
the barrier structure and the softmax work around each step serialize the
wavefronts. Isolated instruction rates are an upper bound, not a prediction.

## Shared memory: one array, explicit offsets

hipcc (ROCm 7.1) treats function-local `__shared__` arrays in a kernel as
having lifetimes it may overlap: four declared 8 KB tile buffers plus a 2 KB
staging buffer compiled to a 18-26 KB group segment, so the second buffer
pair aliased the first and odd tiles read corrupted data. The group segment
size is visible with `clang++ -x hip --offload-device-only -S` as
`.amdhsa_group_segment_fixed_size`. Declare one `__shared__` array and derive
pointers with explicit offsets; the planner and attention kernels do this.

Two more codegen faults seen on this toolchain while writing those kernels:
a `break` out of a loop containing inline-asm `ds_cmpst_rtn_b32` faults with
an LDS aperture violation, and a loop-exit by rewriting the loop counter hung
the card at one table size. A `while (r < n && !hit) { ...; ++r; }` form with
a hit flag is stable. Run every GPU test build under `timeout`.
