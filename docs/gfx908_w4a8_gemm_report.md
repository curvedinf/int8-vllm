# gfx908 W4A8 QAD GEMM: ROCm library state and the Muse Glimmer 1.5 kernel

Engineering report, 2026-12-19. Hardware: 4x AMD Instinct MI100 (gfx908) at the machine's
105 W cap. Raw-instruction measurements are in [gfx908_mfma_valu_benchmark.md](gfx908_mfma_valu_benchmark.md);
this report covers what the installed GEMM libraries deliver, the local-fork tuning, and the
first kernel for Muse Glimmer 1.5's packed int4 weights.

## Contract

The target's linears use Meta's `q4_zpf16_a8` inference numerics. The deployed checkpoint
(`~/models/Muse-Glimmer-1.5-30B-INT4`, `quantization_config.group_size = 256`; the gs=32
formats apply to the vision encoder):

```
y[m,n] = a_scale[m] * sum_g scale[n,g] * ( dot_g(q[n,:], a[m,:]) + offset[n,g] * asum_g[m] )
```

- `q`: uint4 codes, groups of 256 along K; `scale`, `offset` fp16 `[N, K/256]`.
- `a`: int8 codes per token with one fp16 `a_scale` per token.
- `dot_g` and `asum_g` are exact int32; each group term is FP32; output BF16.
- Acceptance is Meta's own bound (`test_q4_zpf16_a8_linear.check_linear`): error at most
  `|exact| * 2^-8 + residual * 2^-21 + colmax|exact| * 2^-16`, exact being the double-precision
  formula.

Stored tensors are used as shipped: `weight_packed` uint8 `[N, K/2]` in Meta's packed layout
(within each 256-block, byte `j` holds code `j` in the low nibble and code `128 + j` in the
high nibble), so k-steps 0-15 of a block read the low nibbles of bytes `8s + 4(l/32) .. +3`
and k-steps 16-31 the high nibbles of the same bytes. No repack and no dequantization.

## Facts that decide the kernel design (measured)

| Fact | Measurement |
|---|---|
| A wavefront runs one `v_mfma_i32_32x32x8i8` at a time: 64 cycles each | `accvgpr_micro`: 257 cycles per 4 independent MFMAs at 1-4 waves/CU |
| Per CU quad: one MFMA slot per 64 cycles = 8192 MACs, and 16 VALU wave-instructions | raw bench: 512 MACs/cycle/CU and ~0.9 VALU instructions/cycle/CU at full occupancy; 0.09 per cycle per wavefront with 4 chains |
| A wavefront's own VALU work runs while its MFMA is in flight | `accvgpr_micro2` mode 3: 256 adds before 4 MFMAs still take 257 cycles |
| Accumulator zero-writes and read-outs after MFMAs do not overlap | `accvgpr_micro`: 4 MFMAs + 64 reads = 566 cycles; reads of untouched accumulators = 44 cycles per 64 |
| VALU work per MFMA for this numerics | group 32: 16 (one read, one convert, two FMAs for each of 16 outputs per 4 MFMAs) plus ~10 for operands, i.e. over the quad's 16-instruction budget; group 256: 2 plus ~10 |
| Global loads must read whole contiguous lines | loading 16 bytes in each of 64 rows per instruction saturated L2/HBM with partial lines: 39.3 ms vs 16.2 ms without loads, same kernel |

Consequences: one wavefront per quad issuing MFMA continuously (four per block), a 32x128 tile
per wavefront (four MFMA per k-step, 64 accumulators per lane), and at group size 256 about 9
VALU instructions per MFMA, inside the budget.

## What the installed libraries deliver

Measured in the serving venv (torch 2.13.0+rocm7.14.0 with its bundled rocBLAS and hipBLASLt,
plus the fork's aiter `gemm_a8w8_CK`), steady state, at the Muse Glimmer 1.5 TP4 shard shapes
(`gemm_bench.py`; full tables in the benchmark report). Best rows per kind on GPU 1:

| Shape | aiter CK int8, untuned | hipBLASLt int8 | rocBLAS bf16 | rocBLAS fp16 |
|---|---|---|---|---|
| gate_up, M=8192 (N=9984, K=6656) | 61.0 TOPS | 42.4 | 25.3 | 46.0 |
| down, M=8192 (N=6656, K=4992) | 62.3 | 41.6 | 28.3 | 49.4 |
| lm_head, M=2048 (N=50512, K=6656) | 63.3 | 41.9 | 31.1 | 50.4 |
| o_proj, M=512 (N=6656, K=1024) | 50.3 | 37.9 | 6.4 | 35.3 |
| qkv, M=8192 (N=1280, K=6656) | 55.4 | 44.3 | 27.7 | 49.6 |
| any, M=32 | 9.8-16.8 (160-280 GB/s) | 15-16 | 4-8 | 6-10 |

Against 94-101 raw int8 TOPS per card and 1.23 TB/s. rocBLAS fp16 and bf16 run their MFMA units
at 92-94% of the dtype's per-cycle peak but at 380-540 MHz under the cap; the int8 libraries sit
at 55-65% at large M; nothing streams weights near HBM speed at small M; skinny shapes starve.

### Local-fork fix: CK tuned for the Glimmer shapes

`int8-aiter` ships a CK tuner (`csrc/ck_gemm_a8w8/gemm_a8w8_tune.py`). None of the 50 Glimmer
shapes had a tuned row, so the production `gemm_a8w8_CK` fell to its `splitK=0` heuristic.
Tuned results (tuner's own timing, appended to `aiter/configs/a8w8_tuned_gemm.csv`):

| Shape | M=16 | M=128 | M=512 | M=2048 | M=8192 |
|---|---|---|---|---|---|
| qkv (1280 x 6656) | 5.1 TOPS / 164 GB/s | 29.1 | 49.7 | 66.8 | 67.1 |
| o_proj (6656 x 1024) | 6.3 / 203 | 30.4 | 50.9 | 55.4 | 52.2 |
| gate_up (9984 x 6656) | 12.1 / 380 | 44.1 | 65.3 | 70.8 | 68.8 |
| down (6656 x 4992) | 13.9 / 437 | 42.2 | 59.2 | 66.0 | 65.2 |
| lm_head (50512 x 6656) | 10.1 / 318 | 43.1 | 62.8 | 66.5 | 65.4 |

Every best row is `splitK=0`: the CK kernel set has no split-K kernel that wins on these shapes,
so tuning lifts large-M int8 to 65-71 TOPS and mid-M by up to 2.5x but leaves the small-M
bandwidth problem (160-440 GB/s) in place.

Verified with the JIT modules rebuilt from the updated table in a scratch `AITER_JIT_DIR`
(ninja and the ROCm build environment on PATH; 17 minutes for `module_gemm_a8w8`), same
benchmark as the untuned rows above, GPU 3 against the untuned GPU 1/GPU 2 measurements:

| Shape | M=32 | M=128 | M=512 | M=2048 | M=8192 |
|---|---|---|---|---|---|
| qkv | 13.0 TOPS (1.33x) | 31.8 (2.76x) | 50.7 (1.40x) | 63.4 (1.51x) | 65.3 (1.29x) |
| o_proj | 20.8 (1.32x) | 37.1 (1.16x) | 51.5 (1.22x) | 55.0 (1.21x) | 54.5 (1.23x) |
| gate_up | 21.2 (1.73x) | 45.2 (1.19x) | 66.0 (1.37x) | 73.7 (1.40x) | 51.3 (1.01x) |
| down | 19.4 (1.69x) | 39.9 (1.18x) | 62.1 (1.33x) | 70.7 (1.36x) | 65.3 (1.28x) |
| lm_head | 19.8 (1.72x) | 46.8 (1.27x) | 68.9 (1.47x) | 72.5 (1.38x) | 71.0 (1.70x) |

Median 1.33x over the 25 pairs, minimum 1.01x. The near-flat row is a caveat about the tuner:
it times each candidate in short bursts, so at gate_up M=8192 it picks a kernel that then runs at
491 MHz under sustained load at the cap. Candidates for the hot shapes should be re-timed under
sustained load before the choice is trusted. M=32 stays at 160-280 GB/s everywhere.

No installed library implements packed int4 weights with per-group scales, so the Glimmer GEMM
has to be written for gfx908 whatever the state of rocBLAS.

## W4A8 QAD kernel prototype

`benchmarks/kernels/mi100_w4a8_qad/w4a8_gs256.hip`: standalone HIP, CUDA-free, with its own
double-precision reference and Meta's bound. Correct on every case tried (partial tiles, partial
stages, K=6656 with 26 groups, M up to 1024 x 9984, extreme scales and offsets): zero outputs
outside the bound in all ten cases.

Design: 256 threads = four wavefronts; block tile 128 rows x 128 columns; each wavefront owns 32
rows and 128 columns (four MFMA per k-step, 64 accumulators per lane). A stage is a quarter group
(64 k). Activations and weights go global -> registers -> three-deep LDS ring, two register sets
alternating so each stage's loads are in flight for two stages. Each load instruction reads 1 KB
contiguous (16 rows or columns x 64 stage bytes). Grid is column-tile fastest.

Throughput on GPU 3 at the 105 W cap (2*M*N*K per call):

| M, N, K | ms | TOPS | MFMA utilisation |
|---|---|---|---|
| 8192, 9984, 6656 | 27.6 | 39.5 | 42% |
| 2048, 9984, 6656 | 7.1 | 38.3 | 39% |
| 512, 9984, 6656 | 1.9 | 36.3 | 36% |
| 128, 9984, 6656 | 0.56 | 30.4 | 27% |
| 2048, 6656, 5120 | 3.5 | 39.6 | 41% |
| 2048, 50512, 6656 | 35.8 | 38.4 | 42% |
| 256, 6656, 1024 | 0.11 | 32.3 | 30% |
| 32, 9984, 6656 | 0.50 | 8.6 | 7% |

Progression at 8192 x 9984 x 6656: 37.7 ms with group size 32 (wrong group size for this model);
39.0 at group 256 before the access pattern was fixed; 27.6 after coalesced loads and the
ping-pong register pipeline. Removing all global loads from the 39.0 ms version gave 16.2 ms, and
MFMAs alone 13.8 ms, which is the target this structure can reach.

Where the remaining time goes (rocprofv3 on the 27.9 ms version): per wavefront and group the
MFMA unit is busy 42% of the time, the VALU 44%, idle 14%. The VALU executes 2,024 instructions
per wavefront per group against a budget of about 760: the stage loop is 979 instructions for
32 MFMAs, of which 256 are accumulator-register moves and about 200 are selects and register
copies from two runtime conditions (zero-or-accumulator as the MFMA's C operand, low-or-high
nibble). Resolving those at compile time (version 7) was correct but slower (33.4 ms): the
compiler then used all 256 VGPRs. The kernel is still below tuned CK W8A8 (65-71 TOPS).

The tile kernel takes K slices (a stage maps to its half-block, 64-byte half and nibble
side from the slice's start parity; group boundaries from the absolute k): correct in 28 cases
including the TP4 `down_proj` shards, normal and extreme scales.

Where its time went (ablations on the 2026-12-19 GPU 2, 8192 x 9984 x 6656): with every MFMA
removed the kernel still took 95% of its time, with L2-resident loads 92%, both 86% -- it was
not arithmetic- or memory-bound. The ISA showed why: with the group-end test, the nibble side
and the zero-or-accumulator operand decided at runtime, the compiler kept the ~360-instruction
epilogue in every stage as masked-off code that is still fetched and issued, 730 instructions
per stage per wavefront against a 2,048-cycle MFMA chain: issue-bound. With those decided at
compile time and the loop restructured (a leading half group if the slice starts inside one,
unrolled whole groups of four stages and the epilogue, a trailing half group) a stage is ~320
instructions and the kernel is ~25% faster with 216 registers instead of 256:

| M, N, K (GPU 2) | before | after |
|---|---|---|
| 8192, 9984, 6656 | 31.0 ms, 35.1 TOPS | 25.0 ms, 43.6 TOPS (54%) |
| 512, 9984, 6656 | 2.06 ms | 1.61 ms |
| 2048, 50512, 6656 | 39.8 ms | 33.4 ms |

Forming each lane's part of the group sum from its own activation words (the two halves meet
in the epilogue) drops a third of the LDS reads for another 1-2%. The structure is still about
half the time with MFMAs and real loads removed (13 of 25 ms); the rest is LDS traffic, ~150
instructions of address and bounds bookkeeping per stage, and the barrier per stage. Next there:
a bounds-free instantiation for M and N multiples of 128 (the masks are still issued when all
true), and less redundant B data in LDS.

## Weight-streaming kernel for M <= 64 and the activation quantizer

Sources (kernel, launcher): `vllm/model_executor/layers/quantization/fractional_q4/kernels/
{w4a8_stream.hip, w4a8_tile.hip, int8_act_quant.hip, bindings.cpp}`; harnesses in
`benchmarks/kernels/mi100_w4a8_qad/`. vLLM loads them as a JIT torch extension
(`fractional_q4/w4a8.py`, ~20 s once per source revision); `tests/quantization/
test_fractional_q4_w4a8.py` checks them against the torch reference (22 cases).

**The checkpoint's layout is the canonical one.** `packed_quant_config.json` declares
`packing_order: low_nibble_even_col` (element 2m in the low nibble of byte m), which the
existing torch reference already reads. Meta's inference kernels read a different layout that
their `pack_q4_zpf16_linear` builds from it: within each 256-element block, byte j holds code j
(low nibble) and code j + 128 (high nibble), "every q4_zpf16_a8 linear kernel reads this
layout; the embedding table keeps the canonical one". Both kernels here read that layout, so
`FractionalQ4LinearMethod` permutes the linear weights into it at load, as Meta's stack does (a
nibble permutation: same dtype, size, groups and values). An earlier note in this report had
the kernel layout as the checkpoint's; that was wrong.

`w4a8_stream.hip` — decode, M <= 64, any row shard:

- Numerics: Meta's `q4_zpf16_a8` contract — exact INT32 dot per 256-group on the MFMA unit
  (`v_mfma_i32_16x16x16i8`), FP32 group math `fma(fma(offset, asum, dot), scale, acc)`, the
  per-token FP16 scale applied once in FP32, BF16 output. Split-K copies Meta's small-M kernel:
  consecutive ranges of whole 256-groups, FP32 partials times the token scale, summed in split
  order (`SPLIT_K` 1, 2, 4, 8, 16).
- A block of four wavefronts owns 64 columns and all rows; a wavefront owns 16 columns and
  MT x 16 rows (MT = 1, 2, 4). Each iteration consumes a 128-code half-block: weights fetched
  once per 256-code block with two full 64-byte lines per column and exchanged through a
  per-wavefront LDS buffer (k-group slot rotated by column & 3); codes staged by the block as
  16-byte vectors into a swizzled LDS layout (piece `(2*kg + h) ^ (row & 7)`); eight k-steps of
  MT MFMAs from registers. Loads run three half-blocks ahead from a three-stage register ring
  with `s_waitcnt` counts that wait only for what the previous step issued. One barrier per
  iteration.
- A row shard is a range of whole 128-code half-blocks starting at the first byte of its first
  block (`hi0` says whether its first half-block is the high nibbles); the groups it touches
  carry their full-row scale and offset, and a shard that starts or ends inside a group has a
  lone half group (TP4 `down_proj`: K=4992 = 19.5 groups, odd ranks start inside one).
- Correct against Meta's bound (the double-precision reference and residual of
  `check_linear`) in 65 cases — 13 shapes x SPLIT_K 1, 2, 3, 4, 8, mid-group shards and both
  edges inside a block included — plus a one-hot position check (15 configurations, 0 wrong).

`int8_act_quant.hip` — Meta's `int8_act_quant` bit for bit: per-token
`fp16(max(amax * fp32(1/127), 2^-24))`, `clamp(rint(x / scale), +-127)` with a correctly
rounded division (Meta's reciprocal-multiply-plus-residual equals `torch.round(x.float() /
scale)`), INT32 group sums, NaN handling as Meta's. Codes are written in natural order (tile
kernel) and in MFMA A-operand order (streaming kernel). 63 cases against an IEEE FP32 host
reference (9 shapes x 7 input patterns). Under tensor parallelism the scale belongs to the
whole row: a rank whose input is a row shard runs pass 1 on its slice, all-gathers the amax,
and runs pass 2 with the maximum. Two launches: 14.5 us at M=8, 22 us at M=32 (K=6656).

Throughput on GPU 3 (sustained 105 W regime of the harness; weight bytes = N x shard bytes):

| Shape (per rank) | M=8 | M=16 | M=32 | M=64 |
|---|---|---|---|---|
| gate/up 9984 x 6656 | 131 us, 254 GB/s | 139 | 177 us, 188 GB/s | 372 |
| down 6656 x 4992 | | | 97 | |
| lm_head 50512 x 6656 | | | 865 | |
| q/k/v 1280 x 6656 | | | 35 (SPLIT_K 4) | |
| o_proj 6656 x 1024 | | | 22 | |

Progression on gate/up at M=32: 233 us (first barrier-per-iteration version) -> 194 (loads two
half-blocks ahead, explicit ring) -> 186 (pipelined k-loop, weights fetched once per block) ->
177 (vector LDS with swizzles, codes in MFMA order). Each step is 5-8%; the structure is now
within 2x of what the card sustains (below).

**What was learned, measured:**

- The cards hold a sustained power target of about 105 W. A trivial full-line read kernel does
  1.0 TB/s in a 1 ms burst (300 MHz, 35 W) and 502 GB/s sustained over 1.6 s (493 MHz,
  104.6 W). The GEMM harness (0.4 s runs) measures the sustained regime; serving lives there.
  In it, a kernel's time is roughly its dynamic energy over the headroom above the static power
  at the clock the governor picks, so bytes moved and instruction count decide, not latency:
  removing the barrier changed nothing, and each wavefront loading its own code pieces
  (v4: no LDS, no barrier) was 3.4x slower at M >= 2.
- L2-resident reads (`benchmarks/kernels/mi100_mfma_valu/l2bw.hip`): 5.9 TB/s with fully used
  64-byte lines, 1.1-1.4 TB/s for 16-byte pieces of separate lines. Every load instruction must
  consume whole lines.
- `clock64()` phase timers cost about 400 cycles each here and mislead; rocprofv3 counters work
  (`prof_read.py`; results under `<out>/<host>/<pid>_results.db`).
- Split-K does not help the wide shards (SPLIT_K 1 is best from 104 blocks up) and is essential
  for narrow ones (1280 columns: 20 blocks leave the card idle; SPLIT_K 4 takes q/k/v from 70
  to 35 us).

**Split-K in the tile GEMM (2026-12-20).** At the verify shape (M = 128: 32 sequences x 4
tokens) the tile kernel's 128-column tiles leave the card idle on the narrow shards (the
joined q/k/v + gate projection, 2304 columns, is 18 blocks on 120 CUs), and with one
wavefront an SIMD a block's time is its number of stages times the stage's chain:
104 stages took 303 us. `w4a8_tile_split_launch` runs SPLIT_K ranges of whole 256-groups
as one launch (block z is the split), each block an ordinary run of the kernel over its
slice (a split that begins the slice keeps a mid-group start, the others start on group
boundaries) that writes the FP32 partial times the token scale; the streaming GEMM's
reduction sums the partials in split order, Meta's small-M design. `w4a8.tile_split` (until
2026-12-22; see the next paragraph) took
the most splits whose tiles still fit one wave, six at most; a joined layer uses the split
its parts agree on, else runs its parts, so a column's arithmetic never depends on the
other columns of its GEMM. Measured at M = 128 on GPU 1 in a graph
(`agents/tmp/glimmer15/split_sweep.py`): q/k/v + gate 303 -> 121-125 us (split 6), down
287 -> 219 (split 2), o_proj 63 -> 56 (split 2); gate_up (78 tiles) gains nothing, every
split is a second wave. One launch matters: as SPLIT_K launches on one stream the splits
serialize and every shape got slower. Every output equals the float64 oracle told the
split bit for bit (`test_kernels_equal_the_inference_oracle_bit_for_bit`: 4 shapes x 7
splits, empty splits and the odd-rank shard included); against the unsplit kernel
0.004-0.011% of outputs move by one BF16 ulp, the rounding Meta's split design carries.
The reduction itself was 60 us for 8.5 MB (64 blocks of dependent scalar loads: latency,
not bandwidth); four outputs a thread and as many blocks as the outputs allow made it
about 15 us.

**The split is a function of shape alone (2026-12-22).** `w4a8.tile_split` chose the count from
M (six at 79-128 rows, three at 512, one at 1487 up), and a split is a summation order: the
first eight rows of a batch came out 0.1-0.4 BF16 units apart between 8 and 1487 rows, on every
layer's narrow GEMM. A prompt served from the prefix cache has only its last partial block
recomputed (79 of 21,967 tokens), so its rows took the small-M order where the same tokens
inside the 2048-token chunk took the other, from layer 0 on. The tile GEMM now takes
`w4a8.split_k`, Meta's rule for the GEMM's shape (the weight-streaming GEMM's split, which
never depended on M); `VLLM_FRACTIONAL_Q4_TILE_SPLIT` is gone (`VLLM_GLMIMMER_NO_SPLIT_K=1`
still forces one split on both). The same eight rows are bit for bit the same through either
kernel at every M from 8 to 2048 (`test_a_row_s_value_does_not_depend_on_the_batch_it_sits_in`,
4 shapes; qkv and the output gate, 4 and 8, no longer share a launch above M = 64, as at
M <= 64). The price is paid at the shapes that had a cheaper split: a layer's five linears
(Meta's split against the old one, a replayed graph on one card,
`agents/tmp/glimmer15/norm_gemm_invariance_diag.py`) 11767 against 11567 us at 2048 rows
(+1.7%), 3242 against 3106 at 512 (+4.4%), 1811 against 1778 at 256 (+1.9%) and 1193 against
1103 at 128 (+8.2%: o_proj and down_proj lose their split of two). Decode at C1-C8 (up to 64
rows) streams and does not change.

Served (ledger `GLIMMER15_TILE_GEMM_SPLITK_20261220`, on the FlyDSL-attention boot):
W1 C32 44k 199.2/210.3/222.9 ms a step against 205.2/221.0/229.1 (397.3/379.3/356.5
tok/s against 373.5/342.9/352.6), every repeat pair; the C12 workloads, whose decode
batches take the streaming GEMM, unchanged. Less than the kernel numbers promise (the
three shards 354 us a layer faster standalone, 18 ms a step): with the narrow shards on
every CU the card draws more power under the 105 W cap and the rest of the step runs
at a lower clock for it.

**In vLLM.** `FractionalQ4LinearMethod` sends every quantized fractional linear through the
kernels for every M and every shard (the streaming GEMM for M <= 64, the tile GEMM above):
 54 tests in `tests/quantization/` cover both kernels on full rows and the TP4 shards, the
 quantizer and the loader. Two things outside the GEMMs were needed for the reference
 numerics:
- `silu_mul.hip`: the MLP activation in Meta's eager order, `silu(gate)` rounded to BF16 before
  the product with `up` (the default of `q4_zpf16_a8_gated_linear`, "matches its unfused
  linear followed by F.silu(gate) * up bit for bit"). vLLM's `SiluAndMul` rounds once; the new
  kernel equals torch's `F.silu(gate) * up` on 163.6M elements and is what `MuseGlimmerMLP`
  uses when the kernels are built.
- `reference.inference_linear` (`VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE=1`): Meta's inference
  numerics computed by torch in float64, the oracle for the kernels. On random weights the
  kernels are BF16-identical to it on 99.996% of outputs (the rest one BF16 ulp, at rounding
  boundaries).

End to end on one card (TP1, no drafter, greedy, top-5 logprobs, the real checkpoint):

- **Kernels against the oracle: identical.** With `VLLM_GLMIMMER_NO_SPLIT_K=1` the kernel
  server and the oracle server produce the same 8 continuations and the same logprobs to every
  printed digit: max |d| 0.000000 over all 384 tokens and 1,920 top-5 entries. The oracle
  reproduces the kernels' FP32 arithmetic exactly (integer dot and sum exact in float64, one
  FP32 rounding per fma, the token scale in FP32), so this covers the load-time layout
  permutation, the quantizer, both GEMMs on prefill and decode batches, and the scale packing.
- **Split-K:** Meta's design scales each split's FP32 partial by the token scale before the
  ordered FP32 sum, so a split result differs from the unsplit one by one BF16 ulp in a few
  outputs (that was the whole of an earlier kernel-vs-oracle gap: mean 0.023 nats, prompt
  dependent). Against the oracle told the split, the kernel is identical in 270 (shape, split)
  cases. The kernels use split 1 from 80 column blocks up and a split only for narrow layers
  (q/k/v: 70 -> 35 us).
- **Against the fallback** (the fake-quantized BF16 GEMM, the eager QAD numerics): median 0.003
  nats per token on identical context (mean 0.039, worst 0.53 over 235 shared-prefix tokens),
  diverging only where the top two tokens are within that margin; both produce coherent code
  and arithmetic. The difference is the rounding of weights to BF16 in the eager chain,
  accumulated over 52 layers, and is the intended change.
- Each server is reproducible across boots and runs (identical logprobs), and the MLP
  activation order (below) does not move these logprobs at the printed precision.

## What a decode step is made of (TP4, the production recipe)

The first TP4 boot of the recipe (`TP=4`, DFlash-2 at NS=15, 1M context, 20.77 GiB of KV per
rank) serves coherent greedy text, and its kernels are the same ones validated above. Its decode
step, however, was GPU-bound at 70-83 ms even for a single stream, against the 23 ms the five
GEMMs of a layer need. The step was taken apart with what works on this stack: the fork's
graph-safe step phases (`[pphase]`, `[graphtime]`) on the live server, and standalone
microbenchmarks of each piece on the same cards (`agents/tmp/glimmer15/`: `rccl_coll.py`,
`attn_bench.py`, `node_overhead.py`). The external tracers do not work here: rocprofv3's kernel
tracing spins every worker queue at the first traced dispatch, the torch profiler records CPU
ops only, and event pairs captured inside a graph cannot be queried across replays.

Without the drafter (greedy, short prompts), before the row-amax fix below: **C1 14.0 tok/s
(70.7 ms/step), C8 91.5 tok/s (87 ms/step), C32 316 tok/s (101 ms/step)**. All CPU phases of a
step together take ~6 ms; the target's forward graph alone replays in 82.7 ms at M = 1. The
pieces, per step at M = 16:

| Piece | Measured | Per step |
|---|---|---|
| 5 GEMMs per layer (the kernels above) | 0.43 ms per layer | ~23 ms |
| **Row-amax all-gather, 2 per layer** (RCCL, `[16, 1]` fp32) | 225 us in a graph | **22-23 ms** |
| ~100 small kernels per layer: RMSNorm as ~10 eager ops x 4, QK-norms, casts, quantizer passes, rotary, residual adds | 1.5 us per graph node, 25 us per eager-op norm | ~18 ms |
| Row-parallel all-reduce, 2 per layer (the fork's custom AR) | 21 us | 2.2 ms |
| Attention, 52 layers | 18-51 us per call | 1.2 ms |

That sums to the measured step. The largest item after the GEMMs was the exchange my W4A8 row
shards need: Meta's per-token scale is the amax of the *whole* row, which a rank holding a row
shard cannot know, and the first wiring moved it with an RCCL all-gather, whose cost on gfx908 is
~0.2 ms whatever the payload. It now goes through the custom all-reduce: a `[rows, tp]` matrix
whose `rank` column carries this rank's amax and is zero elsewhere sums to every rank's amax in
every column (one contributor per column, so the sum is exact), and the local maximum is the
value the all-gather produced — 53 us against 248 us on a real four-card custom all-reduce,
exact on every shape tried (`agents/tmp/glimmer15/amax_tp4_check.py`). `VLLM_FRACTIONAL_Q4_AMAX_ALL_GATHER=1`
keeps the earlier exchange for A/B runs.

That A/B, on the real checkpoint at TP4 (same prompts as the one-card probes, greedy, top-5
logprobs), turned out to be a correctness result as well. Against the one-card kernel server
(identical to the float64 oracle there):

| TP4 server | Shared-prefix token logprob, mean / max abs difference | First-token top-5 entries, mean / max | Same top-1 |
|---|---|---|---|
| custom all-reduce exchange | 0.031 / 0.46 | 0.23 / 0.85 | 8 of 8 |
| all-gather exchange | 0.120 / 1.09 | 0.63 / 1.53 | 5 of 8 |

With the all-gather the four-card server drifted from the first generated token ("The quick
brown fox" continuing with " is" at -1.66 instead of " jumps" at -0.28) while still reading
as coherent text; the custom all-reduce exchange leaves TP4 as far from the one-card server as
its own kernels are from the eager numerics (a different split-K per layer and shape). Two
boots of the same exchange agree to every printed digit, and the prefill launch change below
leaves all 384 tokens and 1,920 top-5 entries unchanged.

With the drafter the step carries the verification batch (M = 16 at C1, 512 at C32) and the
draft; greedy acceptance of this 5-layer DFlash-2 draft, per position 0..14, is
`[0.94, 0.88, 0.75, 0.75, 0.69, 0.56, 0.56, 0.56, 0.50, 0.31, 0.25, 0.19, 0.12, 0.06, 0]` on
code and `[0.89, 0.51, 0.46, 0.46, 0.23, 0.14, 0, ...]` on factual prose: 8.1 and 3.7 tokens per
step, and the maximum 16 on text that is fully predictable.

Attention is negligible at short context and was the whole long-context cost. Measured per
layer-call (`agents/tmp/glimmer15/attn_bench.py`, `attn_blockm.py`):

| q4 global-attention kernel (13 layers) | generic launch | 128 rows, 4 warps |
|---|---|---|
| prefill chunk of 2048 tokens at 40k | 106 ms | 32 ms |
| prefill chunk of 2048 tokens at 10k | 23.5 ms | 7.4 ms |
| prefill chunk of 2048 tokens at 2k | 2.80 ms | 1.01 ms |
| decode, 32 streams at 40k | 4.4 ms | (decode keeps its launch) |
| verify, 32 streams x 16 rows at 40k | 34-73 ms | 48 ms (not default) |

The generic launch gives a program 16 rows, which at GQA 8:1 is two query tokens, so every
K/V tile is fetched and dequantized once per query pair: quadratic in a prefill chunk's
context. With 128 rows per program (`VLLM_UA_PREFILL_BLOCKM=128`, the lever the BF16 kernel
already had and the recipe now exports; the q4 launcher got it too) the same kernel is 3.3x
faster at every context. Before that, a single 40k prompt took 95 s to prefill (421 tok/s),
21.7k took 35 s and 10k 11.5 s. The kernel itself is compute-bound on dequantization — about
40 wavefront-instructions per 64 elements, with masked transposed byte loads — and its split-KV
path is off for verify batches (`q_len > 8`), which is where the rest of the long-context step
time sits: 48 ms per layer-call for 32 verify rows at 40k is still ~600 ms per step over 13
layers. The BF16 sliding-window layers stay at 225 us per layer at any context because they
read a window.

**The sliding-window layers were not windowed.** The recipe's first launcher passed
`--kv-cache-dtype-skip-layers '["sliding_window"]'`; the flag takes bare attention kinds, so the
server received one literal string that matched no layer and **all 52 target layers got q4 K/V**.
The q4 kernel has no window, so the 39 sliding-window layers attended over the whole context
and read blocks the KV manager frees as the window slides; the published checkpoint keeps them
in BF16. It was found by making the attention timer cover every path (`_attntrace_begin` in the
AITER backend, `VLLM_ATTNTRACE=1` in an eager boot) and counting: 52 layers on the q4 path,
none on the BF16 paths. With the bare token:

| NS=3, recipe sampling, 3 repeats | all layers q4, no window | 39 sliding-window layers BF16, windowed |
|---|---|---|
| W1 C32 at 44k: decode / step / request p50 | 102-113 tok/s / 0.67-0.73 s / 77-85 s | 218-238 / 0.33-0.37 s / 37-39 s |
| W1 C12 at 22k: decode / step | 115-129 tok/s / 0.22-0.25 s | 188-207 / 0.15-0.17 s |
| W2 C12 cold 2k: decode | 268-297 tok/s | 274-300 tok/s |
| Prefill, one request at 40k | 888 tok/s | 1173 tok/s |
| Per-position acceptance under sampling | 0.66, 0.42, 0.26 | 0.69, 0.47, 0.30 |

The long-context step was mostly this: 52 full-context layers instead of 13. The acceptance rose
because the target now matches what the drafter was trained against. `tests/test_glimmer15_launcher.py`
pins the argument list. Short-context logprobs moved by a mean of 0.035 (max 0.37) against the
previous four-card server, which is the K/V change on 39 layers. The one-card oracle
comparison above predates this fix and used the same attention on both servers, so it says what
it said about the linear kernels.

**The q4 attention kernel.** Its compiled main loop: 2,019 instructions per wavefront per
32-token tile, 40 of them MFMA. The rest is address arithmetic and nibble extraction for six
gathered loads (~380), masked-load selects and ordered compares (~215), the dequantization
arithmetic (~250), and layout conversions through LDS; 88k tile visits per call at 32 x 4 rows
and 44k put that at ~0.8 G wavefront-instructions against an issue capacity near 0.1 G per
millisecond. Hence 7.5 ms per layer-call whatever the KV splits (16-128 are equal; one sequence
alone takes 0.25 ms) and only 5-7% from loop pipelining. The tiled kernel keeps the arithmetic
and changes how a tile is fed: the 64 B of codes of a token are loaded as one row in the
cache's own order and the dot takes the transpose; the four per-token group values of scale and
offset are loaded once and broadcast instead of gathered four times; bf16((c + o) * s) is one
fma (bf16(fma(c, s, o * s)): c * s and o * s are exact in FP32 and both round the same exact
product once); full tiles load unmasked; and a tile that ends before the block's first query
position takes no causal mask. Per layer-call:

| shape | first kernel | tiled, 32-token tile (default) | tiled, 64-token tile (opt-in) |
|---|---|---|---|
| decode, 32 x 1 rows at 44k | 4.19 ms | 3.17 ms | 2.72 ms |
| verify, 32 x 4 rows at 44k | 8.50 ms | 6.55 ms | 5.61 ms |
| prefill chunk of 2048 at 40k | 35.5 ms | 27.8 ms | 24.1 ms |

At the default tile the output is the first kernel's or its BF16 neighbour (one output in
45,056 on a test case: only the softmax normalizer's summation order changes). At the
64-token tile the online softmax rescales at other points and attention outputs move by up to
3e-3 of the largest one, so that tile is `VLLM_Q4_ATTN_TILE=64`, not the default.
End to end at TP4 the default kernel leaves the top-1 the same at all 369 shared probe
positions, keeps 7 of 8 continuations and moves shared-prefix token logprobs by a mean of
0.0027 (max 0.16). For scale, Meta's split-K rounding on the one-card server, kept as the
reference design, moves them by a mean of 0.023 (max 0.45) and diverges 4 of 8 continuations.
Served, W1 C32 at 44k went from 218-238 to 252-284 tok/s.

**The RMSNorm.** Four per layer, each ten eager kernels in a graph:
`x.float()`, `pow`, `mean`, `+eps`, `rsqrt`, the broadcast multiply, `weight.float()`,
`+offset`, the scale multiply and the cast; with the two weightless QK norms that is about
2,080 of the ~5,000 small kernels of a forward. The per-row half (`float`, `pow`, `mean`,
`rsqrt`) has to stay torch's: the sum's order defines the result, and on ROCm torch's `rsqrt`
is the correctly rounded reciprocal square root, which no Triton expression reproduces
(`tl.rsqrt` differs by one unit on 11% of inputs, `1/sqrt` on 27%). The other five ops are
now one Triton kernel (`vllm/model_executor/layers/rmsnorm_apply.py`), with the same two
FP32 multiplies in the eager order and one round to BF16: bit-identical on 200 standalone
cases and in its tests (extreme magnitudes, zero rows, 3-D inputs), and it halves the norm:

| rows | eager, per norm | fused, per norm | 208 norms per forward |
|---|---|---|---|
| 128 (the C32, NS=3 verify batch) | 72 us | 37 us | 15.0 -> 7.7 ms |
| 512 | 325 us | 152 us | 68 -> 32 ms |
| 2048 (a prefill chunk) | 1,342 us | 645 us | 279 -> 134 ms |

Served, outputs identical to the previous server: prefill of one request 1364-1566 tok/s
(was 1253-1435); the step at C32 and 44k 0.28-0.31 s (was 0.29-0.32), at C12 and 22k 0.14-0.16 s.

**The joined projection.** The attention's qkv projection (N = 1280 per rank) and its output
gate (N = 1024) read the same input; at M = 128 each was a tenth of the card's blocks for
0.27 ms, a block's latency whatever N it is part of. After loading, the gate's packed rows
follow qkv's in one GEMM (N = 2304; `fractional_q4._fuse_columns`): a column's arithmetic
does not depend on the other columns of its GEMM, so the outputs are the two launches'
values. At M <= 64 the weight-streaming GEMM streams each part with the split count of its
own N, as the two layers did (Meta's split count depends on N). In the step the two
sections went from 1,003 to 542 us a layer and the forward graph from 240 to 220 ms.

**The quantizer.** The per-token INT8 quantizer walked a row in strided loops of one
16-byte piece per lane and waited on each load: about 1.5 us a round trip on this machine,
twice a row (63 us for 128 x 6656). It now reads a row into registers in one burst (16
pieces per lane), keeps the amax on bit patterns (an unsigned maximum, in which NaN wins;
as float ternaries the compiler emitted two branches per element) and accumulates the
group sums through atomics: 63 -> 14.5 us at [128, 6656], 28 -> 13.5 at [128, 1024],
42 -> 23 at [128, 4992], 686 -> 158 at [2048, 6656], the same outputs.

Served together, still bit-identical to the previous server (8 of 8 continuations, max
|d| 0.000000 over 384 positions and 1,920 top-5 entries): prefill of one request
1418-1631 tok/s (was 1364-1566); the step at C32 and 44k 0.26-0.29 s (was 0.28-0.31).

**The step, timed in pieces** (`VLLM_STEP_TIMELINE=1`; the method and the collective prices
are in `docs/gfx908_tp_layout_report.md`), W1 C32 at 44k, per rank:

| | ms | of which |
|---|---|---|
| attention | 92 | a serial scan per sequence: 7.0 ms per layer-call for one sequence at 44k, 9.3 ms for 32 |
| the five GEMM sections | 126 | ~70 ms of GEMM kernels; the rest quantizers (~20) and collectives (8, measured alone) |
| qk-norm and RoPE | 8 | |
| norms and residual adds | 14 | |
| the drafter (its own graph) | 35 | |
| the sampler | 5-7 | estimated from its kernels' times |

The q4 attention already runs with 64 K/V splits per sequence (the backend's 3D mode,
one program per split, for decode and verify batches). A single program scans 44k tokens
in 7.0 ms; as served at C32 and 44k it is 6.5-6.7 ms per layer-call whether a sequence
has 16 or 64 splits, and software pipelining of its tile loop (`num_stages` 2, 3, 4) is
15, 21 and 24% slower (`agents/tmp/glimmer15/attn_stages.py`). Its full-tile loop is
1,439 instructions per wavefront per 32-token tile, 40 of them MFMA: address arithmetic
for the per-token gathered loads and nibble unpacking.

The floor for these dots is higher than it looks. gfx908 has exactly one BF16 MFMA,
`v_mfma_f32_16x16x8bf16`: 2,048 MACs in a 32-cycle SIMD slot (32.3 measured with
`s_memtime`, `agents/tmp/glimmer15/flydsl_mfma_rate.py`: 255 MACs/cycle/CU, half the int8
rate of 507, 69 TFLOP/s at 1.131 GHz; an earlier reading of this page put it in the int8
MFMA's 64-cycle slot, a quarter). A decode program's 16 valid rows cost nothing extra
then, but a tile visit is 64 such MFMAs, and a layer-call at C32 and 44k is 352,000 visits
(32 sequences x 8 heads x 1,375 K/V tiles): 1.5M cycles per rank, 1.33 ms. The kernel's
6.5 ms is 20% of that floor; a kernel near 80% of it would make the 13 global layers
about 22 ms of the step instead of 92. In prefill the same MFMA puts the floor at 1.25 ms
per layer-call for a 2048-token chunk at 40k, and the kernel is about 20x off it.

The FlyDSL port of the decode/verify kernel (int8-aiter
`aiter/ops/flydsl/kernels/gfx908_q4_gs32_attn.py`, served behind
`VLLM_Q4_ATTN_FLYDSL=1`; ledger `GLIMMER15_Q4_ATTN_FLYDSL_20261220`) is bit for bit
with it and 1.95x at C32 x 4 tokens @ 44k: 6.65 -> 3.43 ms a layer-call on one idle
card, 2.21x on the decode shape, 1.27x at 1k. Most of that is occupancy: at 30 KB of
LDS two workgroups fit a CU, where the Triton kernel's 45 KB allowed one, and with
one wavefront an SIMD every latency of a tile's serial chain was exposed (a softmax
step measures 917 cycles alone and does not speed up with fewer instructions). The
rest: the raw tile prefetched by unconditional loads three tiles ahead (a conditional
merge of loaded words waits for them: 1500 cycles a tile), the block-table entry a
loop iteration ahead, Q.K^T of the next tile in two 8-step MFMA halves interleaved
with the softmax (a dependent MFMA chain is 32 cycles a step; nine independent
`v_exp_f32` cost the one's 95), K double-buffered and V^T single-buffered. It stands
at 2.6x the 1.33 ms floor; the V^T staging (32 two-byte stores a thread) and the
softmax's lane exchanges are what remains. A kernel
that computes a tile's addresses once and unpacks nibbles in packed form is the lever;
it is the largest one left in the step. Computing a shared prefix once for all rows would
not help: each program already applies one K/V tile to its rows, so the number of tile
visits would be the same.

The tile GEMM at M = 128 and up is not bound by arithmetic either. An int8 `32x32x8` MFMA
holds its SIMD's matrix unit for 64.7 cycles whether it is alone or one of 64 in flight
(`agents/tmp/glimmer15/mfma_rate/rate.hip`: one wavefront 125 MACs/cycle/CU, four 507;
138.9 TOPS on this card at the 1.131 GHz it holds under load), so a stage's floor is
128 MFMA x 64 = 2,048 cycles. The stage takes about 3,570. Eight clocks per stage in one
thread (`tileisa/tile_probe.hip`) place the difference. The eight k-steps run in about
1,700-2,000 cycles, which is the floor. The ~1,500 cycles outside them are the ring stores
of the next stage (~430: the stores wait there, most likely for the global data loaded two
stages earlier), the issue of five global loads (~510: about 100 instructions of 64-bit
address arithmetic and bounds branches) and the stage barrier (~650: `__syncthreads()`
waits there for all of the wavefront's outstanding loads, this stage's included).

Three fixes that follow from those readings were built and measured, each bit for bit
with the committed kernel on every shape: an LDS swizzle that removes a four-way store
conflict on paper (0.97x: the stores were not conflicted), eight wavefronts with two per
SIMD so that one's waits fall under the other's queued MFMAs (0.76-1.09x: a SIMD
serializes its wavefronts' other work with their MFMA time), and a barrier that waits only
for LDS (0.98-0.99x on the large shapes, 0.69x at M = 128). The loads have two stages to
land; none of those waits is the memory latency by itself.

What limits the stage is the load pattern's bandwidth. A wavefront reading its 32 rows'
next chunk, rows 3.3-6.7 KB apart, delivers 5.6 B/cycle/CU at 64 bytes a row per round
with 120 blocks resident (7.7 at 78 blocks, 8.6 with one), 7.3 B/cycle/CU at 128 bytes a
row and 6.0 at 256 (`mfma_rate/scatter_rounds.hip`). The stage needs its 16 KB of tiles
in 2,048 cycles to be MFMA-bound: 7.8 B/cycle/CU. Two consecutive stages (an even one and
the odd one after it) read the same 128-byte block of every weight row and the same 128
bytes of every activation row, so the kernel was rebuilt to fetch a pair in one round
(four register sets, loads on the odd stage; `tileisa/w4a8_tile_pair.hip`): bit for bit
on the large shapes and slower everywhere, 0.90-0.92x at M = 512-8192 and 0.60x at M = 128
(256 registers against 201). The microbenchmark's gain per round does not carry into a
kernel whose loads already overlap its k-steps. So the stage's ~1,500 cycles outside the
k-steps survive an LDS swizzle, eight wavefronts, an LDS-only barrier and pair loads; they
are what this load pattern costs at 64 bytes a row, and the next lever for the GEMM is a
taller M tile (fewer bytes per MAC), which only prefill can use. A prefetch of each
k-step's LDS operands pinned with a compiler barrier (PREFETCH2) gains 4%.
(An earlier ablation read a variant without global loads as an 841-cycle stage; it does
not agree with the MFMA rate and is not used.)

## What this means for the targets

The targets were decode above 1000 tok/s aggregate at 40k context and C32, and prefill above
10k tok/s. Neither is met, and the measurements say why.

Served, TP4, recipe sampling (temperature 1.0, top-p 0.95, top-k 20), three repeats per boot,
with the checkpoint's K/V (13 global layers q4, 39 sliding-window layers BF16 and windowed;
`agents/tmp/glimmer15/ns_w1.sh` with `NSV=3` and `NSV=7`; corpus `manifest_c32.json`, sha256
`44da643d…`; NS=3 re-measured after the attention kernel, the norm, the joined projection
and the quantizer):

| Workload | NS=3 (the default): tiled attention kernel, fused norm, joined projection, fast quantizer | NS=7 (first kernel, eager norm) |
|---|---|---|
| W1 C32, shared 44k prefix: decode / step / tokens per step | **262-311 tok/s** / 0.26-0.29 s / 2.4-2.5 | 141-170 / 0.55-0.64 s / 2.9 |
| W1 C32 request time p50 / p95, TTFT p50 | 29-33 / 31-36 s, 2.4-2.6 s | 51-59 / 54-63 s, 3.2-3.5 s |
| W1 C12, shared 22k prefix: decode / step | **221-239 tok/s** / 0.14-0.16 s | 159-188 / 0.23-0.26 s |
| W1 C12 request time p50, TTFT p50 | 14-15 s, 1.1-1.2 s | 19-21 s, 1.4-1.6 s |
| W2 C12, cold 2k prompts: decode / tokens per step | 298-321 tok/s / 3.2 | 330-354 / 4.6 |
| With the drafter's measured W4A16 tiles (2026-12-20): W1 C32 decode / step | 268-323 tok/s / 0.254-0.284 s | |
| W1 C12 decode / step | 233-249 / 0.136-0.151 s | |

Before the attention kernel the NS=3 column read 218-238 and 188-207 tok/s and W2 274-300;
with it and the eager norm 252-284 and 205-225; with the fused norm 248-271 and 224-249;
with the drafter's tiles the step is 5-6 ms shorter in every repeat pair (C32 253.5 /
271.3 / 283.5 ms against 258.7 / 276.9 / 289.3; C12 136.3 / 143.8 / 150.5 against 142 /
151 / 160) and the drafter's graph 36.4 -> 33.2 ms in the timeline, bit-identical output.
Tokens per step move between boots with the sampled outputs; the step times are the
comparable figures.

Under sampling the per-position acceptance is `[0.69, 0.47, 0.30, 0.19, 0.14, 0.11, 0.09, …]`
at every NS: the drafter is the same, and each dropped position mostly removes verify rows from
the step, so W1 improves as NS falls and cold short prompts with high acceptance (W2) prefer
NS=7. The procedure's acceptance gate (reject if W1 acceptance drops by 0.10) read literally
flags any NS below 15; it was written for changes that hurt the drafter, which this is not.

- **Decode at 40k x C32 is 262-311 tok/s at NS=3: a 0.26-0.29 s step.** The forward graph is
  ~220 ms: attention 92 (a serial scan per sequence), the GEMM kernels ~70, quantizers ~20,
  the norms and RoPE ~22, the collectives 8; the drafter's graph 35 and the sampler 5-7
  outside it. The q4 attention on the 13 global layers is 6.5 ms per layer-call at C32 and
  44k with its 64 K/V splits, 40% of the 2.7 ms its `16x16x8` BF16 MFMAs need; the tile
  GEMM runs a stage in ~3,570 cycles for 2,048 of MFMA time, bounded by its scattered
  loads; the drafter's graph is 36 ms, 19 of them W4A16 linears that ran at 2-18 TFLOP/s.
  Next there: those three.
- **Decode at short context is bounded by the step, not by acceptance.** Without the drafter a
  step is 37 ms for one stream and 76 ms at C32 (422 tok/s on predictable text), after the
  row-amax exchange. A 1000 tok/s aggregate at C32 needs a 32 ms step at 1 token per stream, or
  62 ms at 2 tokens: the five GEMMs alone are 23 ms at this power cap (the streaming kernel
  reads 3.2 GB per rank per step at 37-51% of the card's sustained 502 GB/s), and ~5,000 small
  kernels and four collectives per layer take another ~30 ms.
- **Prefill is 1418-1631 tok/s single-stream**, against a GEMM-bound rate of 3.4k tok/s (51.2
  GFLOP per token over four cards at the tile kernel's measured 43.6 TOPS each) and a raw
  int8 MFMA ceiling of 10.9k tok/s at the 139 TOPS per card measured on 2026-12-20 (the
  earlier 94 TOPS figure is superseded). 10k tok/s would need the GEMMs above 90% of the
  raw rate with nothing else in the chunk: not a target this hardware serves; about 4-5k is
  the room (the GEMM at ~70% of its rate, the attention kernel near its floor). Of the gap
  to 3.4k, 97 ms of a 2048-token chunk are the two 26 MiB all-reduces per layer at the
  fabric's rate (85 GB/s: only fewer bytes can cut them; `docs/gfx908_tp_layout_report.md`),
  the norms 134 ms and the q4 attention kernel, which in prefill runs about 10x off the
  BF16 MFMA rate; the rest is still unattributed.

The linear kernels are the fastest known for their shapes on this card and the numerics are
Meta's; the remaining work is in the step around them: the q4 attention's serial scan per
sequence and its verify path, the drafter, the tile GEMM's stage loop at M = 128 and up, and
the two all-reduces per layer at prefill. How the weights are split over the four cards is
not a lever for this model: `docs/gfx908_tp_layout_report.md` measures the alternatives. Greedy diagnostics on predictable text (the synthetic probes) reach 600-780 tok/s at C32
over short contexts and are not a served number.
