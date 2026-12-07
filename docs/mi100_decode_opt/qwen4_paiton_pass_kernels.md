# Qwen4-35B-A3B on MI100: the 2026-12-07 kernel pass

Engineering report for the optimization loop of 2026-12-06/07 (ledger rows
`QWEN4_35B_*_20261206/07` in `docs/recipes/surface_experiments_ledger.jsonl`).
Workload W6: 16 distinct 40k-token prompts, 2k output tokens, all at once at
C16; W7: eight immediate and eight after 2 s. Hot steady state under the
105 W cap (731/962/495/731 MHz on the four cards, 81-86 C edge).

| Metric | Pre-pass baseline (base40) | Final (2026-12-07) | Change |
| --- | --- | --- | --- |
| W6 total p50 | 484.3 s | 349.7 s | -27.8% |
| W6 prefill phase | 352 s (1,861 tok/s) | 222.1 s (2,953 tok/s) | -36.9% |
| W6 TTFT p50 | 201 s | 118 s | -41% |
| W6 decode step | 169.9 ms (2.3 tok/round) | 159.7 ms (2.49 tok/round) | -6% |
| W7 total p50 | 482.5 s | 378 s (at the stack arm) | -21.7% |
| Greedy fixed outputs vs control | 16/16 | 16/16 | identical |

The final column is one quick arm (one W6 rep after a warm-up pass,
preconditioned to 81 C); the pre-pass baseline is a three-repeat median at
83-85 C. The W7 figure is from the `stack1` arm (three repeats); W7 was not
re-measured after the indexer and expert-block changes.

## Accepted changes, in order

1. **QSA union sparse attention** ([report](qwen4_union_sparse_attention.md)):
   one planner pass per sixteen-query group builds the union of the selected
   blocks with per-query masks; one HIP kernel (int8-aiter `module_qsa_union`)
   dequantizes each int8 G128 K/V tile once and runs full MFMA tiles. W6
   -19.2%, prefill -26.1%. Bit-exact with the Triton kernel on single tiles,
   within one fp16 ulp on multi-tile groups (softmax tile order).
2. **Hyper-connection fused up-projection** (`VLLM_HC_FUSED_UP_MIX`): the
   up-projection GEMM takes the stream mix as its epilogue, so the [M, 8192]
   gate tensor is never materialized. Stack arm with (1): W6 -4.2%, prefill
   -2.5% further.
3. **Exact radix top-k for the QSA indexer** (`VLLM_QSA_RADIX_TOPK`): the
   selection was a bitonic top-k over 32k padded int64 keys per row (25 of the
   36 ms indexer call). An exact radix select over the distinct 64-bit keys:
   8.6 vs 25.2 ms. Quick arm: W6 -6.5%.
4. **FlyDSL MFMA indexer scorer** (`VLLM_QSA_FLYDSL_SCORE`, int8-aiter
   `gfx908_qsa_indexer_score`): one block per sixteen query rows holds the
   sixty-four Q rows in MFMA A-operand registers; 4.15 vs 12.1 ms at the
   production shape, and the column split scales with the row-block count so
   decode-shaped launches stay fast (0.13 vs 0.15 ms at sixteen rows). The
   first serving boot exposed a wrapper defect (int64 `logical_positions` read
   as int32, every odd query row with an empty visible range, greedy 12/16);
   fixed and greedy 16/16. Quick arm: W6 -4.3%, prefill -3.5%.
5. **Expert block**: the down GEMM writes fp16 route values (halving the
   per-layer intermediate and the combine's reads) and the G128 activation
   quantizer runs the FlyDSL kernel (bit-identical, 0.14 vs 0.58 ms). Paired
   prefill-only A/B at the preconditioned state: -3.1% / -1.4% / -0.4% rep by
   rep (the on-arm heated faster). MoE block 5.75 -> 4.47 ms per layer at
   8192 tokens.
6. **AITER tuning**: the a8w8 CK tuner's profiler path reported no kernel
   durations for the gfx908 CK kernels, so every candidate read 0 us and the
   pick was arbitrary; it now times with device events. Nine HC GEMM rows
   tuned (+3.1% on those shapes at M=1024-4096; inert at the serving M=8192).

## Negative or parked

- **Wavefront tile skipping in the union attention**: bit-exact but slower
  (+3.9%): the planner emits union blocks in arrival order, so only 8.6% of
  sixteen-key tiles are skippable per wavefront, and the nested branches cost
  ~4%. A sorted planner (bitmap + scan instead of the CAS probe loop) would
  raise the ceiling to 17%.
- **FlyDSL grouped MoE GEMM** (int8-aiter `gfx908_moe_gemm`): bit-exact
  against the Triton kernel in every mode (gate|up codes/scales/sums, down
  fp32 and fp16), but parity at best: each 64-row route block re-reads its
  expert's full weight (~292 MB per layer per rank), which dominates the idle
  microbench for every variant. Not wired; kept as the reference
  implementation.
- **FlyDSL route combine**: bit-exact; with the fp16 route values the
  production path now reads, Triton runs at 411 GB/s and the FlyDSL kernel at
  439 GB/s (1.07x). Not wired; a restructured combine with more loads in
  flight is a ~2% prefill candidate, both run at about a third of HBM rate.
- **FlyDSL fused small-M expert block** (int8-aiter `gfx908_moe_smallm`, one
  block per token/route: gather, dot4 gate|up, SwiGLU + G128 quant, down):
  bit-identical to the Triton GEMM pair from 16 to 1024 tokens, but
  weight-traffic-bound (every pair streams its expert's full 384 KB), so
  under a CUDA graph it is slower than the pair it replaces (16 tokens: 181
  vs 127 us; 128 tokens: 1163 vs 322 us). Reference only, unwired.
- **Two 64-row tiles per wavefront in the grouped GEMM**: not attempted; 64
  accumulators per lane need ~146 VGPRs (one wavefront per SIMD, the
  configuration that measured 0.83x), and the halved weight re-read (~0.4 ms
  per layer at serving clocks) is smaller than that occupancy loss.
- **Shared-expert add folded into the combine**: not attempted; overlapping
  the shared expert on the aux stream measured no better than sequential
  (5.185 vs 5.121 ms at 8192 tokens) and the add is ~0.1 ms per layer.
- **HC FlyDSL kernels**: skipped; combine_norm and silu already run at 730-830
  GB/s.

## Quality gate (`qgate6`, 2026-12-07)

Mixed media C16 16/16 (images 8/8, videos 8/8); native tools 7/8 (the known
streaming "unforced lookup" flip to `get_server_clock`); semantic gate pass;
held-out 23/24 greedy, median KL 0.0119; media-language images median KL
0.0265, videos within standalone + 0.15; KLD vs bf16 43/52 first-token
agreement (previous gate 40/52), median KL 0.00285 (limit 0.015); long
generations 16/16 (min 368 words); anchored video concert 0.0152 / karate
0.0079. One failure, pre-existing and unchanged: the source-clock karate
probe's first-token KL 0.204 (limit 0.15). It is not a serving defect: the
unquantized bf16 source served through vLLM gives 0.824 against the same
reference, and the reference itself is the calibration teacher (PTQR-fitted
decoder plus the trained bf16 vision tower) while the released checkpoint
carries the INT8 PTQR vision tower; the probe is a near-tie ("The"/"A") that
the vision-tower quantization flips. Left for the planned PTQR refresh.

## Profile after the pass (per 8192-token chunk per rank, 2,244 ms)

QSA sparse attention 474 ms (21%), expert block 566 ms (25%), GDN attention
469 ms (21%, of which the output projection is mostly the all-reduce wait for
the 495 MHz card: 131 ms on the fast ranks vs 290-350 ms on the slow ones),
layer overhead 220 ms (10%), QSA indexer 114 ms (5%, down from 157).

## Decode step, measured on the graphed path (2026-12-07, after the pass)

A decode step at C16 is sixteen requests times eight rows (seven drafts plus
one), replayed from a CUDA graph. Timed with the step-phase timers
(`VLLM_STEPPHASE=1 VLLM_STEPWALL=1 VLLM_GRAPH_SYNC=1`) on a c16 x 40k run, the
pure decode windows show, on every rank: target graph GPU time 118 ms per step
(`g_wall`), step period 122-124 ms, and about 7 ms of CPU work in total
(input preparation 0.7, state preparation 2.6, sampling 2.5, drafter proposal
1.1); the drafter and sampler GPU work fit in the remaining ~4 ms. The step is
96% GPU time inside the target graph and bound by the slowest card: all four
ranks report the same wall time because the others wait in the all-reduces.
The memory traffic of such a step is roughly 5-6 GB (about 5 ms at HBM rate),
so the time is structural (small latency-bound kernels across forty layers
and about eighty all-reduces), not bandwidth.

Two earlier readings were corrected on the way. The expert block at decode is
about 0.3 ms per layer under the graph (~6% of the step); a figure of 41 ms per
step had come from the section timers' small-batch bucket, which only records
eager steps (those cost 826 ms each, the GPU idling between CPU launches).
In a cold c16 x 40k run exactly one step falls back to eager (the last
prompt's prefill tail batched with the decode rows; 0.4% of the run), so eager
fallbacks are not a lever either (`VLLM_CGDISPATCH_TRACE=1` prints each one
with its per-request row counts).

A per-kernel trace of a graphed step is still missing: `torch.profiler`
records graph replays in one process once `VLLM_KINETO_ROCM_TRACE=1` drops the
inherited `ROCPROFILER_REGISTER_LIBRARY`, but its start hangs the four TP
workers, and `rocprofv3` aborts at init on this runtime.

## Open

- EP together with the union sparse-attention kernel faults in the drafter's
  indexer on shared-prefix prefills (each alone passes); the launcher refuses
  the combination. The calibrated expert split (`MI100_EP=auto`) is the lever
  against the rank skew.
- The GDN attention heads are split evenly across the four cards; the slow
  card (495 MHz) bounds every all-reduce.
- The graphed decode step (118 ms, 96% target-graph GPU time) has no
  per-kernel attribution yet: the profiler tooling above does not run on the
  four-worker engine. Per-component ablation arms read with the step-phase
  timers are the fallback.
- FlyDSL attention/planner kernels are bit-exact and 1.18x the HIP attention
  in the microbench but not yet measured in serving.
- Host: the bcache set backing the model storage is degraded (dirty, 97%
  free); cold boots read at disk speed and need the page-cache prewarm.
