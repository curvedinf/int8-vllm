# Qwen4-35B decode on four MI100s

The MI100 recipe runs a PTQR W4A8 target and a PTQR W8A8 DFlash2 drafter. The board power limit was 105 W on each MI100. Sixteen concurrent requests with seven speculative positions give the target 128 verification rows per full step. The serving comparison uses a warmed 22k-token code-review prefix, tools, temperature 1, top-p 0.95 and top-k 20. W1 requests 256 output tokens and W3 requests 2,048. Aggregate output throughput uses only the interval in which all 16 streams are generating.

## Other Qwen4 implementations

Strata reports 477.4 aggregate output tokens/s for 16 writers on three PCIe V100s. It splits layers at 12 and 28 so that each stage can keep all its expert pairs resident. It reserves 128k cells per writer and uses a forced 600-token counting workload. The layer-split engine runs raw decode. Its Qwen4 DFlash2 packer supports the checkpoint and block-input taps, while the engine's draft geometry check accepts a different attention shape. Strata's separate q4lite path fuses the hyperconnection read and combines the router, shared-expert gate and top-eight selection. Its single-token experiment also measured a staged expert chain faster than its fully fused alternative. [Strata deployment measurements](https://github.com/Niko1221/Strata/blob/f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0/docs/QWEN4_35B.md#L238-L275) · [Draft geometry](https://github.com/Niko1221/Strata/blob/f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0/engine/src/core/dflash2.cpp#L225-L238) · [Hyperconnection and router kernels](https://github.com/Niko1221/Strata/blob/f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0/engine/src/q4lite/q4_engine.cu#L375-L422) · [Expert timing](https://github.com/Niko1221/Strata/blob/f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0/engine/src/q4lite/q4_engine.cu#L49-L70)

Basalt's single-card DFlash2 uses the same five block-input taps, seven draft positions and 16 candidates as the MI100 recipe. Its RTX 5090 results vary from 1.8 emitted tokens per window on prose to 7.4 on structured output. Its multi-card default is MTP. Basalt folds the recurrent update, RMS normalization and gate into a head-local kernel. It also combines main and index Q/K normalization, rotary embeddings and cache writes. The MI100 implementation's fused preparation writes floating-point K/V. The deployed G128 cache runs separate normalization, rotary embedding and cache-write operations. Basalt's drafter additionally combines normalization and activation packing, groups QKV projections, and can write the next activation directly from its gated projection. These implementations motivate measurements of intermediate traffic on gfx908. [Basalt workloads and drafter](https://github.com/jesdga95/basalt/blob/0459d66bd858f2afb61e34761460b2e5a645aac3/docs/models/qwen4-35b-a3b.md#L61-L94) · [Recurrent fusion](https://github.com/jesdga95/basalt/blob/0459d66bd858f2afb61e34761460b2e5a645aac3/include/basalt/models/qwen4exp/kernels/fused_gdn.hpp#L3-L32) · [Sparse preparation](https://github.com/jesdga95/basalt/blob/0459d66bd858f2afb61e34761460b2e5a645aac3/include/basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp#L1-L12) · [DFlash2 projections](https://github.com/jesdga95/basalt/blob/0459d66bd858f2afb61e34761460b2e5a645aac3/src/models/qwen4exp/decode/dflash2.cpp#L574-L639)

## Verification profile

HIP events around seven full C16 verification graphs measured 94.6 ms for the target, about 10 ms for DFlash2 and 2.1 ms for rejection sampling. All 16 requests supplied one target token and seven draft positions. Device clock stamps inside the captured target measured the following ranges across the four ranks. Durations cover all 40 target layers. Nested operations on overlapping streams count once within their parent.

| Target operation | Time per full step |
| --- | ---: |
| Sparse attention, including selection | 36.6–36.7 ms |
| Hyperconnection mixing and projection | 29.0–30.5 ms |
| Shared and routed experts | 14.8–15.4 ms |
| Gated delta network | 13.1–13.9 ms |
| Engram | 0.4–0.5 ms |

Twelve captured-graph replays carried device clock markers. The first two warmed the instrumentation. The other ten measured about 96.1 ms for the marked target on every rank. Detailed markers in four layers located the costs in the sparse G128 reader, the 8192-to-272 replicated hyperconnection projection, and the final merge of the sparse indexer's top 512 groups.

## Kernel comparisons

All four MI100s replayed rank-local data captured from the trained model on a warmed 22k code-review request batch. The table reports the slowest rank's median over nine paired HIP graph timings. A 64 MiB cache eviction preceded each timed operation. The compact sparse replay preserves tensor strides and maps the selected physical pages into a smaller allocation. Serving tests retain the live cache and its original page assignments.

| Operation and real input | Current | Candidate | Change |
| --- | ---: | ---: | --- |
| Expert projection chain, 128 rows and 175 active experts on the sampled rank | 229.3 µs | 242.7 µs | Fusing the paired gate, SwiGLU and INT8 output increased latency. |
| Hyperconnection down projection and scaled SiLU, 128 rows | 216.6 µs | 46.9 µs | Split K over eight workgroups. Fuse the FP32 partial reduction, FP16 projection boundary and activation. |
| Same hyperconnection, 64 / 32 / 8 rows | 213.3 / 212.2 / 213.1 µs | 37.0 / 33.4 / 30.1 µs | Use 16 K splits for these shapes. |
| Single-pass hyperconnection down projection and scaled SiLU, 128 rows | 216.6 µs | 146.6 µs | Accumulate each output tile over the full K dimension in one workgroup and apply the activation before storing. |
| Same single-pass projection, 64 / 32 / 8 rows | 213.3 / 212.2 / 213.1 µs | 145.4 / 145.4 / 146.1 µs | The same tile shape serves all four verifier widths. |
| Sparse attention, 128 rows and four queries per KV head | 530.9 µs | 466.1 µs | Use 32 selected tokens per tile and 16 splits. |
| Final sparse selection and causal expansion, 64 rows | 242.6 µs | 151.2 µs | Merge four partitions at a time and expand the final 512 groups directly to tokens. |

The hyperconnection kernels execute FP16 MFMA with FP32 accumulation. Disassembly showed zero scratch bytes across the eight compiled projection variants. The four injection logits matched on the full captured batch. The hierarchical sparse selector matched every returned token index on all four ranks at 64, 32 and eight rows. The expert comparison retained the staged chain. An alternative sparse reader with a separate partial result per token tile showed a smaller full-batch gain.

On the first trained hyperconnection, the largest relative RMS error in the 256 activated outputs across the four ranks was 0.0000112 for the eight-split kernel and 0.000000513 for the single-pass kernel at 128 rows. The independent served comparisons below measure how the generated sequences and DFlash2 acceptance change across all 80 mixers.

## Served results

The warmed C16 workload used the same real prompts, per-request seeds and tool schemas in both arms. Each paired trial reset the GPU and host prefix caches and warmed the common prefix before measurement. All four ranks recorded sixteen requests with eight target rows each. Forced rejection kept the drafter active. Normal sampling used temperature 1, top-p 0.95 and top-k 20. The table gives medians after a warm-up pair. Forced rejection used five pairs. Normal sampling used five matched short-turn pairs and three long-turn pairs with independent seed blocks.

| Workload | Median request, s | p95 request, s | Full-overlap step, ms | Emitted tokens per round | Per-stream decode, tok/s | Aggregate overlapping decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced rejection, 256 output | 41.86 → 41.27 | 41.89 → 41.29 | 153.46 → 150.71 | 1.00 → 1.00 | 6.53 → 6.63 | 104.68 → 106.16 |
| Sampled, 256 output | 20.31 → 18.89 | 21.37 → 20.25 | 147.01 → 144.70 | 2.12 → 2.14 | 15.00 → 15.90 | 244.95 → 244.40 |
| Sampled, 2,048 output | 169.47 → 164.28 | 247.53 → 228.06 | 160.84 → 158.73 | 1.68 → 1.71 | 13.20 → 13.30 | 200.70 → 211.90 |

The figures run from the original serving path to the selected fusions. Acceptance by draft position follows the same ordering.

| Workload | Arm | Positions 1 to 7 |
| --- | --- | --- |
| W1 | Original | 0.497, 0.267, 0.157, 0.094, 0.056, 0.029, 0.016 |
| W1 | Fused | 0.508, 0.279, 0.167, 0.090, 0.052, 0.027, 0.018 |
| W3 | Original | 0.275, 0.160, 0.099, 0.060, 0.038, 0.023, 0.014 |
| W3 | Fused | 0.282, 0.168, 0.104, 0.068, 0.040, 0.025, 0.015 |

Retiling the sparse reader changes how each softmax partial accumulates. Three additional comparisons kept the original tiles while applying the same hyperconnection and sparse index fusions. Each row below uses its matched production controls.

| Sparse reader | Workload | Median request, s | p95 request, s | Emitted tokens per round |
| --- | --- | ---: | ---: | ---: |
| Retiled | W1 | 21.64 → 17.41 | 22.74 → 19.33 | 2.12 → 2.23 |
| Retiled | W3 | 171.56 → 165.26 | 238.88 → 218.93 | 1.70 → 1.58 |
| Original tiles | W1 | 21.64 → 20.31 | 22.74 → 23.74 | 2.12 → 2.09 |
| Original tiles | W3 | 171.56 → 144.97 | 238.88 → 223.31 | 1.70 → 1.75 |

The 2,048-token runs emitted 32,768 tokens across 16 streams. The table tracks DFlash2 through four equally sized parts of that output. Values are emitted tokens per draft round, including the target token.

| Sparse reader | First quarter | Second | Third | Last |
| --- | ---: | ---: | ---: | ---: |
| Production | 2.208 | 2.087 | 1.784 | 1.163 |
| Retiled | 2.173 | 1.899 | 1.657 | 1.057 |
| Original tiles with fusions | 2.164 | 2.117 | 1.866 | 1.218 |

The workload generates the full 2,048 tokens even after a model stop token. On the original seeds, 9/16 production streams and 10/16 retiled streams emitted a stop token. The resulting batches contained 9,376 and 12,224 output tokens after the first stop, respectively.

Fusing the hyperconnection projection and SiLU in a single K reduction and retaining the original sparse reader reduced median short-request time from 20.31 to 18.89 seconds and p95 from 21.37 to 20.25 seconds. Across the three independent long-turn seed blocks, median request time went from 169.5 to 164.3 seconds and DFlash2 emitted 1.680 to 1.726 tokens per round. Retiling the full-width reader increased median long-turn latency in the independent comparison.

Keeping the sparse reduction boundaries fixed, the fastest bit-identical reader took 565.4 µs against 579.2 µs on 128 verification rows. The experiment required a 20% reduction on the slowest rank to advance another reader to serving tests.

Repeated measurements with fixed seeds produced the same generated sequences. Two further paired comparisons used independent seed blocks on the same sixteen prompts. Each block generated 32,768 tokens per arm. When pooling counters, each of the three distinct blocks contributes once.

| First request seed | Original emitted tokens/round | Retiled reader | Original → retiled median, s | Original → retiled p95, s |
| ---: | ---: | ---: | ---: | ---: |
| 7919 | 1.701 | 1.577 | 170.2 → 163.0 | 237.3 → 216.3 |
| 104729 | 1.663 | 1.432 | 167.2 → 191.5 | 240.8 → 214.2 |
| 130363 | 1.676 | 1.582 | 157.7 → 174.3 | 247.5 → 219.2 |

Across the two held-out seed blocks, the original and fused variants emitted 1.669 and 1.504 tokens per round. Across all three, the rates were 1.680 and 1.527.

The full-width retiled reader increased median long-turn time on both independent seed blocks. The short-turn screen then tested the exact selector alone and a version that kept the original read tiles above 64 verification rows. The latter also used the fused hyperconnection.

| Short-turn screen | Original → candidate median, s | Original → candidate p95, s | p95 paired wins |
| --- | ---: | ---: | ---: |
| Original reduction at full verifier width | 20.65 → 19.26 | 21.69 → 22.42 | 0/5 |
| Exact selection and expansion only | 20.65 → 20.54 | 21.69 → 21.61 | 4/5 |
| Single-pass hyperconnection and exact selection | 20.31 → 18.89 | 21.37 → 20.25 | 5/5 |

Each configuration generated 98,304 output tokens across the three long-turn seed blocks. The production and selected variants emitted 1.680 and 1.726 tokens per round, respectively. The median of the three p95 request times went from 247.5 to 228.1 seconds.

| First request seed | Original → selected median, s | Original → selected p95, s | Original → selected emitted tokens/round |
| ---: | ---: | ---: | ---: |
| 7919 | 169.5 → 140.7 | 235.9 → 214.5 | 1.701 → 1.799 |
| 104729 | 173.9 → 164.3 | 251.0 → 228.1 | 1.663 → 1.713 |
| 130363 | 158.2 → 164.7 | 247.5 → 239.4 | 1.676 → 1.670 |

| Three-seed long-turn comparison | First quarter | Second | Third | Last |
| --- | ---: | ---: | ---: | ---: |
| Original | 2.190 | 2.066 | 1.850 | 1.104 |
| Selected | 2.209 | 2.066 | 1.886 | 1.115 |

Across three additional matched pairs, cold W2 p95 time to first token was 7.86 → 7.89 s. On W4, which introduces eight more requests while eight are running, it was 5.90 → 5.91 s.

| Clocked target region, ms across ranks | Original | Fused |
| --- | ---: | ---: |
| Target graph | 124.1–124.2 | 121.3–121.4 |
| Hyperconnection | 29.8–41.1 | 18.4–28.7 |
| Sparse attention and selection | 47.1–49.1 | 50.0–51.7 |

The hyperconnection region saved 11.4–13.0 ms per rank. The complete sparse-attention region took 2.7–3.1 ms longer per rank during these same captures. The paired full graph includes both effects.

The adjacent profiling runs recorded median shader clocks of 731, 962, 495, 962 MHz on ranks 0 through 3 for the original path and 731, 962, 495, 846 MHz for the selected path. The readings cover each served profiling window at one-second intervals. The graph times above come from ten device-timed replays per rank.

## Production validation

The loader reserved 8 GiB of host RAM and budgeted 42 GiB for the runtime and pinned Engram table. With 53.97 GiB available at startup, the plain launcher assigned 3 GiB to host KV. Both arms of the paired fusion trials used 4 GiB of host KV.

The plain recipe launcher served 286.6 aggregate output tokens/s during full C16 overlap and 18.71 tokens/s per stream on the warmed 22k W1 workload. The overlapping interval emitted 2.22 tokens per stream per 123.6 ms step. Median and p95 request times were 16.43 s and 17.66 s. On sixteen distinct cold 2k prompts it computed 4,601 input tokens/s against the 10,000 tokens/s objective. The single-stream witness delivered 57.58 output tokens/s. Each figure is the median of three repeats.

The GPU KV pool held 3,016,351 logical tokens at a 1,048,576-token model limit. The initial 1,048,556-token input recovered its record at token 524,269 in 1,912.8 seconds. All 16 shared-prefix requests then retrieved the midpoint record. Peak running requests sampled in that shared-prefix test was 15.

The independent test primed each document with a distinct cache salt. Sixteen inputs of 155,744 tokens each then decoded concurrently for 38.5 seconds, with 1,024 output tokens each, 0 preemptions and 16/16 correct inventory codes.

The initial capacity trial submitted sixteen independent 184,448-token inputs with the same output budget. At most 14 streams overlapped between their first and last output tokens. The cache used 204 physical blocks per active request when fourteen requests were generating and two were queued. The pool held 2,890 allocatable blocks. This measurement set the input length for the simultaneous C16 check.

Against the BF16 reference, first-token agreement was 42/52 and median matched-history KL was 0.0025. Held-out text agreed at 23/24 positions. The native tool checks passed 8/8, images 8/8, videos 8/8, and long answers 16/16. [Experiment ledger](../recipes/surface_experiments_ledger.jsonl)
