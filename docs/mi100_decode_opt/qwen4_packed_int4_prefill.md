# Packed INT4 vector dots during Qwen4 prefill on MI100

At the selected width of 7 speculative tokens, the floating-point selector raised long-prefix throughput from 2,103 to 2,273 uncached tokens/s (+8.1%). All 3 paired runs favored it. It matched 15/16 first tokens and the median divergence was 0.00000.

Sixteen concurrent requests extended a shared 22k-token prefix with distinct 2k-token continuations. With five speculative tokens, splitting the floating-point selector's queries across four GPUs raised uncached prefill from 1,886 to 2,142 tokens/s (+13.6%). The same split with packed INT4 reached 2,031 (+7.7%), and packed INT8 reached 1,996 (+5.9%). Only floating-point scoring met the long-prefix distribution-quality threshold.

At 20,976 tokens, dividing the queries among four ranks reduced the combined projection and selector from 1.801 ms to 1.029 ms with INT4 vector dots and 0.951 ms with INT8 vector dots. These measurements include key packing and exchanging the selected indices. The cold C16 tests at 2k and 8k favored the existing implementation.

## Hardware and model

A gfx908 wave can issue packed signed INT4 dot products on its vector ALU while an independent INT8 matrix instruction runs. The earlier HY4 experiment placed vector dots in all 31 gaps between 32 matrix instructions. Its cold C8 throughput ratio was 1.00094 over twelve paired batches, with six wins. The Qwen4 measurements below use the trained W4A8 target, W8A8 DFlash2, four MI100s over XGMI, and concurrency 16. [Original HY4 experiment](https://github.com/curvedinf/int8-vllm/blob/8fcd75c82e/docs/recipes/surface_experiments_ledger.jsonl#L882)

AMD’s CDNA1 instruction calculator assigns 64 execution cycles to `v_mfma_i32_32x32x4i8` and allows independent vector arithmetic during 56 of those cycles. The disassembly shows where the compiler placed the dots. The GPU-event and serving results below measure how much of that opportunity the workload realized. [AMD instruction table](https://github.com/ROCm/amd_matrix_instruction_calculator/blob/94b1f16bf3a2c7089f0f3ec0b3eb303396a18776/matrix_calculator.py#L470-L490)

The dense variant sends 32 rows of a projection to `v_mfma_i32_32x32x4i8` and reuses its loaded weights for 2, 4, or 8 extra rows on `v_dot8c_i32_i4`. Encoding a signed INT8 activation as a high signed nibble and a low signed nibble biased by eight gives `16 × dot(high, w) + dot(low, w) + 8 × sum(w)`. The group scale and affine zero correction follow. A second variant uses a single INT4 activation grid for the extra rows.

Qwen4’s sparse selector provides independent vector work once a request passes 2,048 tokens. It scores 128-dimensional compressed keys against four query heads. Each packed head takes sixteen eight-element dots. Applying the ratio of original L2 norm to quantized L2 norm for each vector approximates the trained score. The experiment retained the model’s positive-part sum over heads, causal bounds and chronological ordering. Prefixes of at most 2,048 tokens already select every visible group.

The HIP implementation assigns one wave to 64 adjacent keys. It stores 16 packed words per key in dimension-major order within each tile so the lanes read adjacent addresses. The tested single-wave schedule uses the native MFMA builtin for register dependency handling and an inline assembly operand constraint to keep the following two independent vector dots in place.

```cpp
// One INT8 matrix issue and two heads of a 4-head INT4 index score.
// Repeat with the other two heads on the next matrix issue.
asm volatile("" : "+v"(matrix_b) : "v"(score2), "v"(score3));
acc = __builtin_amdgcn_mfma_i32_32x32x4i8(matrix_a, matrix_b, acc, 1, 0, 0);
asm volatile("v_dot8c_i32_i4 %0, %2, %4\n\t"
             "v_dot8c_i32_i4 %1, %3, %4"
             : "+&v"(score0), "+&v"(score1)
             : "v"(query0), "v"(query1), "v"(key), "a"(acc));
```

## Operator measurements

The captures include actual activations and the deployed projection output on each TP rank. The sparse capture contains 552 query positions at a 5,520-token prefix and 1,380 compressed keys. Each time below is the median of seven randomized GPU-event comparisons. Each repetition takes the slowest simultaneously active rank.

| Projection and sparse selection | Original binary (ms) | One-wave launch bound (ms) |
|---|---:|---:|
| Production projection and floating scores | 0.920 | 0.819 |
| Production projection, serial INT4 shortlist and re-score | 1.328 | 1.164 |
| Production projection, overlapped INT4 shortlist and re-score | 1.251 | 1.111 |
| Single wave, compiler-selected order | 1.848 | 1.639 |
| Single wave, ordered INT4 dots between INT8 matrix instructions | 2.184 | 1.589 |
| Production projection, overlapped direct INT4 selection | — | 0.764 |

With the one-wave bound, the isolated scorer took 0.134 ms on packed INT4 inputs and 0.296 ms on floating inputs. Including query packing, a prepacked key cache and direct top-512 selection, the production projection plus overlapped vector scoring took 0.753 ms. Re-scoring a 704-key shortlist on the same prepacked cache took 1.087 ms with the projection. These two cache-reuse measurements assume the compressed keys have already been packed.

The ordered single-wave kernel issued INT4 dots in 31 of 31 MFMA intervals. Specifying a 64-thread launch bound changed its compiler-reported VGPR spills from 100 to 0. The maximum relative RMS projection error across the four ranks was 5.4e-06. Its packed scores matched the separate INT4 scorer on all four ranks.

Against the floating selector’s top 512 groups, direct INT4 selection recovered 92.35% on average and 86.72% on the worst sampled row. Exact re-scoring of 704 candidates recovered 99.54% on average and 97.07% on the worst row. Re-scoring 1,024 recovered all 512 groups for all 552 positions.

## Dense projection rows

These complete operator timings include activation preparation. The custom matrix-only control uses the same tile and weight layout as the mixed kernel. The extra-row column reports the fastest of 2, 4 and 8 exact INT4 vector rows per wave.

| Rows × outputs × inputs | Production (ms) | Custom matrix-only (ms) | Best mixed (ms) | Extra rows |
|---|---:|---:|---:|---:|
| 1,104 × 256 × 2,048 | 0.500 | 0.320 | 0.403 | 2 |
| 3,312 × 256 × 2,048 | 0.504 | 0.404 | 0.574 | 2 |
| 1,104 × 2,560 × 2,048 | 0.640 | 0.508 | 1.049 | 2 |
| 3,312 × 2,560 × 2,048 | 1.062 | 1.228 | 2.961 | 2 |
| 1,104 × 3,072 × 2,048 | 0.696 | 0.593 | 1.278 | 2 |
| 3,312 × 3,072 × 2,048 | 1.232 | 1.442 | 3.388 | 2 |

The 1,104-row narrow projection benefited from the custom matrix tile. Assigning two extra rows to the vector ALU made that tile slower. The same arrangement also lost to the production kernel at 3,312 rows and on both wide projections.

## Served prefill at C16

Requests used real text, temperature 1.0, top-p 0.95, top-k 20 and one output token. Cold requests used distinct cache salts. The long extensions add about 2k tokens per request to existing independent prefixes of about 22k. Their throughput counts only newly computed prompt tokens. Values are medians of three measured repetitions after warmup. The 2k pairs ran the current path first in each repetition, so small differences there include possible order effects. The 8k and long trials rotated implementation order. Worker dispatch records establish which implementation ran on each rank.

| Prompt workload | Implementation | New prompt tokens/s, median (range) | p95 time to first token (s) |
|---|---|---:|---:|
| Cold 2k | Current projection and selector | 5,016 (4,986–5,089) | 6.12 |
| Cold 2k | Exact INT4 extra projection rows | 4,967 (4,919–5,024) | 6.18 |
| Cold 8k | Current projection and selector | 2,336 (2,198–2,496) | 53.81 |
| Cold 8k | Floating selector on a second stream | 2,263 (2,137–2,309) | 55.55 |
| Cold 8k | INT4 shortlist, serial | 2,270 (2,212–2,301) | 55.37 |
| Cold 8k | INT4 shortlist, second stream | 2,241 (2,151–2,338) | 56.10 |
| Cold 8k | Direct INT4 selection, second stream | 2,276 (1,754–2,498) | 55.20 |
| Warm 22k plus new 2k | Current projection and selector | 1,238 (1,146–1,459) | 34.42 |
| Warm 22k plus new 2k | Floating selector on a second stream | 1,246 (279–1,267) | 34.19 |
| Warm 22k plus new 2k | INT4 shortlist, serial | 1,473 (1,084–1,635) | 28.92 |
| Warm 22k plus new 2k | Direct INT4 selection, second stream | 1,333 (180–1,394) | 31.95 |

The 22k extensions processed about 42,600 new prompt tokens across 16 requests with 335,616 GPU prefix hits. Serial INT4 shortlisting produced the highest median in this workload. Its spread overlapped the control. The floating and direct INT4 two-stream variants each had an individual run exceeding 150 seconds.

During the subsequent cold retrieval control, AMD reported up to 18.3 GiB of GPU-addressable system memory on one card. Two cards had less than 0.15 GiB of driver-visible VRAM free. Releasing unused PyTorch workspace on all ranks restored 2.3–2.9 GiB of driver-visible headroom per card. For scheduler iterations carrying 6,800–8,192 tokens, the median interval fell from 35 s over 6 intervals to 3 s over 26. The operating system swapped out 4.1 GiB in the preceding four minutes and zero over the following 90 seconds. This single intervention on the instrumented boot helps explain the timing spread. All timed comparisons above preceded it.

The long-context quality probe prefills sixteen independent documents from a cold cache and retrieves a different inventory code from each. Current projection and selector recovered 16/16, Floating selector on a second stream recovered 16/16, INT4 shortlist, serial recovered 16/16, Direct INT4 selection, second stream recovered 16/16, INT4 shortlist, second stream recovered 16/16.

All five replicated-selector implementations recovered every code. The cold 2k and 8k serving comparisons favored the deployed dense projection and selector.

## Scaling with prefix length

On the profiled cold 2k workload with AITER short prefill, the selector occupied 0.21–0.32% of target stream time across the four ranks. These short prompts already take the all-visible path. Even removing the entire 0.32% would speed up that profiled target stream by at most 1.0032×. A long cached prefix changes that balance.

At a visible prefix of L tokens, four heads, 128 dimensions and one compressed key per four tokens give about 128 × L scalar multiply-accumulates per new query. The measured TP-local QKV projection requires 2,048 × 2,560. At 22k tokens the index scan is about half as much arithmetic as that projection, and the counts meet near 41k. The instruction timings, memory traffic, top-k selection and subsequent attention determine elapsed time.

Packing each completed key once could amortize repeated reads of long prefixes. A persistent packed copy costs 64 bytes of codes and four bytes of scale per compressed key. Across ten replicated index layers this is 170 bytes per logical cached token on each rank, about 489 MiB per card for three million tokens before page padding. Sharing that copy requires addressing it by physical cache page and handling page reuse and host-cache restoration. A shortlist re-score also needs the original floating keys.

## Sharing selector work across TP ranks

Qwen4 replicates its index projection and caches on every TP rank. Each rank can score one quarter of the query rows and exchange only the selected 512 chronological group IDs per row. The comparison below includes the production QKV projection, causal top-k, key packing for INT4, and the actual XGMI all-gather. Each rank received the exact group IDs from its corresponding replicated implementation.

| Captured prefix | Score precision | Replicated, serial (ms) | Replicated, overlapped (ms) | Row-sharded, serial (ms) | Row-sharded, overlapped (ms) |
|---:|---|---:|---:|---:|---:|
| 5,520 | FLOAT | 0.709 | 0.651 | 0.904 | 0.798 |
| 5,520 | INT4 | 0.621 | 0.631 | 0.936 | 0.823 |
| 5,520 | INT8 | 0.573 | 0.601 | 0.907 | 0.790 |
| 20,976 | FLOAT | 1.801 | 1.800 | 1.321 | 1.224 |
| 20,976 | INT4 | 1.468 | 1.334 | 1.299 | 1.029 |
| 20,976 | INT8 | 1.277 | 1.168 | 1.201 | 0.951 |

## Shortlist accuracy at a longer prefix

The separate C16 cold prime supplied 552 real layer-3 query positions and 5,244 compressed keys at a 20,976-token prefix. The CPU floating replay recovered 99.99965% of the served groups.

| Selection | Mean top-512 recall | Worst-row recall | Fully matched rows |
|---|---:|---:|---:|
| Direct INT4 | 85.890% | 76.758% | 0/552 |
| Exact re-score of 704 | 96.069% | 88.867% | 0/552 |
| Exact re-score of 1024 | 99.536% | 96.094% | 165/552 |
| Exact re-score of 1536 | 99.980% | 99.414% | 506/552 |
| Exact re-score of 2048 | 99.999% | 99.805% | 550/552 |

The historical INT8 vector-dot control uses four signed byte products per instruction. Varying query and key precision on the same captures gives the following direct top-512 recall against the served groups.

| Prefix | INT4 Q, INT4 K | INT8 Q, INT4 K | INT4 Q, INT8 K | INT8 Q, INT8 K |
|---:|---:|---:|---:|---:|
| 5,520 | 92.35% | 94.56% | 94.54% | 99.51% |
| 20,976 | 85.89% | 89.55% | 90.56% | 99.17% |

At the longer prefix, recovering at least 99% of each row’s served groups required a median of 862 INT4 candidates, 1,108 at the 95th percentile and 1,445 for the hardest row. A per-vector angular error bound retained every visible key in both captures. These measurements show the extra floating reads and scoring work required when selecting a shortlist size for longer prompts.

## Scaling beyond 32k while retaining KV capacity

At 1,048,576 tokens, the native index has 262,144 compressed keys per independent sequence. Materializing the INT8-packed keys and their normalization factors for 16 requests takes 528 MiB per rank. A 640-query score buffer adds 1,280 MiB to the peak. The experimental INT8 selector used the measured 8k–32k window.

A streaming variant can score 2,048 keys at a time and merge each tile’s best 512 into a running best 512. A key below its own tile’s cutoff cannot enter the global best 512. Including the logical position in the ranking key preserves tie order. The INT8 packed key tile would use 4.125 MiB at C16, the score tile 10 MiB, and the running candidates 2.5 MiB per rank. These are payload sizes before auxiliary buffers and allocator overhead.

CPU replay compared 3,391,488 selected IDs over both captured contexts, both packed precisions and tiles of 512, 1,024 and 2,048 keys. Every tiled merge equaled its full-width selection. GPU timing and native-length model accuracy for this streaming variant remain unmeasured.

The 8,192-token batch-limit trial delivered 5,186 aggregate uncached prompt tokens/s at cold 2k C16. Reaching 10,000 from that measurement would require removing roughly 48% of elapsed time at fixed token count. The short index occupied at most 0.32% of the profiled target stream. Long-prefix selector speedups apply to the extension workload.

A separate cold 2k HIP-event trace after moving host KV stores off the submission thread found that MoE occupied 36.6% of target-stream time on the slowest rank, GDN occupied 28.7%, and hyperconnection mixing occupied 22.5%. These scopes include their child operations. The GDN key–key dot product consumed only 0.5% and needs the keys from its input projection. Treating the whole GDN block as independent cosine work would overstate the available overlap. The real wide-projection measurements above include the costs of putting extra dense rows on the vector ALU.

## C16 row-partition confirmation

Each member of each pair began after releasing unused allocator workspaces on all four ranks. The prefix cache stayed warm. The trim and dispatch check occurred before the timed requests.

The measured candidate used INT8 selection and overlap scheduling. Sixteen requests extended a shared 22k system prefix with distinct 2k excerpts. The control delivered 2,060 uncached prompt tokens/s at 15.17 s p95 time to first token. The candidate delivered 2,239 at 13.96 s. The measured latency, throughput and quality gates retained the existing selector.

The diagnostic recovered 16/16 independent 22k inventory records, matched 42/52 first tokens and answered all image and video prompts. The short tool suite scored 7/8. Its unforced airport lookup selected the clock tool. Those short requests fall below the 8,192-token dispatch threshold.

The same width-seven server subsequently answered 8/8 tool cases with the deployed selector. The unforced airport request contained 229 prompt tokens.

## Four selector implementations on the same serving process

The TP4/C16 run alternated all four implementations on the same trained target and drafter. It used a fresh salt for each shared prefix, real 2k suffixes, and three measured repetitions after warmup. The byte-dot branch called the AITER implementation used by the model directly.

| QSA index | Uncached prompt tokens/s (median) | p95 first token (s) |
|---|---:|---:|
| Replicated floating point | 1,886 | 19.74 |
| Four-rank floating point | 2,142 | 17.37 |
| Four-rank packed INT4 | 2,031 | 18.33 |
| Four-rank packed INT8 | 1,996 | 18.64 |

Sixteen fresh-salt long histories compared the first-token distributions at the same model inputs.

| Row-sharded index | Matching first tokens | Median KL | Worst KL |
|---|---:|---:|---:|
| FLOAT | 16/16 | 0.00000 | 0.02416 |
| INT4 | 15/16 | 0.02443 | 0.52369 |
| INT8 | 16/16 | 0.04414 | 0.25051 |

On 16 long matched prompts, the maintained INT8 path matched 16 first tokens against the floating control. Median KL on the common top-20 tokens plus remaining mass was 0.04414. The short tool suite passed 7/8 on control and 8/8 on INT8. Four-rank output checks compared both captured context lengths plus nondivisible query counts, invalid requests and invalid cache pages.

The maintained INT8 selector exceeded the predeclared long-prefix KL limit of 0.015.

Repeating the short tool suite produced 7/8 with control, 7/8 with sparse-short, 8/8 with sparse-short, 8/8 with int8. The long-prefill index dispatched on 0 ranks during these short suites.

The matched C16 serving and long-prefix quality comparison selected row-sharded floating-point scoring for production validation. It reads the existing paged floating keys, keeps the score chunk within 16 MiB per rank, and exchanges 512 selected group IDs per query. The gathered IDs occupy 16 MiB per rank at the maximum 8,192 query rows. It needs no persistent copy of the key cache.

The maintained floating implementation matched 4,516,302 expanded token indices per rank across both captured contexts and their boundary cases, on all 4 XGMI ranks. On the original captures it also reproduced the live server’s selections.

## Final launcher at the selected verification width

The default recipe uses 7 speculative tokens. At that width, switching the same process from replicated scoring to the floating-point row-sharded selector changed median uncached throughput from 2,103 to 2,273 prompt tokens/s and p95 time to first token from 14.86 to 13.73 seconds across 3 measured pairs. It matched 15/16 long first tokens with median common-top-20-plus-tail KL 0.00000 and worst-case KL 0.53674.

With the selector fixed at the production default and its A/B observer removed, a second three-repeat run measured 2,069 newly computed prompt tokens/s on the shared 22k extension and 4,302 on distinct cold 2k prompts. With the shared prefix warm and a 256-token output budget, median per-stream decode was 16.42 output tokens/s. Across the interval where all 16 requests were decoding, aggregate output was 269.3 tokens/s.

Both cold tests processed the same 31,945 prompt tokens with zero prefix hits. The batch-limit trial ran consecutive prefill-only batches. On the production launcher, each measured cold batch followed the 256-output-token workload.

## Reproduction artifacts

On the study machine, `logs/qwen4-tp4-optimization/valu-wave64/` holds the tested `valu_prefill.hip` and `valu_int8_score.hip`, generated gfx908 instructions and per-rank GPU-event timings. `valu-real-inputs/` holds the measured model inputs and reference outputs. The four-rank native INT8 branch and its input checks are archived under `valu-wave64/maintained-int8-source/`. The HIP build used `hipcc -std=c++17 --offload-arch=gfx908 -O3 -DQWEN4_VALU_WAVE_BOUND -fPIC -shared` for the one-wave implementation.

From the Qwen4 serving checkout on the study host, the following commands replay the four-rank operator comparison and the bounded-workspace check against the recorded inputs.

```bash
study="$PWD/logs/qwen4-tp4-optimization"
export PYTHONPATH="$PWD/python_startup:$PWD:$PWD/../int8-aiter"
HIP_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 "$study/valu-wave64/replay_tp_rows.py" "$study"
OMP_NUM_THREADS=2 .venv/bin/python "$study/valu-wave64/replay_tiled_topk.py" "$study"
```
