# Muse Glimmer 1.5 30B INT4 recipe (`glimmer15`)

Active goal: serve `meta-models/Muse-Glimmer-1.5-30B-INT4` with its DFlash-2
assistant `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` on 4x MI100 as
`MI100_RECIPE=glimmer15` (API model id `muse-glimmer`), with
4-GPU XGMI, 4-GPU PCIe, 3-GPU (PP3), 2-GPU and 1-GPU profiles, a compose file
(`docker/mi100/compose.glimmer15.yaml`), a systemd unit and docs, and tuned
kernels. Updated 2026-12-19 (GEMM engine section added).

## Numeric contract (frozen, no exceptions)

Every dtype stays as the checkpoint ships it; every quantize/dequantize is
bit-identical to Meta's reference (`pytorch/executorch`,
`examples/models/muse-glimmer`: `model/torchao_8da4w_reference.py`,
`model/model.py::fractional_q4_qdq`, `model/dflash2.py`), ported in
`vllm/model_executor/layers/quantization/fractional_q4/reference.py` (BSD-3,
Meta). No dequantize-at-load, no FP16, no `VLLM_GFX908_*` int8 lever, no int8
KV substitute, no retraining. The only permitted difference from the
reference is GEMM / all-reduce summation order.

Target linears and lm_head duplicate Meta's *inference* kernels
(`backends/cuda/triton/kernels/q4_zpf16_a8_*`), not the eager training
reference (owner's correction, 2026-12-19): exact INT32 dot per 256-group on
tensor cores, FP32 group math, BF16 output, accepted within Meta's own bound
(`tests/test_q4_zpf16_a8_linear.py::check_linear`). The eager
`_packed_linear` and the test-only `q4_zpf16_a8_fake_quant_linear` (BF16
matmul) are not the target. The drafter stays W4A16 (BF16 operands), which is
what GGUF inference does with the same codes.

| Surface | Storage | Math |
| --- | --- | --- |
| Target linears (416), lm_head | uint4 + fp16 scale + fp16 offset, gs256, Meta packed layout consumed as stored | activations `scale=fp16(amax*fp32(1/127))` floor 2^-24, `codes=clamp(rtne(x/scale), +-127)`; `y = a_scale * sum_g scale[n,g] * (dot_g(q,a) + offset[n,g] * asum_g[m])`, dot and asum exact int32, FP32 group math, BF16 out |
| Drafter linears (36) | same | weights as above, activations bf16 untouched |
| embed_tokens | same | row gather, `bf16((q+off)*s)` |
| KV, 13 global NoPE layers | q4 + fp16 scale + fp16 offset, gs32 along head_dim, per token per KV head | `fractional_q4_qdq` on K (after k-norm) and V (after v-proj); attention reads `bf16(qdq)` |
| KV, 39 SWA layers; drafter KV | bf16 | none |
| Vision int4 (200) | uint4 + fp16 scale + fp16 min, gs32 | `bf16(q*scale + min)` |
| Vision int8 (100) | int8 + fp16 scale, gs32 | `bf16(q*scale)` |
| Drafter conv / selector / SwiGLU / top-k | bf16 | conv fp32 one rounding; selector sum fp32; silu rounded then product rounded; lowest token ids at a tied cutoff |

## State

Verified (unit + one-GPU tests):

- int8-aiter `aiter/ops/triton/gemm/basic/gemm_w4_zpf16.py`: packed GEMM
  family (`gemm_w4_zpf16`, `gemm_w4_affine`, `gemm_w8_sym`). One-hot probes
  show bit-exact weight rows; tile configs give bit-identical outputs; TP4
  `down_proj` shards that start inside a group are exact (`k_offset`);
  bias is added to the fp32 accumulator. No split-K, FP fusion off.
  `q*scale` is exact in fp32 for 4/8-bit codes, so FMA cannot matter here.
- vLLM `fractional_q4` package: `FractionalQ4Config` (drafter, W4A16) and
  `FractionalQ4W4A8Config` (target; selected through
  `override_quantization_method` on `model_type == "muse_glimmer"`), linear /
  embedding / vision-QKV methods. Tests: `tests/quantization/test_fractional_q4.py`
  (30 pass).
- Drafter: `qwen3_dflash.py` / `qwen3_dflash2.py` guards and reference
  arithmetic, gated on `is_fractional_q4(quant_config)` so the other recipes'
  paths are byte-identical. `LogitsProcessor.get_top_k_tokens_reference_rule`.
  `load_dflash_model` refuses a non-BF16 draft KV and a non-NEOX target.
  Tests: `tests/models/test_dflash2_fractional_q4.py` (8 pass).
- `muse_glimmer.py`: vLLM PR #75696 ported by patch (ij position encoding,
  video pool factor + chunked vision forward, quant-aware vision linears,
  quantized `embed_tokens`). The PR's video-budget plumbing that needs newer
  core APIs (`_get_effective_mm_processor_kwargs`, `_get_canvas_with_most_tokens`)
  is not in the fork; the fork's older versions remain. Imports OK; not yet
  exercised end to end.
- Serving venv: transformers 5.9.0 -> 5.20.2 with huggingface_hub 1.33.0,
  tokenizers 0.23.3, safetensors 0.8.0 (previous versions in
  `agents/tmp/glimmer15/venv_before_transformers_upgrade.txt`). Torch unchanged.
- Checkpoints at `~/models/Muse-Glimmer-1.5-30B-INT4` (15 GiB) and
  `...-assistant` (1.7 GiB), revisions `a40eef96` and `1966a87a`.

Recipe pieces: KV `q4_gs32_zpf16` write kernel (exact `fractional_q4_qdq`)
and read kernels in `vllm/v1/attention/ops/q4_gs32_zpf16.py` with
`KVQuantMode`/`CacheDType` and the ROCm unified attention wiring (5 tests
pass); `scripts/serve_recipe_glimmer15.sh`, the `glimmer15` case in
`scripts/mi100-serve.sh`, `compose.glimmer15.yaml`, `vllm-glimmer15.service`;
a single-GPU TP1 boot of the target with real weights (coherent greedy
output).

## GEMM engine (2026-12-19)

Evidence and design notes: `docs/gfx908_mfma_valu_benchmark.md` (raw rates,
all four cards, library tables, CK tuning) and `docs/gfx908_w4a8_gemm_report.md`
(kernel prototype). Sources: `benchmarks/kernels/mi100_mfma_valu/`,
`benchmarks/kernels/mi100_w4a8_qad/`; raw logs under
`logs/gfx908_mfma_valu_bench/` (gitignored).

- Hardware, measured: 94-101 raw int8 TOPS per card at the cap (GPU 2 slowest);
  a wavefront runs one `32x32x8` MFMA per 64 cycles; one quad gives 16 VALU
  wave-instructions per MFMA slot; per-lane strided global loads saturate
  L2/HBM with partial lines.
- Libraries at the Glimmer shapes: tuned CK int8 65-71 TOPS at large M, 160-440
  GB/s at M<=32; nothing does packed int4 with group scales.
- CK tuned rows for the 50 Glimmer shapes are appended in `int8-aiter`
  `aiter/configs/a8w8_tuned_gemm.csv` (best is always `splitK=0`); the JIT
  module must rebuild to use them.
- `benchmarks/kernels/mi100_w4a8_qad/w4a8_gs256.hip`: correct against Meta's
  bound in all ten cases, 39.5 TOPS at 8192x9984x6656 (42% MFMA). VALU-bound:
  2,024 instructions per wavefront per group against ~760 budgeted
  (accumulator moves and runtime selects). Compile-time selects (version 7)
  were correct but slower at 256 VGPRs.

Kernels integrated (2026-12-19, commit d0a3e86ac5 and after): kernel sources in
`vllm/model_executor/layers/quantization/fractional_q4/kernels/` (stream,
tile with K slices, int8_act_quant, silu_mul, bindings.cpp), loaded as a JIT
torch extension by `fractional_q4/w4a8.py` (~20 s once; `gcnArchName` is
"gfx908:sramecc+:xnack-", guard on the part before ":"); `FractionalQ4LinearMethod`
routes every quantized fractional layer through them for every M and shard.
The checkpoint is the CANONICAL `low_nibble_even_col` layout; Meta's
`pack_q4_zpf16_linear` (a nibble permutation per 256-block) is applied to the
linears at load (an earlier note here had that layout as the checkpoint's:
wrong). A row shard's kernel-layout bytes are whole 128-code blocks from
`shard_blocks(k0, L)` (the edge blocks are shared with the neighbour rank).
Tests: `tests/quantization/test_fractional_q4_w4a8.py` (27) + the existing
suite: 60 pass.

Oracle: `VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE=1` runs Meta's inference math in
float64 torch (`reference.inference_linear`); slow (0.2 tok/s at TP1) but the
reference for E2E logprob comparisons. `VLLM_FRACTIONAL_Q4_EAGER_CHAIN=1` is
the eager-QAD oracle. `VLLM_GLMIMMER_W4A8=0` disables the kernels.

Boot facts (TP1 via `scripts/serve_recipe_glimmer15.sh`, SPEC=0, MAXLEN=4096):
the recipe now boots on the real checkpoint with the kernels (15.79 GiB,
KV cache 12.1 GiB, coherent greedy output). Fixes needed: the vision-QKV
loader takes the shard id as a positional argument (merged-linear loader
under `--mm-encoder-tp-mode data`); `mlp.fc2.weight` (Q8_0) maps to
`c_proj.weight_packed`; MAXG 128 in the quantizer (TP1 down_proj has 78
groups). Environment: `LD_LIBRARY_PATH=/opt/rocm/lib` is REQUIRED for the
AIS loader (libhipfile) and crashes `import vllm` with a double-LLVM error
unless the int8-aiter checkout is on PYTHONPATH (imported first) - the serve
script does both; keep them together. Do not add /opt/rocm/lib when testing
in a bare shell. `LOAD_FORMAT=safetensors` avoids AIS if needed.
Tools: `agents/tmp/glimmer15/probe.py <port> <out.json>` (8 prompts, greedy,
logprobs), `bench_decode.py <port> <C> <P> <G>`.

E2E validation (TP1, 2026-12-19): with `VLLM_GLMIMMER_NO_SPLIT_K=1` the kernel
server and the float64 oracle (`VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE=1`, now
reproducing the kernels' FP32 rounding; `reference.inference_linear(...,
split=)`) give identical continuations and logprobs (max |d| 0.000000 over 384
tokens, 1920 top-5 entries). With split-K on narrow layers (q/k/v, gate_proj,
k/v at TP1) outputs differ by one BF16 ulp in a few entries - Meta's
splitk_reduce order, verified identical in 270 (shape, split) cases. vs the
fallback (eager QAD numerics): median 0.003 nats. Each server is reproducible
across boots. Tile kernel: ~25% faster after making the epilogue compile-time
(per-stage issue 730 -> ~320 instructions; it was issue-bound: no-MFMA took
95% of the time); 43.6 TOPS at 8192x9984x6656 on GPU 2.

TP4 boot (2026-12-19), three fixes in turn (each found only by booting the
real recipe; TP1/SPEC=0 boots hide all three):

1. `supports_encoder_tp_data = True` on the model class (the recipe's
   `--mm-encoder-tp-mode data` was silently downgraded to `weights`, and the
   vision-QKV guard then refused at TP>1).
2. Drafter: `DFlashGroupedConv.kernel_projection` is plain BF16 in the
   assistant checkpoint; it must take `quant_config=None` under fractional_q4
   ("All linear layers should support quant method" otherwise).
3. KV pages: the assistant's 5 layers are sliding window (`layer_types`) with
   2 KV heads per rank at TP4 (1024 B/token) against the target skip layers'
   1 (512 B/token). `Platform._align_heterogeneous_kv_block_size` sized the
   shared page for the target only (block 64 -> 10240 B), smaller than the
   draft's smallest kernel page (16 x 1024 B) -> `assert page_size_padded >=
   unpadded_page_size_bytes` in `resolve_kv_cache_layout`. The alignment now
   includes a sliding-window drafter's page (TP4: primary block 128, shared
   page 20480 B; SW layers block 32, draft block 16) and `Attention.
   get_kv_cache_spec` pads an SW layer only inside its own page. Tests in
   tests/v1/worker/test_gpu_model_runner.py.

Load time: a failed boot kills ranks mid-write of the AIS repack cache
(8.49 GB per rank); the next boot rebuilds the missing ranks at ~5 MB/s
(25 min). A boot with all four rank caches written loads in 2-3.5 min and
reaches "Application startup complete" ~6 min after launch.

Step anatomy at TP4 (2026-12-19, greedy, short context, kernels on):

- SPEC=0: C1 14.0 tok/s (70.7 ms/step), C8 91.5 tok/s (87 ms/step), C32 316
  tok/s (101 ms/step). GPU-bound: the target's FULL forward graph replays in
  82.7 ms at M=1 (`[graphtime]`); all CPU phases together ~6 ms (`[pphase]`).
- SPEC=1 (NS=15): 1 + sum(per-position acceptance) tokens/step: 16 on
  predictable text, 8.1 on code, 3.7 on factual prose (greedy). C1 95-125
  ms/step; C32 synthetic 780 tok/s decode window (~560 ms/step).
- Measured pieces of the 70-83 ms step (standalone, 4 GPUs or one):
  - RCCL all-gather of the row amax `[16,1]` fp32: 225 us in-graph; 2 per
    layer x 52 = 22-23 ms/step. THE dominant non-GEMM cost; it was my W4A8
    row-shard exchange (`tensor_model_parallel_all_gather`). Fixed 2026-12-19:
    `methods._full_row_amax` all-reduces a `[rows, tp]` one-hot-column matrix
    through the fork's custom all-reduce (exact: one contributor per column)
    and maxes locally: 53 us vs 248 us on a real 4-GPU custom AR
    (`agents/tmp/glimmer15/amax_tp4_check.py`). Switch
    `VLLM_FRACTIONAL_Q4_AMAX_ALL_GATHER=1` keeps the old path for A/B.
  - fork's custom all-reduce `[16,6656]` bf16: 21 us eager (x104 = 2.2 ms).
  - graph node overhead 1.5 us; the model's eager-op RMSNorm 25 us per call
    in-graph (~10 kernels; 4 per layer + 2 QK-norms).
  - attention, in-graph per call: q4 global (13 layers, page 128) 18 us at
    C1, 51 us at C32 ctx 300, 257 us verify C32x16, 4.29 ms at C32x40k (205
    MB read -> ~48 GB/s: the long-context target); BF16 SW (39 layers, page
    32) 26 / 38 / 99 / 225 us.
- Tracers do not work on this stack: rocprofv3 kernel tracing wedges every
  worker queue at the first traced dispatch (queue_interposition spin), also
  when attached (ptrace_scope=1 refuses attach anyway); torch profiler
  records CPU ops only; in-graph event pairs fail across replays. The
  serve script's `ROCPROF=1` switch (from the Flint recipe) is in place but
  unusable here. `VLLM_STEPPHASE=1 VLLM_STEPGPU=1 VLLM_STEPWALL=1
  VLLM_PPHASE_FILE=<path>` and `VLLM_ATTNTRACE=1` (`[graphtime]`) work.
- Standalone collective tests: plain `torchrun` + `dist.init_process_group
  ("cuda:nccl,cpu:gloo")` + `CustomAllreduce(dist.new_group(backend="gloo"),
  device=rank)` works; vLLM's own group init (mp.spawn or torchrun) hangs in
  ProcessGroupGloo creation. Scripts: `agents/tmp/glimmer15/rccl_coll.py`,
  `attn_bench.py`, `node_overhead.py`. Never `pkill -f` a pattern that is in
  the invoking command line.

State (2026-12-20): committed and pushed through 45962b49e0; in the next commit: the
joined qkv+gate projection and the burst quantizer (bit-identical; W1 C32@44k 262-311
tok/s at a 0.26-0.29 s step, prefill 1418-1631 tok/s), VLLM_STEP_TIMELINE (the captured
forward cut into pieces; boot with VLLM_DISABLE_CUDAGRAPH_MEM_PROFILE=1
GPU_MEMORY_UTILIZATION=0.80), the custom one-shot all-gather/reduce-scatter enabled on
ROCm (was gated on is_cuda()), LAYOUT=tp4|tp2dp2|dp4|tp1 via scripts/tp-layout.sh,
bench --warmups, docs/gfx908_tp_layout_report.md. int8-aiter a83b9de7b2 (nothing new).
Tests: tests/quantization/test_fractional_q4*.py, tests/models/test_dflash2_fractional_q4.py,
tests/v1/attention/test_q4_gs32_zpf16.py, tests/test_glimmer15_launcher.py,
tests/utils_/test_step_timeline.py; battery 4/4. tests/distributed/test_custom_all_*.py
cannot run here (no ray in the venv). Ledger rows GLIMMER15_*_20261219/20 through
GLIMMER15_TP_LAYOUT_CAMPAIGN_20261220.

Facts worth keeping that the report states with numbers:

- The first TP4 wiring (row amax via RCCL all-gather) degraded outputs:
  against the one-card kernel server, shared-prefix token logprob mean |d|
  0.120 max 1.09 and 5/8 same top-1; with the custom-all-reduce exchange
  0.031 / 0.46 and 8/8. "Coherent greedy text" was too weak a check.
- Step anatomy at short context: five GEMMs 23 ms, ~5000 small kernels
  ~18 ms, collectives ~8 ms after the fix; attention 1.2 ms. SPEC=0 C1
  37 ms/step (27 tok/s), C32 76 ms/step (422 tok/s); with the drafter at
  NS=15 60-65 ms/step at C1.
- Served (recipe sampling), 3 repeats: NS=15: W1 C32@44k 32-35 tok/s
  (2.9-3.1 s/step), W1 C12 49-52, W2 C12 332-341. NS=7: W1 C32@44k
  73.8-84.8 (1.18-1.34 s/step), W1 C12 87-96, W2 C12 342-395; tokens per
  step 2.82 vs 2.93. NS=3: W1 C32@44k 102-113 tok/s, W1 C12 115-129, W2 C12
  268-297 - all with every layer on q4 K/V (superseded: see the sliding-
  window fix below). Per-position acceptance under
  sampling [0.67, 0.41, 0.27, 0.18, 0.13, 0.09, 0.08]: positions 0-2 carry
  most of it, so a smaller NS trades almost nothing.
- Long-context prefill: q4 attention launch (BLOCK_M 16 -> 128 for prefill
  chunks): 95 s -> 45 s for a 40k prompt (888 tok/s); still ~70% of a
  prefill chunk outside the GEMMs (unattributed; GEMM-bound would be 3.4k
  tok/s). Cold 40k prompts are admitted one at a time (each chunked prefill
  takes a whole 2048-token budget step), so W1 with a shared prefix is the
  valid C32-at-44k test.
- Tracers: rocprofv3 kernel tracing wedges the workers; torch profiler is
  CPU-only here; in-graph events cannot be queried across replays. Use
  VLLM_STEPPHASE/STEPGPU/STEPWALL/PPHASE_FILE and standalone torchrun
  microbenchmarks (agents/tmp/glimmer15/rccl_coll.py, attn_bench.py,
  attn_blockm.py). vLLM's own group init hangs under torchrun/mp.spawn
  here; plain torch.distributed + CustomAllreduce works.

Tooling: agents/tmp/glimmer15/measure2.sh <tag> [ENV=val...] (boot,
prefill-only, quick greedy probes, logprob probe, W5 + 3 x W1/W2);
controls.sh oldamax spec0 ns7 fallback (its NS W1 rows need
logs/glimmer15-pass/<tag>/ to exist; use ns_w1.sh with NSV=<n> instead);
probe.py, acc_probe.py, bench_served.py (ms_per_step is per draft: multiply
by C for an engine step), prefill_only.py, longpath.py. Run
scripts/bench_hy4_workloads.py through the interpreter. Never pkill/pgrep
-f a pattern that appears in the invoking command line (four commands lost).

Sliding-window K/V fix (2026-12-19 night): the launcher had passed the skip
list as a JSON array; the flag takes bare kinds, so all 52 target layers had
q4 K/V and the 39 sliding-window layers lost their window. Found by
counting attention trace lines in an eager boot (52 on the q4 path, 0 on the
BF16 paths) after VLLM_STEPPHASE showed the whole long-context cost inside
the forward. With `--kv-cache-dtype-skip-layers sliding_window`: W1
C32@44k 218-238 tok/s (0.33-0.37 s/step; was 102-113), W1 C12 188-207 (was
115-129), prefill 40k 1173 tok/s (was 888); acceptance per position 0.69,
0.47, 0.30 (was 0.66, 0.42, 0.26). NS=7 re-measured: 141-170 / 159-188 on
W1, 330-354 on W2: NS=3 stays the default. tests/test_glimmer15_launcher.py
pins the argument list (mutation-checked on the JSON-quoted form). With that
kernel: W1 C32@44k 252-284 tok/s (0.29-0.32 s/step), W1 C12 205-225, prefill
1253-1435 tok/s; end-to-end logprob shift vs the previous server mean
0.0027 max 0.16, top-1 unchanged at 369/369 shared positions.
Instrumentation that now works: VLLM_ATTNTRACE=1 in an eager boot prints
per-layer attention time on every path (`[attntrace] <path> calls N |
kernel us/call`); in graph mode the drain still finds no boxes.

Fused RMSNorm (2026-12-20): MuseGlimmerRMSNorm keeps torch's float/pow/mean/rsqrt
(torch's rsqrt on ROCm is the correctly rounded value; Triton's tl.rsqrt
differs on 11% of inputs, 1/sqrt on 27%) and does the other five ops in one
Triton kernel (vllm/model_executor/layers/rmsnorm_apply.py): bit-identical
(200 standalone cases, the model-level test, and served: 8/8 continuations,
max |d| 0.000000 over 1920 top-5 entries). The norm halves (M=128: 72 ->
37 us; M=2048: 1342 -> 645 us). Served: prefill 1364-1566 tok/s (was
1253-1435); W1 C12 224-249 tok/s; W1 C32@44k step 279-308 ms (was 288-318).

Remaining, in order:

1. The 1000 tok/s target is not met: W1 C32@44k 262-311 tok/s at NS=3 (0.26-0.29 s
   a step). The step is measured in pieces (docs/gfx908_w4a8_gemm_report.md, "The
   step, timed in pieces"): attention 92 ms (a serial scan per sequence: 7.0 ms a
   layer-call for one sequence at 44k), GEMM kernels ~70, drafter 35, norms+RoPE 22,
   quantizers ~14 now, collectives 8. The weight split is not a lever
   (docs/gfx908_tp_layout_report.md: TP4 kept). Levers, largest first:
   a. The q4 attention kernel itself. CORRECTION 2026-12-20: its 64 K/V splits are
        already on in serving (the 3D mode is for num_seqs <= 256, q rows <= 256);
        the "off below 256 sequences" note read the condition backwards. Under load
        the kernel sits at ~6.8 32-token tiles per microsecond per rank whether 64
        or 2,048 programs run (6.5 ms a layer-call at C32/44k); num_stages 2/3/4 are
        15/21/24% slower (re-measured 2026-12-20, attn_stages.py with the knob
        monkeypatched); the full-tile loop is 1,439 instr per wavefront per tile,
        40 MFMA (address arithmetic for per-token gathered loads, nibble unpacking).
        A shared-prefix pass would not cut tile visits (each program already applies
        a tile to 32 rows). FLOOR (corrected 2026-12-20: the slot is 32.3 cycles, measured with
        s_memtime, not the int8 MFMA's 64): with 16 valid rows the dots are
        v_mfma_f32_16x16x8bf16 (gfx908 has no 16x16x16 bf16), 2,048 MACs a 32-cycle
        slot = 255 MACs/cycle/CU, half the int8 rate, 69 TFLOP/s at 1.131 GHz: 64
        MFMA a tile visit, 352,000 visits a layer-call at C32/44k = 1.33 ms. The
        Triton kernel's 6.5 was 20% of that. Prefill attention floor 1.25 ms a
        layer-call for a 2048-token chunk at 40k. The W4A16 linears with their
        measured tiles run at 13-27% of that rate, so a HIP W4A16 GEMM is worth
        under 5 ms a step (low priority). For bit-identity with the Triton kernel
        the only order-sensitive op is tl.sum(P, axis=1) (the row sum of 32 exp
        terms); everything else (dequant fma + bf16 round, exp -> v_exp_f32(x*log2e),
        the MFMA chains, L*alpha+l_j) is instruction-for-instruction reproducible.
        USER DIRECTIVE 2026-12-20: the rewrite is to be done in FlyDSL, not HIP
        (agents/skills/activated/write-flydsl-kernel). HIP notes, for the record: clang has
        no gfx908 bf16 MFMA builtin, and inline asm with the "a" accVGPR constraint gave
        internally inconsistent results (wait-state hazards around chained MFMAs), so the
        HIP layout probe was dropped (it had been benchmarks/kernels/mi100_q4_attn/). One
        clean observation from a single padded MFMA: C slot = r % 4 with the row group in
        lane bits 4-5. Triton's own form, from its cached ISA: `v_mfma_f32_16x16x8bf16
        a[d:d+3], vA, vB, a[c:c+3]`, bf16 rounding by truncation (v_lshrrev 16 + v_perm),
        exp as v_exp_f32(x * log2e), 40 MFMA per wavefront per 32-token tile (160 a tile
        visit against the 64 the arithmetic needs: the column waste a rewrite removes).
        Measured with
        agents/tmp/glimmer15/attn_scaling.py, attn_stages.py, attn_occ.py (249
        regs, 4 warps, 1 program per CU), isa_blocks.py on the Triton cache ISA.
   a2. Two more closed with data: the weight-streaming GEMM in two 64-row halves
        instead of the tile kernel at M=128 (gate_up: 873 vs 477 us; no), and a
        compiler-barrier prefetch of the tile GEMM's LDS operands (stage 3,680 ->
        3,521-3,549 cycles: 4%).
   b. The tile GEMM's stage (2026-12-20): an int8 32x32x8 MFMA holds its SIMD 64.7
        cycles however many are in flight (mfma_rate/rate.hip; 507 MACs/cycle/CU peak,
        138.9 TOPS at 1.131 GHz), so the floor is 2,048 and the stage is ~3,570. Eight
        clocks a stage (tileisa/tile_probe.hip): k-steps at the floor; stores ~430, load
        issue ~510, barrier ~650. CLOSED, each bit-identical on every shape: LDS swizzle
        (0.97x), 8 wavefronts two per SIMD (0.76-1.09x), ring barrier without vmcnt(0)
        (0.98-0.99x, 0.69x at M=128). The bound is the load pattern: 5.6 B/cycle/CU at 64 B
        a row a round, 7.3 at 128 B (mfma_rate/scatter_rounds.hip); a stage needs 7.8.
        CLOSED 2026-12-20: pair loads (two stages share each row's 128-B block; four
        register sets indexed (stage - first) & 3; loop unrolled over two groups;
        tileisa/w4a8_tile_pair.hip, A/B w4a8_pair_ab.hip) are bit-identical on the large
        shapes (the K=1664 slices with a half group at both ends still differ) and slower
        everywhere: 0.90-0.92x at M=512-8192, 0.60x at M=128, 256 regs. Not adopted; the
        microbench's per-round gain does not carry into the kernel. The stage's ~1,500
        cycles outside the k-steps stand after four closed ideas. Next GEMM lever: a taller
        M tile (fewer bytes per MAC), prefill only.
   c. The drafter (timeline 2026-12-20, C32, 36.4 ms in pieces): combine_hidden_states
        (fc, W4A16 [128x33280]@[33280x6656]) 6.1; draft attention 10.2 (5 layers: the
        AITER windowed kernel is only 0.36 ms a layer; the rest is qkv/o W4A16 + norm +
        RoPE: see the finer marks below); MLP 9.3;
        candidates 4.0; conv prepare + norms 2.9; ctx K/V 2.0. 19 of the 36 ms are W4A16
        linears at 2-18 TFLOP/s. DONE: measured gemm_w4_zpf16 tiles per shape and M range
        in fractional_q4/methods.py (_W4A16_TILES; every valid tile bit-identical, 256/256
        configs x shapes x M 16-256): drafter GEMMs 22.4 -> 12.9 ms at C32, 14.4 -> 8.3 at
        C12. Served A/B: logs/glimmer15-pass/w4a16tiles; timeline (steptl5): drafter graph
        36.4 -> 33.2 ms in pieces, combine 6.13 -> 3.53. Finer marks show, per draft layer:
        qkv_proj 331 us, q/k norms 123, RoPE 123, the attention call 840 (the AITER windowed
        kernel is 360 standalone at the same shape), o_proj 584 (about 130 of GEMM: the rest
        looks like an RCCL all-reduce, ~390, where the custom one is 65 -- check whether the
        drafter's o_proj output buffer is registered with the custom all-reduce). MLP is
        1.9 ms a layer. Open: those two (~4 ms a step together). A HIP W4A16 GEMM is low
        priority (the tiles already run at 26-53% of the BF16 peak).
        (bf16 MFMA, ~8 ms more), the remaining ~1 ms a layer inside the draft attention.
   d. Prefill: 97 ms of a 2048-token chunk are two 26 MiB all-reduces per layer at
        the fabric's rate; fewer K-sharded linears is the only lever there.
2. The all-gather and reduce-scatter one-shot kernels are capped at 2 MiB and
   16 MiB: prefill-shaped calls still go to RCCL (250-550 us a call).
3. Whole-model replicas (LAYOUT=dp4) exist as a lever and were not measured for
   this model (each GPU would hold and stream all 16 GiB of weights each step).
4. `VLLM_Q4_ATTN_TILE=64` is still untested served; the NS=7 column in the docs
   was not re-measured after the attention kernel, the norm, the joined
   projection and the quantizer.
   Standalone GPU work: PYTHONPATH=$PWD/python_startup:$PWD:$PWD/../int8-aiter
   LD_LIBRARY_PATH=/opt/rocm/lib; collectives need torchrun with plain process
   groups (CustomAllreduce(dist.new_group(backend="gloo"), device=rank)); never
   put collectives under `if rank == 0` (it deadlocks on the barriers).
2. The all-gather row-amax exchange degraded TP4 outputs and is kept only
   as the A/B switch (VLLM_FRACTIONAL_Q4_AMAX_ALL_GATHER=1); not
   root-caused. Other tensor_model_parallel_all_gather uses on this stack
   are worth the same A/B.
3. Harness: bench_hy4_workloads refuses an existing --output directory
   (move old runs aside first; a rerun into the same directory silently
   re-reads the old measurement.json).


## q4 attention in FlyDSL (2026-12-20)

`../int8-aiter/aiter/ops/flydsl/kernels/gfx908_q4_gs32_attn.py` (int8-aiter main,
commits faef545716 .. eceb5c59a4): the decode/verify path of `_attn_q4_gs32_tiled`
operation for operation, behind `VLLM_Q4_ATTN_FLYDSL=1` in `unified_attention_q4_gs32`
(the split-KV shapes only; prefill chunks keep the Triton prefill kernel). Exactness
harness `agents/tmp/glimmer15/flydsl_q4_attn_test.py` (10 cases, segment buffers and
reduced output bit for bit, deterministic); interleaved timing `attn_ab.py`.

What the reference does, each found by a bit comparison (do not re-derive):
- `.to(tl.bfloat16)` rounds to nearest even (LLVM: bits + 0x7fff + the dropped half's
  low bit); `fx.BFloat16(x)` does the same; truncation moved maxima by 1e-2.
- P and alpha reference the RUNNING maximum max(M, tile max).
- P.V operands are kWidth-4: MFMA step t sums k = 16*(t//2) + 4*lh + 2*(t%2) + {0,1}.
- The masked tile range starts at safe_hi, not at the segment's first tile.
- tl.exp is v_exp_f32(x*log2e) with the ldexp path below -126; L*alpha+l_j is one fma.
- Query lengths may be ragged; the block mapping is cu[i] // block_q + i.

Design (v6): one program per (query block, K/V head, segment), 256 threads, 16 rows.
Q operand pairs in 16 VGPRs a lane; K double-buffered (68-stride rows), V^T single
buffer staged by the V threads after P.V, K by the K threads then (the tile after
next); raw tiles fetched three ahead by unconditional loads (a conditional merge of
loaded words waits for them: 1500 cycles a tile), block-table entry carried an
iteration ahead; 64-bit addresses from per-thread bases + uniform strides (fp16
strides are ELEMENTS: double them to bytes, once); Q.K^T a tile ahead on
wavefronts 0,1 (one token half each, 16 chained MFMAs, B operands loaded first) in
two 8-step halves around the softmax's first half, its accumulator written to the
single score plane after P.V; round-to-nearest in 3 integer instructions (no NaN
test). LDS 30.0 KB and 118 VGPRs: two workgroups a CU, which is where most of the
gain came from (one wavefront an SIMD exposed every latency: a softmax step is 917
cycles alone and did not speed up with fewer instructions). Per-tile wall at two
workgroups (v5): fetch 812, QK issue 900, softmax 1506, PV 320, plane write 300,
staging 1452.

Measured, one idle MI100, interleaved, identical outputs: per layer-call at C32 x 4
tokens @ 44k, Triton 6.65 ms; v1 5.56, +unconditional fetch 5.12, +two workgroups
4.27, +QK ahead 3.96, +interleave/round/addresses 3.43 (1.95x); decode C32 x 2
2.21x; 1k context 1.27x. Floors measured on one wavefront: v_exp_f32 ~95 cycles
latency, nine independent cost as one; ds_bpermute ~32; LDS round trip ~64.

Served (logs/glimmer15-pass/flydslq4, ledger GLIMMER15_Q4_ATTN_FLYDSL_20261220):
W1 C32 44k 205.2/221.0/229.1 ms a step against 253.5/271.3/283.5 (373.5/342.9/352.6
tok/s against 323.1/279.5/267.7), W1 C12 125.8/131.5/135.8 against 136.3/143.8/150.5,
W2 unchanged; probe 8/8 continuations, max |d| 0.000000. Where the step is now
(timeline of the previous boot, agents/tmp/glimmer15/tl/w1c32.*): verify graph 231 ms
= attention 101 (13 q4 layers 86 -> 45 with this kernel, 39 windowed ~14) + GEMMs 102
(down 31.6, gate_up 26.3, qkv 25.3, o 18.7) + norms 15; drafter graph 48 ms. The tile
GEMM at M=128: qkv's 10 column tiles leave 110 of 120 CUs idle; the streaming kernel
at M=32 does qkv in 35 us against the tile kernel's 486 (o_proj 22 against 360).
agents/tmp/glimmer15/tile_vs_stream.py measures the two at M=128 (only gate_up was
recorded: stream halves 873 vs tile 477 us, no); measured 2026-12-20: the streaming
halves only match the tile kernel on qkv (288 vs 306 us) and lose elsewhere -- closed.
Tile GEMM split-K (GLIMMER15_TILE_GEMM_SPLITK_20261220, kernels/w4a8_tile.hip
w4a8_tile_split_launch + w4a8_stream.hip's reduction, w4a8.tile_split, methods
_kernel_linear): one launch, block z the split (as separate launches the kernels
serialize and every shape got slower); standalone M=128 qkv+gate 303 -> 121-125 us
(split 6), down 287 -> 219 (2), o_proj 63 -> 56 (2), gate_up unsplit (78 tiles: any
split is a second wave); served W1 C32 199.2/210.3/222.9 ms against 205.2/221.0/229.1
(397/379/357 tok/s). Oracle bit for bit over 4 shapes x 7 splits; against unsplit
0.004-0.011% of outputs one BF16 ulp. The split's candidates stop at six (the parts
qkv 10 tiles and gate 8 tiles then agree with the joined 18). VLLM_FRACTIONAL_Q4_TILE_SPLIT=0.
The fine timeline (VLLM_STEP_TIMELINE marks q.amax/q.xchg/q.quant/q.gemm in
_kernel_linear; tl/w1c32.* records with pieces 1250) of the FlyDSL boot: verify graph
182 ms = GEMM kernels 69 + attention 47 + norms/gate/act 26.6 + quantizer launches
16.6 + amax exchanges 5.7 + bias & all-reduce after o_proj/down 16 + rest of the
linear sections 11. The drafter's graph in the C32 step is the 77-piece tokens32
capture (~19 ms), not the 48 ms tokens4 one (that is the target at one sequence).
The all-reduce mode is closed (GLIMMER15_AR_CAR1_20261220, rejected). The glimmer15
script leaves VLLM_TP_AR_FP32 unset under XGMI: one bf16 custom-AR kernel a reduce,
1-stage under 512 KB and 2-stage above, so 2-stage at the verify shape (1.7 MB). An
earlier note here called that "gather mode, three kernels" and budgeted 7 ms: wrong.
Measured on four ranks (agents/tmp/glimmer15/ar_mode_run.sh): 2-stage 64 us, 1-stage
120 us at 128x6656 bf16 (21.5 both at 4x6656); the 1-stage kernel equals the
fixed-order contract on 10.2M outputs, the 2-stage deviates from it on 0-2 of
851,968 a trial (1-2 ulp) with wide-range partials, none with same-scale ones. Served
with car1: 198.0/212.0/222.0 ms against 199.2/210.3/222.9: no gain, the slower
kernel. Keep the baseline.

The RMSNorms are fused (GLIMMER15_FUSED_RMS_NORM_20261220, accepted):
fractional_q4/kernels/rms_norm.hip + rmsnorm_apply.rms_norm; bit for bit with eager
(239.6M outputs, 1.69M rows' FP32 scales), served W1 C32 192.3/203.3/213.2 ms against
199.2/210.3/222.9, prefill +9-10%. torch's row order is reproduced only where ATen keeps
a row in one warp (row_lanes); elsewhere the eager chain. Lessons: compare the scale
(rstd) bits, not only outputs (a scale one unit off moves a BF16 output about once in
50,000 elements); a lane's loads must be in flight together (29 -> 15 -> 12 us); the
burst count must be compile-time per shape (a fixed 32-slot array cost the one-vector
QK rows 3.4x).

Where a step goes (measured 2026-12-20, VLLM_STEPPHASE=1 VLLM_STEPGPU=1 VLLM_STEPWALL=1,
drivers agents/tmp/glimmer15/phase_run.sh, one_run.sh): the step is GPU-bound. At W1 C32
44k, 189.5-191.4 ms a step: the target's verify graph 145.7-147.2 ms (77%; the CPU waits on
it), the drafter's propose phase 33.2-33.6 ms (18%), other CPU phases ~8 ms. Attribution
boot with every collective skipped (VLLM_TP_AR_NOOP=1: wrong outputs, right timing; the
all-reduces and the amax exchanges): 150.0 ms a step against 187.7 for the reference boot
with the same settings -- the collectives and the waiting they impose between the ranks
cost 37.6 ms a step (20%); by standalone timings the collective kernels are ~9 ms of it,
the rest is the faster cards waiting at each of the 208 sync points. Clocks during a bench
(pphase/clocks.jsonl, 131 samples under load): all four cards at the ~103 W cap, median
sclk 962 MHz on cards 0, 1, 3 and 731 MHz on card 2 (mean 877 against 941-988);
temperatures equal, so it is the part. An earlier note here called the per-card clock
imbalance absent; wrong for card 2.

The fine timeline's piece = the kernels from its mark to the next one, and every piece
carries a 12-15 us boundary (vllm/utils/step_timeline.py); its "q.quant" pieces are the
GEMMs that follow the quantizers. Per target layer in situ: GEMMs ~1270 us (62 ms a
step), attention ~880 (46: 13 q4 layers at 2.59 ms, 39 sliding-window at 0.28-0.34),
all-reduce + bias ~290 (15), amax exchanges + shard quantizers ~205 (11), norms and
RoPE ~430 before the norm fusion, gate/act ~120. No per-kernel tracer works on this
stack (rocprofv3 wedges the workers, torch.profiler records CPU ops only).
The drafter's ~31 ms (its graph's timeline): MLP 7.3-9.5 ms over 5 layers (W4A16 Triton
GEMMs, gate_up + down + all-reduce, 1.5-1.9 ms a layer), the rotary call 0.8 ms a layer
(4 ms: unexplained, both rotary paths are one kernel -- measure), the attention call 0.6
ms a layer (page 16: 128 tiles a window), fc 3.5 ms, candidates 3.8, combine 3.5,
ctx_kv 1.8, lm_head quant + GEMM 3.8.

Quantizer kernels: 6.6 us (qkv+gate, fused), 39 (gate_up, two-pass wpr 2), 4.6 (o_proj),
10.3 (down) standalone at M = 128; more wavefronts a row is slower. Not a lever beyond
launches. The IEEE division stays (Meta's op rounds the FP32 quotient, rint(fl32(x/s)):
a cheaper exact rounding of the true quotient moves about ten codes a million).
Sliding-window layers: AITER's 2D kernel, num_stages 1 for this shape (each program
waits on every K and V page). AITER_UA_2D_STAGES (int8-aiter select_2d_config) keeps the
outputs bit-identical at 2-4 stages and takes 280.9 -> 256.5 us at stages 3 (-9%; ~1 ms a
step), prefill chunks of these layers -8% (they are ~3% of prefill time). The FlyDSL q4
kernel itself takes 171 us at a 2048 context: ~0.17 ms is where these kernels land for
that work.

The ceiling, measured (2026-12-20): a W1 C32 44k step is 188-213 ms = target graph
146 (GEMM kernels ~62, attention ~46, of which the q4 layers 34 and the sliding-window
12; collectives and the waiting they impose ~37, shared with the drafter; norms,
quantizers, gate/act ~15) + drafter 33.5 + CPU ~8. 1000 tok/s at 2.5 tokens a step is
80 ms a step: the GEMM and attention kernels alone are 108 ms, and their floors (the
tile GEMM's 2048-cycle stage: 62 -> ~36; attention 46 -> ~30) are 66. So the target is
out of reach with this step structure under the configured cap, whatever is fused
around them. What is left to software here: the collectives' launches (~3 ms), the
drafter (its rotary call, its page-16 attention tiles, its GEMMs), the tile GEMM's
stage pipeline (up to ~1.5x on 62 ms if a stage overlapped its loads with its MFMA),
and the small composites. A card-matched rank would be worth ~25 ms more (below).

Another model's proposals, evaluated on the measurements above:
- int8 weight expansion (dequantize to int8 at load for the int8 MFMA path):
  against the contract (dtypes stay as stored), and the tile GEMM is not MFMA-bound
  (27-54% utilisation, the stage bound by its load pattern): it would double the
  weight bytes for no MFMA gain. No.
- expanded hot KV (a bf16/int8 copy of recent K/V): an int8 KV substitute is banned;
  the FlyDSL kernel's cost is occupancy and latency, not the q4 dequant (staging
  ~1.4K of ~5K wall cycles a tile), and it runs near its MFMA floor at the sustained
  clock. Not measured; low value, contract risk. No.
- shared-prefix / Hydragen attention: MFMA work is rows x keys x dims however the
  rows are grouped, so batching the 32 sequences' 128 query rows into one program
  per tile saves only the per-visit overheads (the K/V dequantized 64x per tile
  today); the q4 attention is at 1.36x its floor, so at most ~9 ms a step, and 128
  rows a program needs 64 more accumulator registers a lane: no longer two
  workgroups a CU. Not now.
- XGMI vs replicated compute (Qwen4): out of scope for glimmer15; not measured here.
- asymmetric TP from per-card clocks: the premise is real. Under the same ~103 W
  cap, card 2 sits at a median 731 MHz where cards 0, 1 and 3 sit at 962 (means 877
  against 941-988; 131 samples under load; temperatures equal), and the collectives
  with the waiting they impose cost 37.6 ms a step (20%), of which ~28 ms is the
  faster cards waiting. An earlier note here dismissed it on one sampling whose
  medians were all 962; that was wrong. But attention is split by whole heads (8 a
  rank) and every linear's shard would need a size per rank (loaders, kernels,
  collective payloads): a project, with ~25 ms a step as the bound. Not done.
- dual-column TP for MoE: Muse Glimmer 1.5 30B is dense. Not applicable.
- reusing precomputed activation group sums in the tile GEMM: measured earlier, the
  group sums' VALU work is hidden under the MFMA time. No gain.

Traps: the LDS offsets are bf16 units but S_PLANE counts floats (P and alpha once
overlapped the plane); FlyDSL's compile cache keys (nseg, qpk, mode) only -- a new
mode number for every diagnostic; `H.seg_buffers(total_q, qh, fill, nseg)` (the
nseg is the LAST argument); the epilogue's scalar store needs the row validity.
The launch reductions are in and measured neutral (GLIMMER15_EXCHANGE_ONE_COLLECTIVE_20261220:
190.4/203.1/215.6 against 192.3/203.3/213.2 ms; outputs identical, probe 8/8). A launch inside a
captured graph costs about a microsecond: launch count is not where the step goes.

The all-reduce wrapper (found with VLLM_AR_WHY, 2026-12-20): _tp_ar_fp32_mode() returns the
string "0" when VLLM_TP_AR_FP32 is unset, and "0" is truthy, so `if _arfix and dtype in (fp16,
bf16)` always holds: every 16-bit all-reduce on this branch runs the fp32 path (upcast, an
fp32 custom all-reduce, downcast: three kernels, twice the bytes) whatever the variable says;
the docstring promises Empty/"0" = off. On four ranks (agents/tmp/glimmer15/ar_direct.py) the
default path and a direct bf16 dispatch give identical outputs on seven shapes, rank 3's
partials a thousandth of the others' (the same fp32 sums in the same kernel order, one
rounding; both messages pick the same kernel on every served shape), at equal speed: the
custom all-reduce is bound by its barriers, not its bytes (132 us either way at 128x6656,
eager). So the always-on path costs about 0.5-1 ms a step here and is probably load-bearing
for the other recipes' size invariance: not changed; the user's call.

The drafter, corrected (its timeline pieces run from a mark to the next): the 784-807 us piece
is the attention call (page 16: 128 one-page tiles for a 2048 window on the 2D kernel), the
580-620 us piece is o_proj (its GEMM is 94 us standalone; the rest is the all-reduce chain),
and the rotary call is 58-62 us in a graph for both models' shapes (rope_bench.py). Its W4A16
GEMMs at M = 128, standalone (the measured tiles): qkv 251 us (10.4 TFLOP/s), o_proj 94
(18.6), gate_up 913 (17 GFLOP, 18.6 TFLOP/s) -- bf16 MFMA at half the int8 rate: the 1.5-1.9
ms MLP piece is arithmetic under the W4A16 contract, not a slow path.

Left, in order of size: card 2's pace (~25 ms a step; every shard would need a size a rank),
the tile GEMM's stage pipeline (62 ms at 3000-3570 cycles a stage against a 2048 floor), the
drafter's attention tiles (page 16 -> 32: ~1.5 ms), the q4 attention's remaining 1.36x, the
composites (norm + residual add + norm, the sigmoid-gate product into o_proj's quantizer
passes, RoPE into the QK-norm kernels: ~5 ms together).

## Prefill (2026-12-21)

The ask: make prefill faster, starting with the q4 attention; measured, not argued from limits.

Landed: a FlyDSL prefill kernel for the 13 global layers' q4 cache
(int8-aiter `gfx908_q4_gs32_prefill.py`; dispatched by `unified_attention_q4_gs32` for
max_seqlen_q > 64, `VLLM_Q4_PREFILL_FLYDSL=0` keeps Triton; rows GLIMMER15_Q4_PREFILL_FLYDSL,
GLIMMER15_AR_BF16_2STAGE, GLIMMER15_AR_OWN_DTYPE_CORRECTION, GLIMMER15_PREFILL_ANATOMY in
the ledger). One 2048-token chunk a
layer-call on an idle card: 27.6 -> 16.4 ms at 40k (1.69x), 14.5 -> 8.65 at 21.7k, 6.45 -> 4.01
at 10k. Served (TP4, plain script, probe 8/8 identical to the fused-norm boot, |d| 0.000000):
prefill of one request 1800/1706/1551 -> 1808/1729/1623 tok/s at 10k/21.7k/40k. Numerics: the
Triton kernel's arithmetic with the fp32 scores and row sums added in another order -- against
Triton at most two BF16 units (direct path 99.2-100% bit-equal), against an fp64 oracle the same
maximum error as Triton's. The kernel's phases at 40k are additive (staging 4.4, softmax 3.7,
Q.K^T 5.0, P.V 3.0 ms of 15.3): one wavefront a SIMD (162 registers a lane), so no wavefront's
MFMAs run under another's VALU work; the MFMA phases alone are at the measured raw BF16 rate.

The instrument that works for prefill: `VLLM_PREFILL_TIMELINE=1` (a HIP event at every mark of
the eager forward; outside a graph events read back on this stack). `agents/tmp/glimmer15/
prefill_timeline_run.sh` boots it and `prefill_timeline_summary.py <file> <forward idx>` prints a
forward. A 2048-token chunk at 36k, per rank, in GPU ms (`q.quant` sections are the tile GEMMs
that follow them; the section after a row-parallel GEMM's mark is its all-reduce):

| | ranks 0, 1, 3 | rank 2 (the pace) |
| --- | --- | --- |
| tile GEMMs (gate_up 277, down 125, qkv 70, o_proj 29) | 501 | 610 |
| all-reduces after o_proj and down_proj (fp32 path) | 261 | 196 |
| attention (13 q4 + 39 sliding-window layers) | 189 | 212 |
| amax-exchange collectives: waiting for the slowest rank | 140 | 2 |
| sampler + drafter after lm_head | 60 | 60 |
| norms, residual adds, SiLU, quantizers | 110 | 110 |
| whole forward | 1261 | 1261 |

Host wall is 104 ms of the 1261: the forward is GPU-bound, not launch-bound. The same GEMMs take
22% longer on card 2 (731 MHz against 962 at the same power); the other three ranks wait for it
at the collectives. If card 2 kept the others' clock a chunk would be about 17% shorter -- the
user's hardware decision, not a kernel's.

Measured bounds (so nobody re-derives them): the tile GEMMs at M = 2048 deliver 45-49 TOPS at
47-54% of the MFMA rate with the clock at 687-737 MHz under the 105 W cap (power-bound: a more
efficient kernel trades MFMA duty for clock); between peers over XGMI a GPU reads 17.5-18.6 GB/s
from one link (26 MiB in 1.42 ms; 78 MiB over three in 1.49) and writes 16.3 (78 MiB in 1.60),
at 16 B a lane and 36 x 512 threads (`agents/tmp/glimmer15/ar_fabric/`); more concurrency is
slower (120 x 1024 with four reads a lane: 14 GB/s a link); the custom all-reduce's 2-stage moves
13 MiB a link for 26 MiB of BF16 and 26 for 52 of fp32: 0.80 ms and 1.57 ms in a graph, both at
that rate; RCCL takes 3.5-5.2 ms at 32 channels; the raw BF16 MFMA rate is 205-215 GMAC/s/CU
against int8's 507.

Second landed: the prefill all-reduce in its own dtype (row GLIMMER15_AR_BF16_2STAGE). A chunk's
two all-reduces a layer (2048 x 6656 BF16, 26 MiB) took the fork's fp32 path (upcast, 52 MiB
fp32 2-stage, downcast: 1.75-1.88 ms a call in a graph); the 2-stage kernel upcasts every
operand and sums in fp32 itself, so `VLLM_TP_AR_OWN_DTYPE_MIN_BYTES=8388608` (the serve script's
default; read in the op `torch.ops.vllm.all_reduce`) sends it the BF16 message: 0.86 ms with the
copy into the uncached shared buffer, bit for bit the fp32 path's output (three shapes, same-scale,
wide-range and spread-exponent partials). Served: prefill of one request 1808/1729/1623 ->
1986/1898/1776 tok/s at 10k/21.7k/40k, W2's cold TTFT 10.1/10.8/11.3 -> 9.1/9.8/10.2 s, probe
8/8 identical (|d| 0.000000), W1 and decode within their spread (messages under 8 MiB keep the
fp32 path; the verify batch is 1.7 MiB).

Tried and not kept (all against the committed kernel, interleaved where it mattered):
- one-stage (3.4 ms), 16-36 blocks and 256-512 threads (under 6%), a reduce-then-push and
  4-elements-a-thread 2-stage HIP kernels (3.3 and 4.7 ms): none beat the 2-stage. The HIP ones
  read four consecutive 16-B elements a lane, a 64-B stride across the wavefront, which this
  path serves at about half the rate of 16 B a lane (1.95 against 0.93 ms for the same work).
- the attention kernel with two row groups a wavefront (214 VGPR + 68 AGPR, 16.6 ms), a K
  double buffer (23.4), three blocks a CU through a 21.6 KB LDS footprint (18.8), odd blocks
  started late with s_sleep to de-phase a CU's wavefronts (no change), the scores issued one
  tile ahead so their MFMAs run under the softmax (19.5 against 15.5).
- `qkv` at 288 tiles runs 2.4 waves; a split of 2 would make it 96% of 5 waves against 80% of
  3 but its partials cost more than that saves (~0.5% of a chunk).

Traps (each cost a debugging round):
- a kernel argument is copied by value: an array of peer pointers must live in device memory
  (`hipMemcpy` of the array) or the kernel dereferences a host address.
- IPC-shared buffers and flags must be uncached (`hipExtMallocWithFlags(...,
  hipDeviceMallocUncached)`, as vLLM allocates them): a peer's flag store never reaches a
  spinning reader of a cached allocation.
- `<<<>>>` launches on the default stream in HIP; capturing on another stream needs
  `hipLaunchKernelGGL(..., stream)` -- an "empty" graph then times at 0.5 us and looks fast.
- the LDS struct is sized by the same flag as the loop: a double-buffered loop over a struct
  sized for one buffer writes past it and reads garbage, deterministically.
- `pkill -f` on a pattern that occurs in the calling shell's own command line kills the caller.
- Interleaved timing is not optional on this card: the same kernel read 15.3 ms and 19.5 ms in
  two processes an hour apart; compare variants within one warmed process
  (`flydsl_q4_prefill_vs.py`).
- `g._all_reduce_dispatch(x)` is `torch.ops.vllm.all_reduce` under `use_custom_op_call` (set on
  ROCm), and the op applies the fp32 path itself: a bf16 tensor timed through it measures the
  fp32 path, and a switch placed in `GroupCoordinator.all_reduce` never runs in serving. Time
  `ca_comm.all_reduce(x, registered=False)` for the kernel's own path; put switches in the op.
  The GLIMMER15_AR_OWN_DTYPE_20261221 row compared that path with itself.
- All-zero data crosses XGMI about 1.8x faster than any other pattern: a fabric harness whose
  output fed back into its input read 0.50 ms a call once its sums had wrapped to zero. Give a
  timing kernel an input nothing overwrites, and random data.
- The served prefill figures of one unchanged tree spread about 3% boot to boot (1808/1729/1623,
  1801/1722/1619, 1750/1680/1562): an A/B inside that is noise; want two boots a side, or the
  timeline's sections.

After the all-reduce change, the same chunk at 36k with the tool as it is now (from the model's
`start` mark, armed by `VLLM_PREFILL_TIMELINE_ARM_FILE` so the server's start-up forwards do not
spend the reports), before -> after, GPU ms:

| | ranks 0, 1, 3 | rank 2 (the pace) |
| --- | --- | --- |
| whole forward | 1324 -> 1212 | 1324 -> 1212 |
| tile GEMMs (gate_up 274, down 136, qkv 76, o_proj 30) | 502-522 -> 505-516 | 640 -> 633 |
| all-reduces after o_proj and down_proj | 236-251 -> 140-152 | 196 -> 94 |
| attention (13 q4 + 39 sliding-window layers) | 242-249 -> 242-248 | 278 -> 277 |
| amax-exchange collectives: waiting for rank 2 | 161-174 -> 151-159 | 34 -> 35 |
| sampler + drafter after lm_head | 63.5 -> 61.6 | 63.5 -> 61.7 |
| norms, residual adds, SiLU, quantizers | 92 | 112 |

The all-reduce sections fell by 95-102 ms on every rank; everything else is as it was (row
GLIMMER15_PREFILL_ANATOMY_AFTER_AR_20261221). On rank 2 a chunk is now 52% GEMMs, 23% attention,
8% all-reduce, 9% norms and quantizers, 5% sampler and drafter, 3% amax exchanges.

The bare MFMA rate at the cap (`agents/tmp/glimmer15/mfma_ceiling/`, four cards, 8 s sustained):
an int8 32x32x8 loop with two chains a wavefront 52-55 TMAC/s (105-109 TOPS) at 962 MHz and
92-111 W; a BF16 16x16x8 loop with four chains 58-60 TMAC/s (116-118 TOPS) at 1.1-1.2 GHz. The
tile GEMM delivers 43-49 TOPS at 687-737 MHz: under half the bare loop's int8 rate at the same
power, its clock held down by the data pipeline's energy (the report's ablations: the ~1,500
cycles a stage outside the k-steps; its next lever is a taller M tile, which only prefill can use).

Tried after that, and not kept:
- a FlyDSL prefill kernel for the 39 sliding-window layers' BF16 cache (the q4 kernel's structure
  with copies for dequantization; bit-equal to the aiter Triton kernel on 99.9-100% of outputs,
  the rest one to two BF16 units): 1.04 ms a layer-call against the Triton kernel's 0.97 (two row
  groups: 1.19). The Triton kernel has no dequantization to remove, the copies move 16 KB a tile
  against the q4 cache's 4.5, and with one wavefront a SIMD the Q.K^T chains are latency-bound.
  The same kernel without a window at 40k: 20.5 ms against the q4 kernel's 15.3, so a BF16
  pre-pass would not serve the q4 layers either.
- four variants of the q4 kernel: Q.K^T's chains round-robin (16.6 against 15.7 ms), P.V's
  round-robin (16.6), the K operands pinned before the first MFMA (18.3), Q.K^T as two half-chains
  summed (16.0). The ISA shows the compiler already interleaves the independent chains; the
  phases stay additive because each phase boundary waits for the outstanding vector work.

Three more landed (all bit for bit the eager steps, probes 8/8 identical):

- The row-shard quantizer's pass 2 (rows GLIMMER15_QUANT_PASS2_LDS): before down_proj and o_proj
  it added every piece's codes into the row's group sum with a global atomic, all 64 lanes into one
  address (166 GB/s; 282 us for [2048 x 4992]). One wavefront a row, the sums now accumulate in LDS
  and store once: 69 us; pass 1 no longer zeroes the buffer (68 -> 27 us). The quantizer's sections
  of a chunk: 44 -> 20 ms on rank 2. Served +0.7% at every length, inside the spread.
- The Neox RoPE in one Triton kernel (rows GLIMMER15_ROPE_ONE_KERNEL; rotary_embedding/
  bf16_native_chain.py): this fork's rotary_embedding CustomOp is disabled, so RoPE ran
  forward_native, twelve kernels a call, 280 us a layer-call. The chain in one kernel: 58 us eager;
  a.qknorm 15.6 -> 4.7 ms a chunk. Decode keeps the chain (not applied while compiling or capturing).
- A decoder layer's boundary (post-attention norm, the residual add, the pre-MLP norm; the
  post-feedforward norm, the add, the next layer's input norm) as one kernel that keeps the row in
  registers (`rms_norm_add_norm`, kernels/rms_norm.hip; row GLIMMER15_BOUNDARY_SILU_ONE_KERNEL):
  at 2048 rows it is 0.96x the three kernels standalone (the eager chain is L2-assisted back to
  back), so in serving the four norm sections gain little (50 -> 46 ms a chunk at one clock); at
  128 rows 1.56x (decode's eager steps). `silu_mul` reads eight elements a thread where F is a
  multiple of 8: 93.5 -> 70.3 us on [2048 x 9984] (657 -> 872 GB/s).
- The boot with all four (quantizer pass 2, RoPE, boundary, silu_mul; tag small4): probe 8/8
  identical; prefill of one request 1986/1898/1776 -> 2069/1971/1822 tok/s at 10k/21.7k/40k
  (+4.2/+3.9/+2.6% against the all-reduce boot); W2's cold TTFT 9.1/9.8/10.2 -> 8.8/9.3/9.7 s.

The trap that cost four boots (and had me chasing a corrupt JIT build for two of them): the first
version of the boundary's fallback (the env switch off, rows under 8, or the kernel not applicable)
dropped the pre-MLP norm, and every boot with it served garbage from the first token -- while 220
unit tests passed, each kernel bit for bit in isolation.
tests/models/test_muse_glimmer_boundary.py now runs the layer's control flow against the eager steps
with mock submodules (the kernel inapplicable) and with the real kernel, and fails without the fix.
Rule: a change that can fall back needs the fallback tested as a path, not only the fast path.

Left for prefill, in order of size: card 2's clock (user's: its GEMMs take 25% longer than the
other ranks' at the same power, and the other three ranks wait 150 ms a chunk for it); the tile
GEMM with a 256-row block (not started; the k-steps are lean -- the nibbles feed the MFMA in
place -- and a stage's ~1,500 cycles outside them are loads, stores and barriers; a 256-row
block reads 24 KB a stage for twice the MACs, under the measured 7.8 B/cycle/CU bound; a
reshape of the main loop and the group epilogue, multi-hour); the q4 kernel's staging and
softmax (53% of it, additive: ~12% of a chunk); the copy into the uncached shared buffer before
every all-reduce (0.06 ms a call: 0.5%); the sampler and drafter's 5%; the sliding-window Triton
kernel (about 0.97 ms a layer-call, ~4% of a chunk, no better kernel found).

The chunk size is the owner's decision (rows GLIMMER15_CHUNK_4096_20261221, measured, and
GLIMMER15_CHUNK_8192_20261221, rejected): 2048 was the only size ever served. At 4096 a prefill
of one request reads 2140 / 2023 / 1942 tok/s at 10k / 21.7k / 40k against 2069 / 1971 / 1822,
from attention (-13%) and the small eager sections (-14%); 8192 is slower than both. But every
long prompt's logprobs move (92-97% of positions, mean |d| 0.05-0.10 nats) and W1's acceptance
with them (-5% tokens a step), so the recipe keeps 2048; MNBT=4096 takes it.

Why the chunk size moves the numerics -- the finding to keep: a row's prefill result follows the
shape of its step through the custom all-reduce. Everything else is row-invariant between a
2048-row and a 4096-row call (agents/tmp/glimmer15/rowinv_attn.py: the quantizers, the tile GEMM's
split, the sliding-window AITER kernel, the FlyDSL q4 kernel; ar_rowinv.py on four cards: the
FP32 exchange). The BF16 2-stage all-reduce is not quite: 1-2 of 13.6 M values differ with the
message's size (its slices move). One bf16 unit a call, 104 calls and 52 layers of int8 rounding
decisions later, 92-97% of a long prompt's logprobs differ (longprobe.py / longprobe_cmp.py,
10k / 20k / 40k prompts with 32-token continuations). The same happens in the default whenever
a step's shape changes (a last short chunk, two short prompts to a step). Neither rounding is
the better one.

Reading the timeline, learned the hard way today: the collective sections (q.amax, q.gemm
6656x1024, q.gemm 6656x4992) on the ranks that are ahead are time spent WAITING for the
pace-setter -- 2-3 ms a call -- not work. The exchange itself is 46 us a call at 2048 rows and
103 us at 4096 on the pace-setter: no lever there. Take work sections from the rank with the
smallest collective time in that forward, and do not read the file's line order as rank order:
the pace-setter was card 0 in one boot and card 3 in the next. The 28 s "forward 1" is the
start-up's lm-head JIT and is never a request's.

Measured and closed (row GLIMMER15_GATE_IN_QUANTIZER_20261221): the attention's output gate inside the
o_proj quantizer, bit for bit, is seven times slower than the eager pair -- the passes run one
wavefront a row and expose the sigmoid's latency (70 -> 497 us at [2048 x 1024] against 112 for the
eager path); even at silu_mul's rate it is 0.1% of a chunk.


## Decode at C1, C2, C4 (2026-12-21 evening; goal set after the prefill campaign)

Baseline (NS=3, greedy, short prompts, engine step = bench_served's ms/step x C): C1 46.3 ms
(85 tok/s a stream), C2 55.8 (71 a stream), C4 62.0 (64 a stream). Landed bit for bit (row
GLIMMER15_DECODE_C1_C4_ONE_KERNEL_ROPE_20261221): 44.7 / 51.8 / 57.6 ms (88 / 76 / 69).

The step is GPU-bound on every rank alike: the worker's CPU phases are 4.3 ms of a 46 ms
period (VLLM_STEPPHASE with VLLM_STEPWALL), the device step 43.3 ms with a forced sync
(VLLM_STEPGPU). The four ranks finish each section together (within 3%: the big GEMM reads
98 / 95 / 96 / 98 us on ranks 0-3), so at C1-C4 there is no rank to take work from; the
prefill chunk is where the slow card sets the pace (its tile GEMMs run ~25% longer; the
others wait at every all-reduce). DESIGN RULE from the user: where one card is the
bottleneck, give it a smaller share and the others a larger one, and never cite the card
or the power spec as a limitation. For prefill that is an uneven MLP shard: heads must
split 8/8/8/8 for the kernels, so the attention projections stay even and gate_up / down
take uneven column / row shards; equal finish times with card 2 at 1.25x give it ~19% less
MLP weight and the others ~6% more, about -8% of a chunk (it costs the other three ranks
+0.3 ms of reading a decode step). Not built: vLLM's loaders and the collective assume
equal shards end to end.

What a C1 step is (43 ms): the target's captured forward ~28 ms, the drafter + lm_head
graph ~8.5 ms, the rest sampling and sync. Inside the forward (standalone, one card,
graph-timed):

- The weight-streaming GEMM (M <= 64) reads its weights at 219-313 GB/s where a copy of
  the same bytes in the same graph reads 490-1000 (stream_gemm_bench.py): six linears a
  layer ~10 ms of the forward, the lm_head (168 MB, read once a step for the target's and
  the draft's logits) 0.97 ms at 173 GB/s. The kernel's structure: a block owns 64 columns
  and walks K serially (52 half-block iterations a wavefront at K = 6656), gate_up has 624
  wavefronts for 480 SIMD slots, and each iteration is ~211 instructions for 8 MFMAs (69
  scalar, 55 VALU, 24 accumulator reads/writes for the FP32 group term; ISA in
  agents/tmp/glimmer15/isa_stream). Two calls on two streams finish in 1.7x one's time
  (328 -> 387 GB/s): parallelism helps, sub-linearly. The per-group dots and asum are exact
  int32, so K can be split any way and only the FP32 group chain (Meta's order, and the
  split-K partials for the narrow layers) must stay: a kernel with exact int32 per-group
  dots in parallel and the chain in order would be memory-bound, ~-6 ms a step. NEXT.
- The drafter's W4A16 linears (aiter Triton gemm_w4_zpf16, ~250 MB of int4 over five
  layers) run at ~100 GB/s: 2.5 ms a step (d.mlp 497 us a layer). The target verifies, so
  the drafter's rounding is free to change: a faster small-M kernel is -1.9 ms. W4A16 stays
  (the contract).
- Below 8 rows (C1 at NS=3) every norm is the eager chain and the boundary the eager steps:
  ATen gives such rows 128 threads, row_lanes knows only 32 and 64. The exact extension:
  the same per-thread accumulation, one cross-warp add of lane l with lane l + 64, then the
  64-lane shuffle tree (Reduce.cuh block_x_reduce); ~-3 ms at C1. NEXT.
- The all-reduce of a decode message is the fp32 path (upcast, kernel, downcast); the BF16
  kernel is the fp32 path's bits (the prefill row) and would drop two kernels a call.
- NS is not a lever at C1-C4 under the recipe's sampling: the step grows 46 -> 54 -> 60 ms
  at C1 for NS 3 / 7 / 15 (tokens a step 2.5 -> 2.9 -> ~3.1 under sampling; greedy   4 -> 8 -> 16).
  RULE from the user: one NS for every concurrency, chosen at C8 alone (no NS by batch
  size; vLLM's dynamic schedule stays unused). The C1 / C2 / C4 work runs at that NS.
  Measured at C8 (row GLIMMER15_NS_AT_C8_20261221): real text under the recipe's sampling,
  per stream: W1 36.8 / 29.1 / 21.2 tok/s at NS 3 / 7 / 15, W2 31.7 / 38.3 / 35.8. The
  owner then asked for the prompt sizes that occur (20k-200k) and for NS 4 / 5 / 6 too:
  22k / 110k / 198k, served: NS=3 31 / 24 / 17, NS=7 20 / 16 / 11, the others between or
  below. DECISION (the owner's): NS=7 for everything, for the workloads that take a longer
  draft; the launcher's default moved 3 -> 7. (decode_w8_run.sh runs W1 / W2 at C8;
  decode_ab_run.sh takes CS=, PS=, ALL_GREEDY=1; decode_long_ns_run.sh <tag> NS=<n> the
  long contexts at C8; decode_long_table.py.) All C1 / C2 / C4 work from here runs at
  NS=7: 8 / 16 / 32 rows a step (C4 takes the streaming GEMM's two-row-tile path, C8 the
  four-row-tile one), so the under-8-row norm case is gone and the GEMM's MT=2 and MT=4
  paths are in scope.

Measuring decode: bench_served.py reports ms PER DRAFT (x C for an engine step) and its
tokens_per_step counts accepted drafts (not the bonus token); ab_run.sh's summary line and
ledger_ab.py print two different "tokens per step" (3.32 against 3.52 for the same W2 run:
I compared them across boots and chased a numerics change that was not there). Under the
recipe's sampling a bench row's acceptance can move with step timing (which steps carry
drafts) while greedy is identical: judge numerics with greedy probes (decode_probe.py,
decode_boot_probe.sh base|new, decode_probe_cmp.py). The piecewise decode timeline
(decode_tl_run.sh) costs ~20 us a piece and far more after a collective: rank sections
against standalone graph-timed microbenchmarks, not against it.

NS=7 baseline on commit 3bf9fd53fc's tree (row GLIMMER15_NS7_DEFAULT_20261221; the launcher's
default is 7 now): greedy engine steps 49.7 / 54.8 / 68.8 ms at C1 / C2 / C4 over short
prompts; on the excerpt at 22k / 110k / 198k: C1 58.7 / 67.7 / 77.7, C2 68.6 / 109.6 / 109.8,
C4 100.8 / 134.4 / 177.2 ms; sampled at 110k C1 70.7 ms (34.5 tok/s a stream), C4 148.8.
W1 at C32 under the recipe's sampling: decode 404-441 -> 271-303 tok/s, a request p50
22-24 -> 32-36 s; W2 340-366 -> 456-489 tok/s. The prefill-only readings of that boot
(1883 / 1791 / 1666) are the day's lowest: a direct NS=7 / NS=3 prefill-only A/B is needed
before attributing them (the prefill path does not read NS; draft_slots shave a few tokens
off each chunk).

The user's workload, stated 2026-12-21: prompts of 20k-200k tokens, and mixed prefill +
decode more common than either alone. So C1-C4 work is judged on long contexts and on
mixed runs, not on W2 / 2k prompts. Measured at NS=3 (the NS=7 numbers are above):

- Decode at long context (decode_long_bench.py <port> <C> <reps 1|5|9> <G> [greedy|served];
  the excerpt repeated, about 22k / 110k / 198k tokens): C1 55.6 / 57.2 / 62.9 ms a step
  (63 / 46 / 56 tok/s a stream), C2 60.6 / 74.0 / 89.4, C4 73.6 / 96.4 / 115.2.
- Where the growth goes: the 13 global q4 layers scan the whole context every step at
  12-66 GB/s (attn_split_bench.py: 64 segments as served -- C1 88 / 371 / 653 us a
  layer-call at 22k / 110k / 198k; 256 segments only -22% at C1 and nothing at C4), and the
  39 sliding layers cost a flat 174 us a layer-call (6.8 ms a step) at any context >= 2048:
  AITER's 2D kernel, one program a sequence over 32-token pages (attn_long_bench.py).
  Three kernels -- Triton, the FlyDSL prefill (52 GB/s at 40k) and the FlyDSL decode --
  all plateau near 50 GB/s on these reads while a copy of the same card reads 500+:
  kv_read_bench.py (a pure read at the kernels' pattern, identity against random pages) is
  written to tell the memory system from the kernels before any rewrite.
- The fork's Triton unified kernel has a 3D split-KV path (the int8 recipe's decoders went
  16.5 -> 2 ms a call with it at 20k); sw_decode_bench.py compares it with AITER's 2D kernel
  on the window layers' values and time.
- Mixed prefill + decode: VLLM_GFX908_MIXED_PREFILL_TOKENS / _INTERVAL bound the prefill
  chunk while decoders run and give them pure-decode steps between (built for the Qwen
  recipes: MIXED_LOAD_FINAL_20261010, decoders 4-5 -> 25 tok/s during injected prefills,
  the prefills' TTFT about doubled). Not set for glimmer15. mixed_run.sh <tag> [VAR=...]
  with mixed_bench.py measures it (the bench wants distinct cold texts a case and a guard
  for streams without gaps: fixing).
- The streaming GEMM's steady iteration (isa_one_step.py): 183 instructions for 8 MFMAs --
  38 essential, the rest predication (31), 64-bit address arithmetic (31), moves (18). At
  the throttled clock with 1.3 wavefronts a SIMD those ARE the 2.3 us iteration; so the
  lever is an instruction diet of the same arithmetic (agents/tmp/glimmer15/proto/
  w4a8_stream_lean.hip: unconditional loads through clamped rows and columns, pointers that
  advance by constants; lean_test.py is the 336-case harness). The exact-split prototype
  (streamx) was bit for bit but slower: 120 -> 138 us on gate_up, its dots through memory.

- The window layers' decode scan: DONE (row GLIMMER15_SW_DECODE_SPLIT_20261221; the launcher exports
  VLLM_SW_DECODE_3D=1 VLLM_UA_3D_SPLIT_WINDOW=1). The fork's Triton unified kernel on its 3D path,
  the segments partitioning the window (compute_tile_loop_bounds; the kernel's early return and the
  reduce's segment count follow): 174 -> 19 us a layer-call at C1, 179 -> 33 at C4, 6.8 -> 0.7 ms a
  step; C1's engine step -7 to -8 ms at every context. Against FP32 1.1 bf16 units of |out| max where
  the un-split kernel's own is 0.7-1.1; 128 greedy tokens identical on 38 requests (max |d| 0.52).
  The first version dropped the lone last token's own tile for an odd query length at a context where
  the sequence arithmetic retires the last segment -- tests/v1/attention/
  test_triton_unified_window_split.py pins it. Lesson: judge a reordered kernel against an FP32
  reference in units of the OUTPUT's scale, not by raw bit distance (denormal-range bits are hundreds
  of "units" for nothing), and write the reference's window per QUERY, not per block.
- Mixed prefill + decode, first numbers (the sw3d boot, NS=7): a cold 183k prefill takes 177 s and
  the decoding streams get one step a chunk: inter-token 82 -> 1533 ms at C4 (12.3 -> 0.7 tok/s a
  stream), 66 -> 1616 ms at C1. The launcher's mixed prefill policy (VLLM_GFX908_MIXED_PREFILL_TOKENS
  / _INTERVAL: a bounded prefill chunk every N steps, pure decode steps between) is unset for
  glimmer15. mixed_run.sh <tag> [VAR=...] runs three cases (C4 at 22k with a cold 183k, C1 at 110k
  with a cold 183k, C4 at 22k with a cold 37k; distinct cold texts); mixed_table.py prints them.
- The global q4 layers at long context: a pure read at the kernels' pattern is 730-870 GB/s (the
  whole 198k context in 40 us) where the decode kernel takes 653 us: kv_read_bench.py. More segments
  do not help it (256: -22% at C1, nothing at C4). q4_decode_via_prefill_bench.py times the FlyDSL
  PREFILL kernel (a 64-row block = 8 query tokens x 8 heads) with 8-256 segments against the served
  decode path: written, not run yet. If it wins, long-context decode goes through it; else a new
  decode kernel (the user's rule: FlyDSL).
- The streaming GEMM's lean loop (agents/tmp/glimmer15/proto/w4a8_stream_lean.hip, lean_test.py): bit
  for bit in 132 cases, but -5% at 8-32 rows (262 -> 249 us a layer) and -24% at 64 rows (817 ->
  622): the kernel is not issue-bound at C1-C4 row counts; its loads run at half a copy's rate.
  Parked as a small exact item (C8's 64-row path is where it pays).
- Mixed prefill + decode: DONE, the launcher's default 512 every 8 steps (row
GLIMMER15_MIXED_PREFILL_POLICY_20261221, accepted;
VLLM_GFX908_MIXED_PREFILL_TOKENS / _INTERVAL, 2048 and 1 restore bulk chunks).
Where the decoders outlast the prefill (C4 at 22k for 2000 tokens, a cold 110k
prefill at 3 s) the bulk default gives them 0.7 tok/s a stream (1409 ms between
tokens) for the prefill's 84.6 s; 512 every 8 steps 8.5 tok/s (118 ms) for
135.6 s; 1024 every 16 steps 8.9 tok/s (113 ms) for 132.0 s -- within noise of
512 / 8 there, and clearly worse where the decoders finish inside the prefill
(180.3 against 163.0 s; 7.6 against 10.1 tok/s), so 512 / 8. 512 every step is
worse than no policy (2.1 tok/s, 199 s); 256 every 8 ties 512 / 8 on the
decoders and loses 11% on the prefill. mixed_run.sh, mixed_long_run.sh,
mixed_table.py.
- Measuring decode, learned 2026-12-22 (the q4 decode route's A/B): decode_long_bench's
  engine_step_ms is window / steps, and at C2 / C4 the streams finish at different times, so it
  blends batch sizes and moves with the text a run generates. decode_long_steps.py times the step's
  period while every stream is alive (a stream gets one chunk a step: its arrivals mark the steps).
  Under the 105 W cap a boot's step rises 3-7 ms after ten minutes of load (C1
  on short prompts 49.0 -> 52.0 ms), and a step's period follows the text a run
  generates: the drafter's work grows with the accepted block (4.8 against 3.8
  drafts a step is about +5 ms at C1), so compare arms at the same generated
  text or by the kernels' own times; arms run point by point in one sequence
  after the same idle gap, the clocks sampled (clock_sample.py).
  point by point in one sequence after the same idle gap, with the clocks sampled (clock_sample.py).
  Greedy continuations part within a few tokens on a 22k+ context between any two kernels of equal
  rounding: judge numerics by long probes (decode_long_probe.py, decode_long_probe_cmp.py) and a
  float64 oracle per call (q4_decode_oracle.py), and calibrate against the unchanged code's own
  run-to-run agreement, never by whether two runs' texts agree.
- The global q4 layers' decode at long context: DONE, the launcher's default
(row GLIMMER15_Q4_DECODE_PREFILL_DEFAULT_20261222; the launcher exports
VLLM_Q4_DECODE_PREFILL=1 on VLLM_Q4_ATTN_FLYDSL=1, 0 keeps the decode kernel):
a decode-shaped batch of up to 256 query rows takes the FlyDSL PREFILL kernel
with a FIXED 128 K/V segments at every batch size (a captured graph bakes one
launch a batch size, so the count cannot follow the context; it does not
follow the batch either, as the decode kernel's 64 splits never did: a
sequence gives the same bits alone and among 31 others). The first form set
the count by the batch's query blocks (128 / 64 / 32 / 16): faster at C8-C32
on short contexts, but a sequence's rounding would have depended on its
company -- dropped for that. The 134 MB buffer is reserved in the backend's
__init__ (reserve_decode_prefill_segments), the route in
q4_gs32_zpf16.unified_attention_q4_gs32 behind _decode_prefill_route();
tests/v1/attention/test_q4_gs32_decode_prefill.py (10). Kernels, a layer-call:
at 198k C1 1057 -> 650 us, C4 3386 -> 2055, C32 26163 -> 16295; cold L2 at 22k
C1 209 -> 128, C4 534 -> 385; below ~4k tokens it costs (300 tokens: C1 20 ->
32, C4 32 -> 97, C32 305 -> 831), at most 0.2 ms a stream a step. Served
(q4fin_arm.sh: on 48.9 / 53.2 / 61.9 at best against off 49.9 / 57.7 / 66.0 at
22k / 110k / 198k for C1; C2 72.8 / 89.3 -> 61.2-66.6 / 72.1-79.8; C4 101.0 /
131.6 -> 81.5-90.3 / 101.0-108.9; C8 -5 / -14%, C32 -10% at 22k; short prompts
C1-C32 inside the boot spread). Numerics: both kernels 0.9-1.0 bf16 units from
a float64 oracle; <= 2k prompts identical to the committed kernel on 38 / 38
greedy probes (max |d| 0.58); after 22k+ prompts every continuation differs
(another rounding, mean |d| 0.07 over shared positions). CORRECTIONS of the
first row (GLIMMER15_Q4_DECODE_PREFILL_20261222, marked superseded): its 'less
stable boot to boot (18 of 24 against 24 of 24)' compared concurrent
four-stream runs whose logprobs differed from their FIRST token -- the
questions' prefill, how four arrivals get batched -- while at one stream the
route's 18 identical requests were bit-identical across boots (max |d| 0.000)
and the committed kernel's drifted up to 0.12; and its 'C1 slower on the first
decode after a cold 22k prefill' was the text (4.8 against 3.8 drafts a step;
on the boot where the route made the same text the steps were equal, 49.6
against 49.3 ms).
- Stability, found 2026-12-22 while chasing the above: decode is deterministic
for BOTH kernels -- on the same K/V the same cached long prompt decodes bit
for bit twice (max |d| 0.000 at 22k / 110k / 198k, seven boots; the kernels
alone: twenty repeats identical, unchanged by poisoned segment buffers, by
where the K/V blocks sit, or by NaN in the blocks a sequence does not own --
q4_route_determinism.py, q4_placement_test.py, win_placement_test.py; both q4
kernels and the window kernel read the unwritten slots of a half-filled last
page, exactly masked, NaN-fragile only). What moves a long prompt's
continuation between runs is PREFILL: the same prompt prefilled again after
/reset_prefix_cache diverges from its first serving at token 5-35 (mean |d|
0.05-0.08) with either kernel -- because the reset does not reach the CPU KV
tier: the second serving is a prefix-cache hit (hit rate 66-83% in the server
log) and only the last partial block is recomputed, 79 tokens of 21967 in a
79-token batch instead of inside a 1487-token chunk, and the model's numerics
depend on batch shape. It stands with the all-reduce forced to its fixed-order
1-stage kernel, with the q4 prefill attention on Triton, with every all-reduce
and the row-amax exchange skipped, without the drafter, and eager; with the
prompt's own logprobs requested three prefills are identical. The first
differing layer is layer 0 of the 79-token step (VLLM_DEBUG_LAYERHASH=<file
prefix> in muse_glimmer.py, eager boots; layerhash_cmp.py). NOT YET FOUND:
which kernel carries the shape dependence (the candidates left: the tile vs
streaming GEMM by M and their split-K, the window kernel's select_2d_config by
shape, the quantizer / RoPE variants by M). NEXT for stability: a per-op
shape-invariance test (the same tokens computed in a 79-row and a 1487-row
batch) over those kernels. TRAP: a 'cold' request after a cache reset is not
cold on this server.
- Shape dependence FOUND and fixed 2026-12-22 (uncommitted at this note; ledger row to write:
  GLIMMER15_PREFILL_SHAPE_INVARIANT_20261222). Five kernels gave the same rows different bits by
  the batch they sat in, each measured alone (shape_invariance_test.py,
  norm_gemm_invariance_diag.py, q4_prefill_shape_diag.py, win_prefill_kernel_diag.py,
  ar_rowinv.py): the tile GEMM's split-K by M (6 at 79-128 rows, 1 at 1487 up; 0.1-0.4 units) ->
  Meta's shape-only split_k on both GEMMs (w4a8.tile_split and VLLM_FRACTIONAL_Q4_TILE_SPLIT
  gone; a layer's linears +1.7% at 2048 rows, +4.4% at 512, +1.9% at 256, +8.2% at 128); the q4
  prefill kernel's segments by the batch's query blocks (8/4/2; 1.4 units) -> a fixed 8 at every
  batch size, all chunk sizes on the FlyDSL kernel (faster at 2048 rows: 8686 -> 8371 us at 22k);
  AITER's 2D kernel for the 39 window layers, 16-row programs under 256 query tokens and 128-row
  above (0.73 units) -> AITER_UA_2D_BLOCKM=128 (int8-aiter, uncommitted there), the launcher's
  default; mixed batches: q4 layers always, plain K/V layers behind VLLM_UA_MIXED_SPLIT=8 (the
  launcher's default) split at 8 tokens so decoders' rows keep the decode path
  (tests/v1/attention/test_rocm_q4_mixed_partitions.py); the custom all-reduce's 2-stage kernel
  rotated the rank order by slice (1-2 of 13.6M values with the message's size; 1-stage and
  2-stage differed across the 512 KB line) -> upstream's ba2d99fd4a (#57042, ranks in absolute
  order) cherry-picked; ar_rowinv.py now IDENTICAL at 2048 vs 4096, 79 vs 1487 rows, and 32
  (1-stage) vs 1487 rows. Invariant already: RMSNorm at every row count (1-7 rows eager = kernel),
  the quantizers, the FP32 amax exchange. Tests: tests/v1/attention/
  test_prefill_batch_shape_invariance.py, test_rocm_q4_mixed_partitions.py,
  tests/quantization/test_fractional_q4_w4a8.py::test_a_row_s_value_does_not_depend_on_the_batch_it_sits_in,
  tests/test_glimmer15_launcher.py::test_prefill_kernels_keep_one_shape_at_every_batch_size: 17
  of 30 fail on the base commit 8a70573391 (a worktree with the built .so symlinked), all pass
  with the fix. Ladder after the rebuild: micro PASS, battery 4/4. TRAPS: a diagnostic that
  reuses one output buffer compares a tensor with itself (the first window run said 'same'
  wrongly) -- clone every result; upstream's test for #57042 needs ray, absent from the pinned
  venv.
- Served with the five fixes (2026-12-22 evening): alone / tail / cached IDENTICAL at 22k, 110k, 198k
  (rep_inv_b0.json; before: parts at 5-35). Still differing when decoded beside other requests
  (rep_invb_b4.json: cold0 at C5 against alone at C1): a SIXTH dependence, found with an eager
  row-selected layer-hash boot (VLLM_DEBUG_LAYERHASH_ROWS=21888:21967 in muse_glimmer.py, new;
  shapeinv_lh.sh / shapeinv_lh_cmp.py): the prompt's rows identical at every layer on four ranks
  beside 32 / 24 / 8 decode rows and alone, while the continuations differed from token 1 -> the
  decode phase. Kernel-level (decode_company_diag.py): the 39 window layers' 3D split
  (VLLM_SW_DECODE_3D) took the ADAPTIVE flash-decoding count
  (_compute_flash_decoding_splits: 64 segments at C1-C2, 32 at C4-C5, 16 at C8, 8 from C16, capped
  by the batch's longest sequence): a sequence's 8 rows 1.42 BF16 units apart between a 5-sequence
  and a 1-sequence step. The q4 decode route and AITER's 2D kernel are company-independent at that
  shape. Fix: _SW_DECODE_SEGMENTS = 16 in rocm_aiter_unified_attn.py (the _sw3d call no longer
  passes max_flash_decoding_splits; the g8 int8 path keeps the adaptive picker -- another recipe).
  Cost, us a layer-call at 22k / 110k, C1/C2/C4/C8/C16/C32 (win_decode_nseg_diag.py): adaptive 22 /
  31 / 41 / 58 / 98 / 192; 16 segments 30 / 34 / 44 / 58 / 118 / 228; 32 segments 24 / 30 / 41 / 74 /
  146 / 307; 64 segments 22 / 30 / 58 / 117 / 239 / 497. Test:
  test_prefill_batch_shape_invariance.py::test_window_decode_rows_do_not_depend_on_the_batch.
  Every other op verified invariant at the mixed shapes 544 / 545 too (mixed_shape_ops_diag.py:
  six GEMMs incl. lm_head, the boundary norm, RoPE, silu_mul, the quantizer).
  With the six: within each boot identical (alone / tail / cached; beside / tails / cached), and
  across boots the 22k prompt identical (512-token chunks beside four decoders, decoded at C5 ==
  2048-token chunks alone at C1), but 110k / 198k still differed (rep_inv2b_b4 vs rep_inv2_b0, parts
  at 6). Separating boots: MNBT=512 alone DIFFERS from 2048 alone at every context (rep_inv512_b0);
  bulk 2048 beside decoders equals alone at 22k and differs at 110k / 198k (rep_invbulk_b4). An eager
  traced pair (shapeinv_lh2.sh lh2048 / lh512, VLLM_DEBUG_LAYERHASH_ROWS=21888:109759:2048:128: the
  first 128 rows of every 2048-token segment): identical to the non-eager boots (not the graphs),
  and EVERY segment first differs after layer 3 -- the first of the 13 global q4 layers; layers 0-2
  (window) agree.
- SEVENTH dependence, the one that made chunking matter (kernel level, q4_chunk_end_diag.py): the
  FlyDSL q4 prefill kernel's 8 K/V segments partition [0, seq_len) and seq_len is the CHUNK's END:
  the same 79 rows (21000..21078) came out 1.138 BF16 units apart between a chunk ending at them
  and one ending at 21504 / 22016 / 22080; the direct kernel (1 segment) and Triton are chunk-end
  invariant. A prefix-cache tail matched its cold serving only because both end at the prompt's end.
  Fix (int8-aiter gfx908_q4_gs32_prefill.py + vllm reduce_segments): the segments partition the
  range up to the query block's own end on an ABSOLUTE eight-token grid over the token positions
  (align=1 for prefill-shaped batches: the first block's rows before the chunk are padding; a decode
  step keeps align=0, its eight rows end at the sequence length, bit for bit what it was:
  decode_route_snapshot.py --check, 8 shapes); the Triton reduce gets PER_BLOCK=2 (prefill) / 1
  (decode route). Timings unchanged (2048 rows at 22k 8250 us against 8371); against Triton 1.09
  units at 2048 / 1487 rows, 1.29 at 512, 1.36 at 79, 1.56 at 9. Tests:
  test_prefill_batch_shape_invariance.py (+ chunk_ends: failed on the base code at 21504; the
  earlier batch test with unaligned starts passes with the absolute grid), 40 pass. TRAP for
  FlyDSL: a new compile-time constant must be a parameter of _attn as well as of _kernel / attn
  (free variables do not reach the traced body: NameError at trace time); scf.IfOp and arith.select
  want an i1 -- a 0/1 Int32 is an op-verify error.
  Served proof round 3 in progress: shapeinv_boot.sh inv3 0 (+ dp_inv3_* probes), inv3b 4,
  inv3512 0 MNBT=512 -- all three must agree at 22k / 110k / 198k. Then shapeinv_arm.sh inv_on1 /
  inv_on2 (= q4fin_arm.sh + the mixed bench); shapeinv_table.py fin_on1 inv_on1,inv_on2 fin_on2
  (the committed tree's boots are the off side); shapeinv_ledger.py (row
  GLIMMER15_PREFILL_SHAPE_INVARIANT_20261222; per-call numbers in shapeinv_percall_diag*.py).
  Then: int8-aiter commit + push (AITER_UA_2D_BLOCKM lever, the kernel's segments), glimmer15.md
  sections (Numerics paragraph's 'not yet isolated', the levers, the window split paragraph), push.
- Next for C1-C4 decode, in order of size: the target's weight-streaming GEMM (~10 ms of a C1 step
  at 219-313 GB/s against a copy's 490-1000: find what halves the read rate -- a pure read at the
  kernel's pattern first, as kv_read_bench.py did for K/V); the drafter's W4A16 linears (~2.5 ms at
  ~100 GB/s; the split-K Triton prototype agents/tmp/glimmer15/proto/w4a16_split_k.py with its test
  w4a16_split_k_test.py, written and not run); the lm_head (0.97 ms at 173 GB/s).
- The weight-streaming GEMM, diagnosed 2026-12-22 (the biggest C1-C4 lever: the five linears of a
  layer 236-262 us at M 4-16 = 12-13 ms of a ~49 ms step; benchmarks/kernels/mi100_w4a8_qad/
  stream_gemm_bench.py):
  - Not the memory pattern. A pure read at the kernel's exact address sequence (benchmarks/kernels/mi100_w4a8_qad/wpattern.hip: 624
    wavefronts, a lane-group's column's two 64-byte lines a 256-code block, rows wstride apart)
    reads at 731 GB/s, the same as a contiguous stream (750); more wavefronts read slower (631 at
    1248, 480 at 2496: the 105 W cap). The kernel gets 247-272 on that sequence.
  - Not occupancy. The kernel's structure rebuilt around the same loads (wpattern2.hip there) gives 312
    GB/s as served (4 wavefronts a block, a block barrier an iteration, ring 3), 368 with one
    wavefront a block and ring 4; 1248-4992 wavefronts give 248-331. More K splits on the real
    kernel: gate_up and lm_head slower (272 -> 226 at split 8; the separate reduce kernel costs
    about 10 us a split), down 73.0 -> 55.7 us at split 2 and qkv 20.1 -> 16.0 at split 8 -- Meta's
    split rule (w4a8.split_k) is part of the numerics, so those are not levers.
  - The serial chain is the limit: each half-block waits, stages, barriers, then eight MFMAs whose
    latencies are exposed at 1.3 wavefronts a SIMD (about 1.7 us a KB a wavefront).
  - THE FIX, measured in a mimic (wpattern3.hip there, batch4): four half-blocks (4 KB) an iteration, one
    wavefront a block, a four-deep weight ring, one barrier, then 32 MFMAs from two independent
    groups: 583 GB/s (57 us for gate_up's 33.2 MB; no scratch, 56 VGPR) against 122-134 us served.
    An iteration outlasts the memory latency, so ring 4 suffices. Eight half-blocks an iteration
    spilled as written (49 VGPR, scratch traffic: 233 GB/s) -- unresolved whether the budget or the
    code; the ring-8 variants in that file are ill-formed (stages 4-7 loaded, never consumed).
  - Bit-exact by construction: the per-group int32 dot is exact under any grouping (the MFMA
    accumulators are summed as integers), the FP32 group chain and Meta's split order are untouched.
    TO BUILD: a restructured w4a8_stream.hip for MT 1 / 2 / 4 (one wavefront a block means each
    thread stages its own code pieces: 2 / 4 / 8 per half-block; the SO and asum loads a group
    ahead as now), the exactness harness (benchmarks/kernels/mi100_w4a8_qad, tests/quantization/
    test_fractional_q4*.py), then stream_gemm_bench.py and a served A/B; the three benches and a README are in
    benchmarks/kernels/mi100_w4a8_qad/. Expected -6 to -7 ms a
    step at C1-C4, more at C8 (M = 64 reads 55-109 GB/s today).
  - Mimic pitfalls, each cost an hour: a macro's `const int i = (I)` invoked as STEP(0, i)
    initialises a variable from itself (the new declaration shadows the loop's) -- undefined, and
    the optimizer deletes the whole kernel body (it compiles, then traps at run time); a dynamic
    ring index (`i % 3`) or a member array sends the ring to scratch; `__launch_bounds__(64)`
    targets sixteen small blocks a CU and starves registers. Check the asm (hipcc -save-temps;
    .amdhsa_next_free_vgpr, and count buffer_load/buffer_store: scratch) before trusting a timing.
- The drafter's W4A16 linears: the split-K Triton prototype is 3.5x SLOWER than aiter's
  gemm_w4_zpf16 (24-31 GB/s against 50-110; agents/tmp/glimmer15/proto/w4a16_split_k_test.py): parallelism is not what they
  lack. They cost 3.2 ms a step at M=16 (qkv 101, o_proj 31, gate_up 323, down 194 us a layer x 5);
  the fix is a weight-streaming kernel like the target's (bf16 MFMA, dequantized codes), -2.5 ms.
- The weight-streaming GEMM, BUILT 2026-12-22 as a prototype, bit for bit, NOT YET IN THE SERVED
  PATH: benchmarks/kernels/mi100_w4a8_qad/stream4/ (w4a8_stream4.hip, stream4_bindings*.cpp,
  stream4_test.py [bench]; it builds next to the committed kernel through torch cpp_extension into
  agents/tmp/glimmer15/build_stream4). 168 cases (12 served shapes incl. both nibble parities of a
  shard start and the split narrow layers, x 14 row counts) ALL IDENTICAL. Timed, five runs: a
  layer's five linears 235-241 -> 200-202 us at M=8 (-15%, about -1.9 ms a forward: C1 at NS=7) and
  240-261 -> 223-235 at M=16 (about -1.5 ms: C2). M=32 (MT=2) is slower with it (187 VGPR), so the
  launcher sends 17-64 rows to the committed kernel: C4 unchanged. What the build taught: (a) the
  rings need compile-time slots -- the body is a macro expanded for the two possible bases of a
  split's half-block sequence (a runtime index into the rings sent them to scratch: 4x slower);
  (b) the two groups of an iteration need separate accumulators (a shared set serialized them: 249
  GB/s against 304); (c) the weight lines load non-temporal (read once; they were pushing the code
  pieces out of L1: gate_up 134 -> 109 us at M=16); (d) the code pieces issued bunched after the
  first group beat issued a half-block ahead (199 against 217 us). What is left: the code pieces --
  every wavefront reads the whole activation tensor (33-66 MB through L2 for a 33 MB weight read;
  the committed kernel loads each piece once per four wavefronts); with them as constants
  (STREAM4_NOCODE=1) the five linears take 166 us (3.3 ms a forward more). Candidates: 32 columns a
  wavefront (half the wavefronts reading the codes, two MFMAs a k-step over one set of pieces), or
  code staging shared through L1. TO DO to land it: move the kernel into fractional_q4/kernels/, a
  launcher switch in w4a8.gemm_stream for mt == 1 (VLLM_FRACTIONAL_Q4_STREAM4, default on after the
  A/B), the exactness harness (benchmarks/kernels/mi100_w4a8_qad/w4a8_stream.hip, tests/quantization/
  test_fractional_q4*.py), and a served A/B on short prompts at C1 / C2 (bit-exact: timing only).
