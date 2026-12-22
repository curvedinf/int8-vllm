# Muse Glimmer 1.5 30B INT4 on 4x MI100 (`glimmer15`)

Muse Glimmer 1.5 30B in Meta's `fractional_q4` INT4 format with its INT4
DFlash-2 assistant, served on four Instinct MI100 (gfx908) with the
checkpoint's own numerics: no gfx908 INT8 lever touches it. The model keeps
its packed uint4 weights and FP16 group metadata, its per-token INT8
activation quantization, its q4 group-32 K/V cache on the 13 global-attention
layers and BF16 cache on the 39 sliding-window layers, and its packed Q4_1 /
Q8_0 vision encoder.

## Install

- Checkpoints: `~/models/Muse-Glimmer-1.5-30B-INT4` (15 GiB) and
  `~/models/Muse-Glimmer-1.5-30B-INT4-assistant` (1.7 GiB), from the
  publisher's HF repos (`meta-models/...`; `mi100-serve.sh` pins the
  revisions). Set `MODEL_DIR` / `DRAFT_MODEL_DIR` to move them.
- Serving venv: the repo's `.venv` and the `int8-aiter` checkout as a sibling
  (`PYTHONPATH` consumer).
- The target's linear layers use a small HIP extension
  (`vllm/model_executor/layers/quantization/fractional_q4/kernels/`), built
  on first use by `hipcc` into torch's extension cache (~20 s once per source
  revision; needs `ninja`, found next to the interpreter). The boot log says
  `glimmer15 target linears: gfx908 QAD W4A8 kernels active`.

## Start

```bash
scripts/serve_recipe_glimmer15.sh {start|stop|restart|status|supervise|prune}
```

Defaults: TP4 over XGMI, the DFlash-2 drafter with 3 speculative tokens,
`--max-model-len 1048576`, 32 concurrent sequences, AIS weight loading. The
API id is `muse-glimmer` on port 8020 (`PORT`), with `default` as
an alias.

Environment levers: `NS` (speculative tokens, 3 by default; `SPEC=0`
disables the drafter), `C`, `MAXLEN`, `MI100_XGMI=off` for PCIe, `TPS`,
`MI100_DEVICES`, `EAGER=1`. `NS=7` serves cold short prompts with high
acceptance best (W2: 330-354 against 274-300 tok/s); `NS=15`, the
assistant's block size, only pays off on text that is fully predictable. A first boot at a new tensor-parallel size writes the per-rank AIS
repack cache (16-25 minutes); later boots load in 2-3.5 minutes and are
serving about 6 minutes after launch. A boot that fails during its first
load leaves incomplete rank caches, which the next boot rewrites (slowly).

At TP4 the K/V pages are shared by three kinds of layer: the q4 global
layers at 128 tokens per block, the BF16 sliding-window layers at 32 and the
drafter's sliding-window layers at 16, in 20,480-byte pages (about 9.0M
tokens of cache per rank, 8.6x the 1M context).

`ROCPROF=1` launches under `rocprofv3` as the Flint recipe does; on this
checkpoint's stack the kernel trace wedges the workers at the first traced
dispatch, so it is not a working profiler here (see the report for the
instruments that do work). `VLLM_PREFILL_TIMELINE=1` records a HIP event at
every mark of an eager (prefill) forward and logs each forward's sections,
from the model's start to the next forward's, with their GPU and host times;
`VLLM_PREFILL_TIMELINE_ARM_FILE=<path>` arms the reports while the file
exists (the server's start-up runs are forwards with many marks too). Outside
a graph an event reads back on this stack, so this one works. It is a
diagnostic: a report synchronizes the forward it describes.

## Use

```bash
curl -s http://127.0.0.1:8020/v1/completions -H 'content-type: application/json' \
  -d '{"model":"muse-glimmer","prompt":"...","max_tokens":128}'
```

The server registers the Muse chat template, tool-call and reasoning parsers
(`--enable-auto-tool-choice --tool-call-parser muse --reasoning-parser muse`)
and accepts images (4 per prompt).

## Numerics

- Target linears and lm_head: Meta's `q4_zpf16_a8` inference kernels, written
  for gfx908 in `fractional_q4/kernels/`: an activation quantizer bit-equal
  to `int8_act_quant`, a weight-streaming GEMM for M <= 64 and a tile GEMM
  for M > 64, over full rows or a tensor-parallel row shard, with the exact
  INT32 dot per 256-group and FP32 group math of the reference.
- On a row shard the per-token scale is still the amax of the whole row: each
  rank's amax reaches the others through the custom all-reduce (exact; see
  `_full_row_amax`), not an RCCL all-gather, which costs a quarter of a
  decode step on this card.
- The MLP activation is Meta's eager order (`silu(gate)` rounded to BF16
  before the product with `up`).
- The checkpoint stores the canonical `low_nibble_even_col` layout; the
  linears are permuted at load into the kernel layout of Meta's
  `pack_q4_zpf16_linear` (a nibble permutation: same dtype, size, values).
- K/V: the checkpoint's q4 group-32 cache on the 13 global layers; its 39
  sliding-window layers stay BF16 with the 2048 window. The launcher's skip
  list takes bare attention kinds (`--kv-cache-dtype-skip-layers
  sliding_window`); `tests/test_glimmer15_launcher.py` pins it, because
  quoted as a JSON array it silently disables the skip.
- Drafter: W4A16 on the packed weights (BF16 operands), BF16 sliding-window
  KV cache; its conv projections stay BF16 as published.

End to end on one card, the served logprobs are identical to an independent
float64 oracle of Meta's inference arithmetic. Validation results, the
anatomy of a decode step, kernel measurements and what bounds decode and
prefill on this hardware are in
[`docs/gfx908_w4a8_gemm_report.md`](../gfx908_w4a8_gemm_report.md); A/B rows
are in `docs/recipes/surface_experiments_ledger.jsonl`.

## Performance

At TP4 under the recipe's sampling (temperature 1.0, top-p 0.95, top-k 20),
three repeats per boot, by the drafter's `NS` (2026-12-21, the tree of
commit 3bf9fd53fc):

| Workload (procedure W1-W5) | NS=7 (default) | NS=3 |
|---|---|---|
| W1 agent-steady, C32, shared 44k prefix: decode, step, request p50 | 271-303 tok/s, 0.36-0.41 s, 32-36 s | **404-441 tok/s**, 0.19-0.21 s, 22-24 s |
| W1 agent-steady, C12, shared 22k prefix: decode, step, request p50 | 233-261 tok/s, 0.16-0.18 s, 14-16 s | 240-283 tok/s, 0.12-0.13 s, 12-13 s |
| W2 agent-cold, C12, 2k prompts: decode, step, request p50 | **456-489 tok/s**, 0.15-0.16 s, 20-22 s | 340-366 tok/s, 0.12 s, 21-23 s |

Tokens a step in W1 are 2.5-2.9 at NS=3 and 3.2-3.6 at NS=7: under sampling
the per-position acceptance is `[0.76, 0.61, 0.45, 0.33, 0.25, 0.23, 0.17,
…]`, the same at every NS, so each further position adds verify rows (a
step's rows are C x (1 + NS)) for fewer tokens. TTFT is 1.4-1.7 s for W1 at
C12 and 2.4-2.9 s at C32 on the warmed shared prefix.

Single-stream prefill (raw completions, one request): 2069 tok/s at 10k
tokens, 1971 at 21.7k, 1822 at 40k at the recipe's 2048-token prefill chunks
(`MNBT`). `MNBT=4096` reads 2140 / 2023 / 1942 tok/s (attention and the
per-chunk costs halve per token; 8192 is slower), but it moves every long
prompt's logprobs (mean |d| 0.05-0.10 nats over 92-97% of positions: the
custom all-reduce rounds 1-2 values in 13.6 M differently at the larger
message, and 52 layers amplify it), so it is not the default; ledger rows
`GLIMMER15_CHUNK_4096_20261221` and `GLIMMER15_CHUNK_8192_20261221`. Without
the drafter a decode step is
37 ms for one stream and 76 ms at C32 over short contexts (422 tok/s on
predictable text). The decode step is GPU-bound; where it goes, what was
fixed (the row-amax exchange, the prefill attention launch, the
sliding-window K/V flag, the attention kernel, the joined projection, the
quantizer) and what still bounds it is in the report.

The RMSNorms keep torch's per-row reduction and do their five elementwise
ops in one kernel, bit for bit the eager chain. The attention's qkv
projection and output gate run as one GEMM, and the activation quantizer
reads a row in one burst: both give the separate launches' outputs value
for value. The row-shard quantizer (before `down_proj` and `o_proj`) sums
each row's 256-column groups in shared memory and stores them once.

The Neox rotary embedding is the PyTorch-native chain in one Triton kernel
(`rotary_embedding/bf16_native_chain.py`): the gathers, and every product
and sum rounded to BF16 in the chain's order, where the chain itself is
twelve eager kernels a call (about 280 us a layer at a prefill chunk's
shape). It takes the decoder layer's shapes in eager prefill and inside the
captured decode graphs, where the chain's twelve kernels a layer-call were
launch-bound; `VLLM_ROPE_BF16_CHAIN=0` keeps the chain.

A decoder layer's boundary is one kernel too: the post-attention norm, the
residual add and the pre-MLP norm; then the post-feedforward norm, the add
and the next layer's input norm, which the layer's last boundary carries for
the next layer (`rms_norm_add_norm` in `fractional_q4/kernels/rms_norm.hip`,
the row kept in registers between the two norms). From 256 rows up only, a
prefill chunk's shape: in a replayed decode graph the one kernel is the slower
of the two below that. Where the kernel does not run the eager steps do, to the
same values; `VLLM_SANDBICH_ONE_KERNEL=0` keeps them everywhere. `silu_mul`
reads eight elements a thread.

The 39 sliding-window layers' attention at a decode step (up to 8 query
tokens a sequence) runs the fork's Triton unified kernel on its 3D split-KV
path with the window split over a fixed 16 K/V segments at every batch size
and context (`VLLM_SW_DECODE_3D=1`, `VLLM_UA_3D_SPLIT_WINDOW=1`). AITER's 2D kernel gives a sequence's
2048-token window one program, 174 µs a layer-call at any context; the split
takes 19–33 µs, and an engine step is 6–8 ms shorter from 2k up (at NS=7,
C1: 58.7 / 67.7 / 77.7 → 51.4 / 59.8 / 70.1 ms at 22k / 110k / 198k). It is
another summation order, within the rounding the un-split kernel carries; 128
greedy tokens are identical on 38 requests (ledger
`GLIMMER15_SW_DECODE_SPLIT_20261221`).

Decode at low concurrency (greedy, short prompts): at NS=7 an engine step is
49.7 ms at C1, 54.8 ms at C2 and 68.8 ms at C4 (ledger
`GLIMMER15_NS7_DEFAULT_20261221`); at NS=3 the same tree reads 44.7 / 51.8 /
57.6 ms. On the repository excerpt at 22k / 110k / 198k tokens the NS=7 step
is 58.7 / 67.7 / 77.7 ms at C1, 68.6 / 109.6 / 109.8 at C2 and 100.8 / 134.4 /
177.2 at C4. The step is GPU-bound (the worker's CPU phases are 4 ms of it).
The one-kernel RoPE, the eager boundary and the row-amax exchange without its
`amax` launch took the NS=3 step from 46.3 / 55.8 / 62.0 ms, bit for bit
(ledger `GLIMMER15_DECODE_C1_C4_ONE_KERNEL_ROPE_20261221`).

Mixed prefill and decode: by default a decoding stream and a cold prefill share
the cards, and the stream gets one decode step a prefill chunk. While a cold
110k prefill runs (84.6 s at the 2048-token chunks), four streams decoding at
22k run at 0.7 tok/s each (1.4 s between tokens); they run at 13.7 before and
13.4 after. The launcher's mixed-load policy gives them pure decode steps
between bounded chunks: `VLLM_GFX908_MIXED_PREFILL_TOKENS=512
VLLM_GFX908_MIXED_PREFILL_INTERVAL=8`, the default, runs the same streams at
8.5 tok/s during the prefill (118 ms between tokens; about a fifth of
their uninterrupted 41–47 tok/s a stream at C4/22k on the decode-step bench
— the 13.7 and 13.4 around the mixed bench's 3 s windows are not a steady
state) and the prefill takes 136 s instead of 85. Where the streams finish inside a long prefill the policy wins
on both sides: a 183k prefill 177 → 163 s and the streams 0.7 → 10.1 tok/s,
since the rest of the prefill then runs in bulk chunks. 1024 every 16 steps is
within noise of 512 every 8 where the streams outlast the prefill (132 against
136 s) and clearly worse where they finish inside it (180 against 163 s), and
512 every step is worse than no policy (2.1 tok/s, 199 s).
`VLLM_GFX908_MIXED_PREFILL_TOKENS=2048 VLLM_GFX908_MIXED_PREFILL_INTERVAL=1`
restores bulk chunks (ledger `GLIMMER15_MIXED_PREFILL_POLICY_20261221`).

The recipe keeps TP4. `docs/gfx908_tp_layout_report.md` measures what each
collective costs at this model's shapes and why neither a data-parallel
attention block nor another split of the weights would make the step
faster; `LAYOUT=tp4|tp2dp2|dp4|tp1` boots the alternatives.

A prefill chunk's two all-reduces a layer (2048 x 6656 BF16, 26 MiB) take
the custom all-reduce's BF16 2-stage kernel: the serve script sets
`VLLM_TP_AR_OWN_DTYPE_MIN_BYTES=8388608`, so a 16-bit message of 8 MiB and
up goes to the kernel in its own dtype instead of the fp32 path (upcast, a
52 MiB fp32 all-reduce, downcast). The kernel upcasts every operand, sums
in fp32 in the same order and rounds once, so its outputs are the fp32
path's bit for bit (same-scale, wide-range and spread-exponent partials on
three shapes); a call takes 0.87 ms against 1.88 in a graph on the four
cards, and a 40k prompt prefills 9% faster. Messages under 8 MiB, decode's
included, keep the fp32 path. `VLLM_TP_AR_OWN_DTYPE_MIN_BYTES=0` restores
the fp32 path everywhere.

Tests: `tests/quantization/test_fractional_q4.py`,
`tests/quantization/test_fractional_q4_w4a8.py`,
`tests/models/test_dflash2_fractional_q4.py`,
`tests/v1/attention/test_q4_gs32_zpf16.py`,
`tests/v1/attention/test_q4_gs32_decode_prefill.py`,
`tests/test_glimmer15_launcher.py`.

The q4 attention of the global layers is the FlyDSL kernel: the serve script
sets `VLLM_Q4_ATTN_FLYDSL=1`, which runs it on the shapes it takes and falls
back to the Triton kernel on the others. Its outputs are the Triton kernel's
bit for bit and it is faster on every shape it takes. `VLLM_Q4_ATTN_FLYDSL=0`
keeps the Triton kernel everywhere; within that kernel,
`VLLM_Q4_ATTN_KERNEL=v1` selects its first version (its outputs are the
default's or one BF16 unit away) and `VLLM_Q4_ATTN_TILE=64` a larger tile
(13-15% faster, attention outputs moved by up to 3e-3 of the largest one).

A prefill chunk over those layers (many query tokens a sequence) takes a
second FlyDSL kernel, 64 query rows a block over full MFMA tiles with the
K/V range split into segments a card has enough blocks to fill;
`VLLM_Q4_PREFILL_FLYDSL=0` keeps the Triton kernel. Its arithmetic is the
Triton kernel's (the dequantization, `S = scale * dot` with one rounding, P
rounded to BF16), with the fp32 scores and row sums added in another order:
against the Triton kernel its outputs differ by at most two BF16 units, and
against a float64 oracle it has the same maximum error as the Triton kernel.
It is 1.6x faster a layer-call at every context; a 40k prompt prefills 4.6%
faster (the attention is 12% of a chunk there, 4% at 10k).

A decode step over those layers takes the same prefill kernel
(`VLLM_Q4_DECODE_PREFILL=1`, the default; `VLLM_Q4_DECODE_PREFILL=0` keeps the
decode kernel). A batch of up to 256 query rows (32 sequences of 8 tokens) runs
it with a fixed 128 K/V segments: a captured graph bakes one launch per batch
size, so the count cannot follow the context, and it does not follow the batch
either — a sequence's attention output is the same whatever else runs beside
it, as with the decode kernel's fixed 64 splits. The decode kernel does its
Q.K^T and P.V in 16-row MFMA chains; the prefill kernel takes 37–46% less a
layer-call at 110k–198k tokens at every batch size (198k: 1057 → 650 µs at C1,
3386 → 2055 at C4, 26163 → 16295 at C32) and 25–40% at 22k with the K/V cold.
Below about 4k tokens it costs instead, most at the highest concurrency (300
tokens: C1 20 → 32 µs, C4 32 → 97, C32 305 → 831), which is at most 0.2 ms a
stream a step: on short prompts the measured steps at C1–C32 stay inside the
boot-to-boot spread. Greedy at NS=7, the engine step timed while all streams
are alive (two on-boots against the off-boots): C1 57.7–61.5 → 53.2–57.3 ms at
110k and 66.0–72.7 → 61.9–67.0 at 198k (the kernels' own difference, 3 and 5 ms
a step, is the gap between the sides' best boots; the spread is as large); C2
72.8 / 89.3 → 61.2–66.6 / 72.1–79.8; C4 101.0 / 131.6 → 81.5–90.3 /
101.0–108.9; C8 145.1 / 188.6 → 128.7–138.4 / 152.5–162.4 at 22k / 110k; C32 at
22k 355.3 → 310.9–319.0 (ledger
`GLIMMER15_Q4_DECODE_PREFILL_DEFAULT_20261222`).

Numerics: both kernels sit 0.9–1.0 BF16 units from a float64 oracle (RMS 0.2).
Prompts of 2k tokens or less decode token for token the same (38 of 38 greedy
probes at C2–C16); after 22k–198k-token prompts every greedy continuation
differs from the decode kernel's from its first tokens — another rounding of
equal distance from the oracle (mean |Δ| 0.07 nats over the shared positions).
Decode on the same K/V is bit for bit reproducible with either kernel (a cached
long prompt decoded twice: max |Δ| 0.000). A prompt's continuation is the same
whatever batch the rows were computed in (ledger
`GLIMMER15_PREFILL_SHAPE_INVARIANT_20261222`): alone in 2048-token chunks,
alone in 512-token chunks, and beside four decoding streams in 512-token mixed
chunks give the identical 128 greedy tokens and logprobs at 22k, 110k and 198k
tokens, as do cold, prefix-cache-tail and cached servings. Seven kernels used
to pick their summation shape from the batch: the tile GEMM's split (now
Meta's shape-only split), the FlyDSL q4 prefill kernel's K/V segments (now a
fixed 8 cut at each query block's own end on an absolute 8-token grid, so the
chunk's end no longer moves them), AITER's 2D window kernel program rows at
prefill (`AITER_UA_2D_BLOCKM=128`, the default), the mixed-batch routing
(`VLLM_UA_MIXED_SPLIT=8`, the default: a batch mixing decode-length queries
with longer ones is split at 8 tokens so each side keeps its kernel), the
custom all-reduce's rank order (upstream's absolute order), and the
sliding-window decode split's segment count (a fixed 16). Each cost was
measured per kernel and is small (`docs/gfx908_w4a8_gemm_report.md`; the
ledger row).

Attribution-only switches (wrong outputs, right timing; never for serving):
`VLLM_TP_AR_NOOP=1` skips every TP all-reduce and row-amax exchange, so the
difference from a normal boot is what the collectives and the waiting they
impose cost a step; `VLLM_AR_WHY=1` logs one line an all-reduce call signature
(shape, dtype, whether the custom all-reduce takes it).

Test-only switches: `VLLM_GLMIMMER_W4A8=0` (fallback GEMM),
`VLLM_FRACTIONAL_Q4_INFERENCE_ORACLE=1` (Meta's inference numerics in
float64 torch), `VLLM_FRACTIONAL_Q4_EAGER_CHAIN=1` (eager QAD numerics),
`VLLM_GLMIMMER_NO_SPLIT_K=1` (one split on both GEMMs),
`VLLM_FRACTIONAL_Q4_AMAX_ALL_GATHER=1` (the earlier row-amax exchange).
