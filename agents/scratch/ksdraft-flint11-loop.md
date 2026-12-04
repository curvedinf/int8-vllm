# ksdraft Flint 1.1: audit, decisions, throughput, improvement loop (2026-12-03)

Goal (user): correct numerics and train/serve alignment for the Flint 1.1
ksdraft, all initial decisions finished, major training bottlenecks
optimized, then an indefinite train -> analyze -> correct loop until greedy
acceptance reaches the high 2's (mean accepted drafts per step, excluding
the target token).

## Audit of the train/serve contract (every file on the path read)

Path: store (`teacher/mined.py`) -> trainer (`train/__init__.py`) -> model
(`model/draft.py`, `reuse.py`, `ks3.py`, `spine.py`, `blockconv.py`) ->
int8 tier (`model/int8_convert.py`, `kernels/linear.py`, `quant.py`,
`gemm.py`, `ks3_int8.py`, `ks3_triton.py`, `fused_train.py`) -> export
(`export.py`) -> serving (`int8-vllm/.../ksdraft/speculator.py`,
`models/ksdraft/proposer.py`) -> mining (`miner.py`, `mine_ksdraft_deep.py`).

Verified aligned (by code reading unless marked measured):
- Anchor indexing: trainer `ctx = tokens[:seq_len]`, KV stream ends at the
  anchor (`seq_len-1`), offset j targets `anchor+1+j` with teacher top-k at
  `anchor+j`, selector/LWR predecessor `anchor+j` == the serving walk
  (`prev = anchor_tok` at j=0, `first_token` replaces offset 0's output).
- KV stream geometry: training S = kv_window + seq_len - 1; serving
  S = kv_window + KSDRAFT_WINDOW - 1; both 1039 at 16. Doc-start clamp by
  repetition == serving's position-0 clamp.
- Shared code on both sides: `_forward_codes` attention, `Int8Linear`
  forward (train/eval same GEMM), `_chunk_logits` head path (`linear_topk`
  and every loss), `propose_block_tokens`.
- Borrowed tables: the deployed checkpoint keeps `embed_tokens`/`lm_head`
  in BF16 (only layer linears quantized) and the recipe serves fp16, so the
  lent tables are exactly the fp16 training copies.
- Store row alignment (measured, Inkling regress store): teacher top-1 ==
  corpus token p+1 on 72.9% of rows (96.7% in top-32), 0.5% at shift -1;
  no chunk-boundary artifacts.
- Miner/serving cache decode: byte-identical on real slots, 4/4 ranks
  (see ksdraft-target-adapters.md).

Found and fixed:
- `MinedSignals` hard-coded Inkling's KV width (1024 / 8 heads); now reads
  `kv_dim`, `n_kv_heads`, `kv_head_size`, `group` from the store meta
  (defaults = Inkling for old stores). `torch.from_file` sizes are element
  counts (the fp16 scale path had a 2x bug on the first fix).
- **KS3 trainable forward != serving kernel**: training ran the composed
  torch path, serving the fused Triton kernel; at the Flint shape they
  differed on 99.9997% of elements (rel RMS 2.0e-2, max 3.25): the composed
  path rounds coordinates to fp16 before the LUT index, truncates the
  Horner quotient to an integer and multiplies in fp16, and its pre-square
  requant scales per element (`amax(dim=-1)` over the rank axis) where the
  kernel scales per 128-chart block. Fixed by routing the trainable forward
  through `project_fused` (now also returns its fp32 coordinates for the
  VJP): bitwise equal, and 6x faster (60 -> 8.7 ms per cell).
- fp32 head gradient (`dlog @ W`): now a W8A8 GEMM on a per-token-quantized
  `dlog` against the transposed g128 head grid (cosine 0.99999, rel err
  0.5% vs fp32 on real head logits). Gated to n >= 256 rows (below that the
  grid read dominates: n=64 11 ms int8 vs 9 ms fp32). `KSDRAFT_HEAD_DX_INT8=0`
  restores fp32.

Known, accepted (documented exceptions):
- torch's Muon runs its Newton-Schulz in bf16 (reference Muon behaviour);
  the only bf16 in training.
- Fused AdamW8bit sits within 1 ulp of the eager path before requantization
  (compiler FMA contraction); the 7-bit state amplifies that to <= 1 code
  per step, which is the optimizer's own resolution (test added).
- The reuse attention is non-deterministic run to run (~5e-5 relative per
  layer on identical input; FFN and projections are deterministic) — the
  einsum/bmm reduction order. Harmless for acceptance; proposals are not
  bit-reproducible.

Export audit (export -> load_export at the Flint shape, measured with
non-degenerate weights because random-init models are near-identity):
- **Shared-vocab exports dropped `transfer_C` and the loader rebuilt it as
  zeros**, while every layer injection and the head's last-write refinement
  read it at every serving step — a real serving defect (it would have hit
  the Inkling export too). Now shipped unless exactly the unit-norm lent
  embedding (`transfer_rebuild=embedding`, rebuilt by the loader); the
  loader refuses artifacts that do neither. The fallback table is computed
  after the borrowed embedding is copied in, so it is rebuildable.
- Int8 exports keep float surfaces in fp32 (fp16 rounding moved hidden
  states ~2%); the earlier fp16 export was the first parity signal.
- Final parity: int8 codes and scales identical, deterministic components
  bit-equal, proposals agree on all 64 x 9 positions.

Open fidelity decision (mining): packs are prefilled as ONE request, so a
document's first ~kv_window positions carry KV and teacher logits computed
with the previous documents in context, and `boundaries.pt` holds only the
pack start (windows cross documents). For short on-policy conversations
(~600 tokens) that touches most rows. Decision D4 below.

## Initial decisions

- D1 trunk window: `seq_len 16 == KSDRAFT_WINDOW`. The anchor hidden depends
  only on its own token, its predecessor and the KV stream (no self-attention
  among draft tokens), so the window length is a cost/signal-density knob,
  not an alignment one. Serving may lower `KSDRAFT_WINDOW` (e.g. 2) for
  cheaper draft rounds with identical proposals — validate before use.
- D2 block head: `block_len 16` offsets; train `block_n 8` first (Inkling
  train_a recipe), extend to 16 once per-offset quality holds; serve NS=7
  (`count = min(NS, block_len - 1)`). Re-decide NS from the measured
  per-offset acceptance curve.
- D3 tables: borrowed BF16 copies, frozen (`freeze_embeddings`), exact at
  serve (verified above).
- D4 document regime: every gate workload has prompts >= 2k tokens (W2) up
  to 16-32k (W1/W3), and the acceptance gate is greedy at ~4k and ~32k, so
  the served drafter never sees the clamped short-stream regime. Training
  windows therefore lie entirely inside a document (`WindowSampler` margin =
  kv_window - 1); documents are packed into long mining requests that close
  at document starts (`build_flint11_corpus.py` writes tokens, per-document
  `boundaries.pt`, `packs.pt`); the join writes the per-document boundaries
  (`concat_stores_v2.py` offsets them); documents shorter than window +
  stream (~1.1k tokens) are dropped. The cross-document context inside a
  pack is a context-regime effect, not an alignment one: the (KV -> logits)
  pairs are self-consistent within the request that produced them.
- D5 corpus: on-policy long conversations generated by the BF16 Flint 1.1
  itself under the served chat template with the W1-style system prompt and
  tool schemas (T=1.0, top-p 0.95, top-k 20; 256-2048-token turns, 2-6
  turns), mixed with public long documents (C4, cached locally) — sizes
  and mix decided after the first iteration's held-out numbers. Public
  instruction sets (evol-codealpaca, 200-500 tokens/doc) cannot host a
  window under D4 and are not used as documents.
- D9 (implemented) offline metric: `offline_acceptance` runs the exact
  serving walk (`propose_block_tokens`, `first_token` = the teacher's argmax)
  on held-out documents (`--holdout-frac`, default 5% of documents,
  `split_documents`), reporting per-offset acceptance and
  E = sum_k prod_{j<=k} acc(j) every `--accept-every` steps to metrics.jsonl
  (`acc_k`, `e`, `e_mean`). A random-init drafter scores 0 (sanity).
- D6 objective: Inkling train_a set (trunk CE, transfer 0.5, block KL 1.0,
  block CE 0.1, selector 1.0, LWR 1.0, KL 0.2, WTV 0.5, position decay 0.8).
- D7 optimizer: split Muon + AdamW8bit (fused CUDA step), peak_lr 1.5e-4,
  muon_lr 1e-3, cosine, warmup 10, clip 1.0.
- D8 INT8-everything including the head gradient GEMM (D8 = the int8 dX).
- D9 offline metric: per-offset top-1 agreement with the teacher's argmax
  on held-out windows and the greedy expected accepted length
  E = sum_k prod_{j<=k} acc(j); the serving gate is the recipe's C12 greedy
  bench (acceptance within +-1pt doctrine) once a checkpoint is worth it.

## Training throughput at the Flint shape (B=64, seq 16, bn 8, 460.6M trainable)

Machine: 1x MI100 (gfx908), fork venv (torch 2.13 rocm7.14, Triton 3.8),
HIP graph replay for kernel timings, torch.profiler for step attribution.

| phase | before | after | cause |
| --- | ---: | ---: | --- |
| forward | 521 ms | 147 ms | KS3 composed -> fused kernel (bitwise serving numerics) |
| losses | 189 ms | 144 ms | W8A8 tile selection per shape |
| backward | 1997 ms | 634 ms | attention per-(b,h) loop -> batched score GEMM + batched STE; int8 head dX; tiles |
| optimizer | 416 ms | 248 ms | fused AdamW8bit (183 -> ~19 ms); Muon 225 ms remains |
| data | 109 ms | (prefetched) | one-batch-ahead store gather on a worker |
| **step** | **3232 ms (315 tok/s)** | **~1180 ms (~870 tok/s)** | 2.7x |

Tile sweep (bitwise identical across configs): head chunk 128x150144 K2048
4.02 -> 2.55 ms (BM128 BN128 w8 s2); adapter 66500x256 K512 0.75 -> 0.42
(BM64 BN256 w8 s2); projection 1024x2048 K2048 0.39 -> 0.22 (BM16 BN64 w4
s1); ks3 down/dup keep the default; ks3 ddown 5.59 -> 3.82 (BM128 BN128 w8
s2); ks3 up (K=22016) 4.82 -> 3.07 (BM64 BN256 w8 s2). Attention scores,
1024 launches of 128x1039 K64: 16.9 ms -> 4.26 ms batched (3D grid).

Remaining candidates (not done): KS3 backward VJP fusion (~282 ms/step, 4 x
70 ms of torch elementwise + requantizations), Muon batching over
same-shaped matrices (~225 ms), the attention softmax/value path in fp32.

Switches for A/B: `KSDRAFT_HEAD_DX_INT8=0`, `KSDRAFT_ADAM8BIT_FUSED=0`,
`KSDRAFT_PREFETCH=0`, `KSDRAFT_PACK_PER_MICRO=1`.

## Loop protocol

1. Train N steps from the current checkpoint (`ksdraft train --stage distill
   --kv-store <store> --seq-len 16 --block-n 8|16 ...`).
2. Offline eval on held-out documents: per-offset top-1 agreement, E,
   per-tap/per-layer sanity; compare with the previous iteration.
3. When E is worth serving: export (`--share-vocab --dtype int8`), boot the
   Flint recipe with `SPEC_METHOD=ksdraft KSDRAFT_DIR=<export> NS=7`, run the
   C12 greedy acceptance gate, record the ledger row.
4. Corrective decision (data, objective, shape, NS, schedule) -> step 1.

## Loop log

### Data status (2026-12-03)
- C4 web documents: `ksdraft/runs/flint11_corpus/c4_v1` — 8.0M tokens,
  3,470 documents (>= 1.2k tokens, capped 8.2k), 33 packs <= 254k tokens.
- On-policy (BF16 teacher served with `VLLM_API_KEY=recipe-local VLLM_FS_GPU=0
  MODEL_DIR=~/models/flint-v1.1-bf16 DTYPE=bfloat16 SPEC=0`; the direct-IO
  path reads the BF16 checkpoint at ~200 s/shard — 50 min — so it is off):
  `ksdraft/runs/onpolicy_flint11/shard0.jsonl`, kinds w1/w2/w3/short, exact
  served token streams (client-rendered prompt ids verified token-identical
  to the server + the server's `token_ids`). Teacher throughput at C12 is
  ~246 tok/s aggregate (~20 tok/s per stream), so the first shard is stopped
  around half of the plan (~0.5k w1, 0.35k w2, 0.1k w3, 1.3k short); the
  multi-turn phase is deferred. Flint reasons: generated turns are mostly
  `<think>` text, terminated by `<|user|>` (included in the stream).
- Mining: `agents/tmp/mine_flint11.sh` (on-policy long packed, short as
  fresh-context requests via --per-doc-requests, C4 packed; concatenated
  into `runs/flint11_signals/all_v1` with the aligned tokens.pt). BF16
  prefill sustains ~410 tok/s (the BF16 path runs generic kernels; ~10 min
  per 246k-token pack) — budget ~1.5M mined tokens per hour.
- **Two mining defects found by checking every pack's alignment** (teacher
  top-1 == corpus token p+1; pack 0 was aligned at 34.9%, packs 1-2 at
  chance): (1) `ksdraft_miner_setup` re-wrapped the attention/LM-head hooks
  on every pack, so pack N captured each 1024-row chunk N+1 times (rows
  repeated with period 1024: self-match 0.51 for pack 1, 0.67 for pack 2);
  hooks now install once per worker. (2) the engine ran with prefix caching
  on — cache hits skip recomputing a request's leading blocks, so their rows
  are never captured; now off. `join_pack` refuses a pack below
  `--min-align` 0.1. Checking only the first pack had given false confidence.
- Page-cache budget: ~45 GB available; the iteration-1 store is kept near
  10-12M tokens (~40-48 GB) so window gathers stay in RAM. The gather per
  window is a contiguous ~2 MB per file, so misses are sequential reads.
- Training launcher: `agents/tmp/train_flint11.sh <name> <gpu> <steps>`
  (one MI100 per run; four runs can share the store across the four GPUs).

### Iteration plan
1. Four parallel 10k-step runs (one per MI100, B=64, seq 16, acceptance
   proxy every 250 steps on 256 held-out windows, regime-split):
   it1_a baseline (block 8, lr 1.5e-4, muon 1e-3, anchor-frac 0.5);
   it1_b block 16 (supervise every offset the head can serve);
   it1_c lr 3e-4 / muon 2e-3; it1_d lr 6e-4 / muon 4e-3.
   Read: per-offset decay, E, short-vs-long gap, loss curves, stability at
   the higher LRs; then decide data mix / block_n / lr / schedule for
   iteration 2. Launch: `agents/tmp/train_flint11.sh <name> <gpu> 10000`. 

### Pipeline smoke (2026-12-03 11:30 UTC)
- Store `runs/flint11_signals/all_v1`: 3,078,782 tokens, 16 packs
  (on-policy long 10 / short 4 / C4 2), every pack alignment-gated (34-38%
  top-1 for chat/reasoning text, 78% for the short answers, C4 ~70%),
  13 GB; split 2,798 train docs / 147 held-out.
- 40-step train on the real store (loss 222 -> 43), export, Flint W4A8
  recipe with `SPEC_METHOD=ksdraft NS=7`: the speculator served on Flint
  for the first time; C12 greedy witness acceptance_length 1.035 (0.035
  drafts/step) vs the offline proxy's E 0.032-0.035 for the same
  checkpoint — the proxy tracks serving. bench_prod_flint.py (W1/W2) failed
  with a connection error after the witness; debug at the first real gate.
- Throughput with the fused VJP on: step ~1.25 s at B=64 (820 tok/s);
  BatchedMuon is not faster than torch's (102 vs 105 ms) and stays opt-in.

### Iteration 1 findings (12:50 UTC)
- **Int8 head gradient disabled** (`KSDRAFT_HEAD_DX_INT8` default off): on the
  150k-way softmax the per-token g128 codes of `dlog` zero every entry outside
  the target token's group, so the trunk/block gradient lost most of its
  mass; the cosine test on a near-uniform random model could not see it.
  Measured at step 249 with everything else equal: block CE 16.5 (int8 dX)
  vs 8.1 (fp32 dX), trunk CE 9.6 vs 6.7.
- Fused VJP and fused AdamW8bit exonerated at the same horizon: toggling
  either off gives 9.8/16.6 and 9.5/16.2 (= the int8-dX baseline).
- Every run's loss then rose right after the 200-step warmup peak (block CE
  8 -> 12 by step 500 even with fp32 dX; it1_d at lr 6e-4 reached 59) — the
  second factor is the LR/schedule: the Inkling recipe decayed from step 10
  over 3000 steps, the 10k-step cosine holds the peak for thousands.
  Bracket running with fp32 dX: it1_b baseline (1.5e-4/1e-3, warmup 200),
  it1_e LR/3 (5e-5/3e-4), it1_f LR/10 (1.5e-5/1e-4), it1_g Inkling-style
  (peak 1.5e-4, warmup 10, 3000-step cosine).
- Bracket result (step ~2000): baseline it1_b block CE 6.8, offset-1
  acceptance 14.1%, E 0.19 and still improving; LR/3 E 0.10, LR/10 E 0.06,
  Inkling-style schedule block CE rising to 20.6 (E 0.12). Decision: the
  baseline LR/schedule (1.5e-4 / 1e-3, warmup 200, long cosine) with the
  fp32 head gradient is the iteration-2 config; the binding constraint is
  data (3M tokens, 12% in the witness regime) -> generate more on-policy.
- The fresh Flint model starts at CE 66 (Inkling started at 7): the
  identity-block init through the borrowed tables is not a good predictor
  here (untied tables); worth a look later, not a blocker.
- Also: `--roll-every` default 300 s wrote a 6.4 GB rolling checkpoint per
  run every 5 min (plus 6.4 GB per 500 steps) through an HDD-backed bcache;
  the launcher now uses --roll-every 1800 --save-every 1000. Four
  concurrent runs step at ~2.1-2.7 s (1.25 s alone; I/O + host contention).

### Iteration 1 (launched 11:50 UTC after two data-loading fixes, four GPUs)
- Two loader defects fixed before the runs could start: (1) `MinedSignals`
  loaded the store with `torch.from_file(shared=False)`, which copies each
  file into private memory (12.6 GB per process; four runs would need 50 GB
  of 61 GB) — now `shared=True` (memory-mapped, shared through the page
  cache); (2) each run's CPU store gather used torch's 24 intra-op threads
  and four runs thrashed the host (load 23-34 on 24 cores) — the launcher
  caps `OMP_NUM_THREADS=4` (load ~10). Step ~2.1 s/step under four-way
  contention while the page cache re-warms (1.25 s alone).
it1_a baseline (block 8, lr 1.5e-4, muon 1e-3) | it1_b block 16 |
it1_c lr 3e-4 / muon 2e-3 | it1_d lr 6e-4 / muon 4e-3. 10k steps each,
anchor-frac 0.5, holdout 5%, proxy every 250 steps (256 windows).
Logs `agents/tmp/train_flint11_it1_*.log`; report with
`python agents/tmp/loop_report.py ~/ksdraft/runs/flint11_it1_{a,b,c,d}`.

### Data phase for iteration 2 (13:38-15:20 UTC)
`agents/tmp/gen_flint11.sh shard1 1200 600 5000 12 100` (BF16 teacher at
TP4): 6,800 conversations, 4.15M stream tokens in 101 min (~68/min):
5,000 short (witness regime, 1.31M tokens, 4,871 fresh-context docs),
1,200 W1-shaped, 600 W2-shaped (2.83M tokens, 12 packs). Mining
(`agents/tmp/mine_flint11_v2.sh 6`, 15:21 UTC): short2 fully (~1 min per
100k-token pack) + 6 long2 packs (~8.5 min each) -> `all_v2` = all_v1 +
new packs (~5.7M tokens, expected ~16:45 UTC).

### Iteration 2, first attempt (16:45-17:35 UTC, aborted)
20k-step cosine runs diverged at the far offsets (block CE 15 -> 30 by
step 750; it2_c@999 at-or-worse-than-uniform on every offset, trunk CE 13
on both regimes). A CPU diagnostic (agents/tmp/regime_ce.py) showed the
iteration-1 checkpoint (step 1148, never trained on the new packs) is
healthy on BOTH regimes of all_v2 (block CE 6.4-8.1 on the short docs):
the data is fine, the schedule was not — a 20k cosine keeps the peak LR
within 2% for thousands of steps and the block heads sit at the stability
edge at this peak (iteration 1: lr x4 diverged, baseline recovered only
as its 4k cosine decayed). Decision: train in 4k-step cosine cycles
(warm restarts via --resume, --warmup-steps 50 on resume).

- 4k-cosine cycles alone did NOT fix it (block CE 30 at step 750, same as
  the 20k runs) — the schedule was not the cause. Token-mass document
  sampling (below) did not fix it either.
- **Actual root cause: 12 of all_v2's 36 packs were misaligned in the
  merged store (1.11M rows, 19%).** `concat_stores_v2.py` took the pack
  dirs in shell-glob order — pack0, pack1, pack10, pack11, pack12, pack13,
  pack2, ... — while the merged tokens.pt was in numeric order, so from the
  third short2 pack on every row's token disagreed with its KV/top-k
  (top-1 agreement 0.6%). all_v1 had no two-digit pack numbers, so
  iteration 1 was clean; the per-pack gates passed because each pack is
  checked against its own corpus. The trainer was fed contradictory targets
  on 19% of the data -> block CE exploding, trunk CE rising on every
  regime. Fix: natural pack order in the concat plus a merged-pack
  alignment gate (every pack against tokens.pt, refuses < 0.1).
  Lesson: a merged artifact needs the alignment gate on the MERGED stream,
  not only on its parts (the design-validation skill now says so).
- **The real root cause of every iteration-2 divergence: a polarity slip in
  the head-gradient default.** Flipping `KSDRAFT_HEAD_DX_INT8` to default
  "0" left the condition as `env == "1" -> fp32`, so the default fell
  through to the biased int8 path; every run after that commit (the 20k
  runs, the 4k cycles, the token-mass runs, and an all_v1 control with the
  current code: block CE 16.6 -> 24.9 on the data iteration 1 trained on)
  reproduced the original int8-dX failure. Fixed (`!= "1" -> fp32`), pinned
  by tests/test_adam8bit.py::test_head_dx_defaults_to_fp32. The schedule,
  the sampler and the misaligned packs were real-but-separate findings.
- Token-mass document sampling (`--doc-sampling tokens`, default) was
  introduced during the mis-diagnosis and kept: uniform choice made 74% of
  windows short answers (71% of all_v2 docs are short); token mass keeps
  the regime share at the token share (25% short windows).

### Iteration 2 plan (revised: 4k-step cosine cycles, token-mass sampling)
Four parallel runs, fp32 head dX, baseline LR/schedule, 20k steps, store
all_v2: (A) resume it1_b ckpt_001999; (B) fresh, block_n 16; (C) fresh,
block-position-decay 0.9 (flatter offset weights for E); (D) fresh,
anchor-frac 0.8. Serving gate (witness + W1/W2) on the best at ~20k.

### Iteration 2 cycle 1 result (2026-12-03 22:06 UTC)
4k-step cosine cycles on all_v2, fp32 head dX, token-mass sampling; proxy E
at the end / best read: it2_a resume-baseline 0.277 / 0.309 (offset-1
acceptance 19-20%), it2_c decay 0.9 0.231 / 0.238, it2_d anchor 0.8 0.207 /
0.227, it2_b block 16 0.195 / 0.223. Serving gate on it2_a ckpt_003999
(agents/tmp/serve_gate_flint11.sh): C12 greedy witness acceptance_length
1.221 (0.22 drafts/step, 8.3 tok/s per stream), W1 agent-steady 1.214
(0.21 drafts/step). The proxy is in range. Target is ~2.8 drafts/step.
Cycle 2: resume it2_a and it2_c; re-bracket LR (3e-4/2e-3 and 6e-4/4e-3,
fresh) because iteration 1's bracket ran with the int8 head gradient still
on and its divergence was that bug, not the LR.

### Root cause of the ~0.19 offset-1 ceiling: the drafter is position-blind (22:20 UTC)
Measured on it2_a ckpt_003999 (agents/tmp/kv_ablation.py, CPU, 32 held-out
windows per regime, block CE at offsets 0/1/2 against the corpus tokens):

| short-answer regime (witness) | trunk CE | block CE |
| --- | ---: | --- |
| true KV stream | 5.88 | 4.95 / 6.69 / 7.49 |
| slots permuted inside the band (same multiset) | 5.87 | 4.95 / 6.68 / 7.50 |
| another window's stream | 7.49 | 6.88 / 7.17 / 8.34 |
| anchor slot only | 8.41 | 7.24 / 7.73 / 8.89 |

Same picture on the long regime. The KV content carries ~1.9 nats; the slot
ORDER carries nothing (0.01 nats). Cause: Flint's global-attention layers
are NoPE (`no_rope_layer_indices: [0,1,5,...,45,48]` — exactly the tapped
{5,17,29,41}; `vllm/models/flint/model.py` "full layers use no RoPE"), so
their cached K are position-free content, and the reuse attention applies no
rotary of its own (`q_proj` and `k_adapter` are plain linear; the trunk has
no positional embedding either). The anchor's view of its 1,024-token context
is an unordered bag plus the 2-gram (anchor embedding + DSpine prev-token
injection) — bigram-level acceptance is what a bag-of-context model gets.
The "no positional handling" deviation from DFly2 (which uses matched RoPE)
was made for Inkling, whose K are RoPE'd; for Flint it removed the only
position signal. The Inkling reuse draft never had a recorded acceptance
number, so this was never caught.

Diagnostic defect found on the way: both CPU diagnostics indexed the
teacher top-1 one position too far (`ti[:, seq + k]` instead of
`ti[:, seq - 1 + k]`), so their "acc" columns were chance-level; the CE
columns were right. Fixed in kv_ablation.py and regime_ce.py.

Decision D10: rotary embedding on the reuse attention (`kv_rope_theta`,
the drafter's own theta over head_size frequencies, query at its stream
index and adapted key at the slot's, so scores depend on slot - query
only; applied before the per-head int8 quantization so the STE flows
through it; no parameters, so existing checkpoints resume). Default 0 keeps
older exports and Inkling bit-identical. Code: ksdraft `config.py`
(`kv_rope_theta`, in `summary()`), `model/reuse.py` (`_rope`/`_rel_pos` in
the codes, streams and windows paths), `cli.py` (`--kv-rope-theta`),
`export.py` (`load_export` reads it); tests `tests/test_reuse_rope.py`
(theta 0 is permutation-invariant, theta > 0 senses order, stream == window
path, scores relative-only, export roundtrip, int8 codes path trains on
GPU). A/B: it3_r = it3_a's exact recipe (resume it2_a ckpt_003999, lr
1.5e-4 / muon 1e-3, warmup 50, 4k cosine, all_v2) + theta 10000 on GPU 1;
it3_c (decay 0.9, lost in cycle 1) stopped to free the card.

### Cycle 2 arms (22:07-23:40 UTC): control vs the position fixes
All arms resume it2_a ckpt_003999 (baseline recipe, 4k cosine, warmup 50):
it3_a control (GPU0); it3_r + rotary (GPU1); it3_b + rotary + slot bias
(GPU3); it3_t + rotary + slot bias + trunk self-attention (GPU2).
Readings so far (proxy E, 256 held-out windows, +-0.03 noise):
- it3_a: 0.11 @249, 0.195 @499, 0.183 @999, 0.202 @1999, 0.242 @2249.
- it3_r: 0.178 @249 (smaller warm-restart dip), 0.189 @499, 0.202 @999,
  then 0.143 @1499, 0.184 @1749 — level with the control, no edge yet.
- Attention profile of the anchor (agents/tmp/attn_profile.py, 8 windows):
  it2_a/it3_a: layer 0 near-uniform mean-pool (entropy 5.6 of 6.93 nats),
  layers 1-3 sharp content retrieval (0.2-2.0 nats), mass on the last 16
  slots 0.2-5% in every layer, own slot ~0. it3_r @999 with the rotary:
  unchanged (2-11%). A query-key score cannot express "prefer the previous
  slot whatever it holds" — a recency prior needs an additive term.
- LR bracket (fresh, fp32 head dX, no rotary): lr 3e-4 E 0.149 @2000 vs
  0.19 for 1.5e-4 (it1_b); lr 6e-4 degraded from 0.133 @749 to 0.085
  @1499. Both stopped; 1.5e-4 / muon 1e-3 stays.

Decision D11: learned per-head slot bias over the band (`kv_slot_bias`,
n_q x kv_window per layer, zero-init, indexed slot - query from the
table's last entry; own AdamW8bit group at lr x40 — `bias_lr_mul` — since
a softmax needs O(1) values and the base lr moves 1e-4/step; excluded
from Muon). ksdraft a54a87d.
Decision D12: trunk self-attention over the draft window
(`kv_trunk_attn`, MHA over the 16 window tokens with relative rotary,
pre-norm, zero-init out, int8 linears, maps on Muon). The anchor knew a
2-gram (own embedding + DSpine predecessor); the other 14 window tokens
were visible only through their KV projections. ksdraft 1b546c4.
Resume caveat for the new arms: a changed AdamW group layout or Muon
param set restarts that optimizer's state (it3_b: Adam fresh; it3_t:
Muon + Adam fresh), so their first ~500 steps carry a colder optimizer
than it3_r's. All three are zero-init additions (exact resume of the
function); tests cover the resume paths and the GPU int8 paths.

### Cycle 2 read (00:10 UTC Dec 4)
Mean proxy E over all reads >= step 499: control 0.197 (12 reads),
rotary 0.188 (11), rotary+bias 0.194 (4), rotary+bias+trunk 0.193 (1).
All level within the +-0.03 read noise; the control's late reads reached
0.245-0.252 (a1 0.22-0.23, block CE 5.8). The slot bias IS being learned:
it3_b @999 layer 0 rms 0.67 / absmax 5.6 with a clean recency profile
(+0.37 at the anchor's own slot and -1..-5, +0.16 at -5..-17, -0.08 for
slots older than 257; per-head spread 0.62), layers 1-3 small (rms 0.03).
So recency over the KV stream is learnable and was missing, yet it does
not move the proxy: the recent slots' K/V (the target's layer-5/17/29/41
representations of tokens whose identities the trunk already partly
knows) add little beyond content retrieval + the 2-gram at this scale.
Position-blindness was a real defect, not the binding constraint. The
binding constraint is training volume: every arm's E still rises with
steps (fresh control it1_b: 0.06 @249, 0.125 @999, 0.149 @1999 on all_v1),
the store is 5.87M tokens (~1.7 epochs so far), and mining runs at
~1.5M tokens/h (BF16 teacher prefill ~410 tok/s). The additions stay
(defaults off; the Flint config decision is deferred to a fresh-run A/B
where the warm start cannot anchor the adapters to the position-free
solution).

Next: serving gate on it3_a ckpt_003999 (control end), then a data phase
(agents/tmp/data_phase_v3.sh: 400 w1 + 6000 short-answer conversations,
~2.3M tokens, all_v3 ~8M tokens / ~35 GB — the page-cache cap for four
trainers), then cycle 3 with 8k-step cycles (fewer warm-restart bounces).

### Cycle 2 result (00:30 UTC Dec 4)
4k cosine on all_v2 from it2_a ckpt_003999. Final reads: it3_a control E
0.241 (a1 0.211), it3_r rotary E 0.235 / e_mean 0.371 (a1 0.211); it3_b
(bias) stopped at 1.5k (E 0.189, block CE 5.69), it3_t (trunk) at 0.9k (E
0.195; its trunk-attention out projections were still turning on: rms
0.002 vs the reuse attention's 0.005-0.022). Serving gate on it3_a
ckpt_003999 (no new flags): C12 greedy witness acceptance_length 1.2532
(0.25 drafts/step, 13.7 tok/s per stream), W1 1.459 (0.46 drafts/step),
W2 1.250 (0.25) — up from 1.221 / 1.294 / 1.214 on the cycle-1
checkpoint (runs/witness_ksdraft_it3a.json, runs/prod_ksdraft_it3a.json).
Proxy 0.24 -> serving 0.25 drafts/step: the proxy still tracks serving.
Decision: cycle 3 trains on more data (data phase below), 8k-step cycles,
and runs the package on a FRESH pair (full package vs control, same
store) where no warm start anchors the adapters to the position-free
solution; the Flint config flags stay off until that A/B reads out.

Data phase launched 00:30 UTC Dec 4 (agents/tmp/data_phase_v3.sh 400 6000
13 110 3; log agents/tmp/data_phase_v3.log): teacher up at 210 s, ~85
conversations/min -> ~75 min of generation, then short3 + 3 long3 packs
(~45 min), then concat into runs/flint11_signals/all_v3 (gate: merged-pack
alignment; expect ~8M tokens / ~35 GB).

Cycle 3 launch (agents/tmp/launch_cycle3.sh; after the data phase and the
BONUS_TOKEN=1 serving smoke; STORE=all_v3; 8k steps, ~2.6 s/step x 4 runs
~ 5.8 h; read every 250 steps, 512 held-out windows per read):
  it4_c  GPU0  resume it3_a ckpt_003999 (control), --warmup-steps 50
  it4_b  GPU1  resume it3_a ckpt_003999 + --seq-len 17 --bonus-token, --warmup-steps 50
  it4_fb GPU2  fresh + --seq-len 17 --bonus-token, --warmup-steps 200
  it4_fc GPU3  fresh control, --warmup-steps 200
(The fresh package arm was dropped for the fresh bonus arm: the position
fixes were neutral on warm starts and D13 has the measured premise.)
Fresh reference on all_v1 (it1_b): E 0.063 @249, 0.125 @999, 0.149 @1999.
Launcher: `STORE=~/ksdraft/runs/flint11_signals/all_v3 bash
agents/tmp/train_flint11.sh <name> <gpu> 8000 [flags]`. Kill leftovers by
explicit PID only (never pkill -f on a pattern that appears in the shell).

### D13: the bonus token never went through the trunk (00:45 UTC Dec 4)
Reading the proxy's indexing precisely: acc_1 is the FIRST REAL draft
(offset 0 is replaced by the bonus token at serve), so a1 ~0.21 is the
number that must reach ~0.75 for E ~2.8. In that path the newest token —
the target's sampled (bonus) token appended after the anchor — never
reaches the trunk: the trunk runs on the 16 tokens up to the anchor and
the block head conditions on the bonus token only through the gated
last-write injection (`head_write.block_write`). Every capable drafter
(EAGLE, DFlash, DSpine) runs the newest token through the network; a
shallow embedding injection leaves the first draft at bigram level, which
is what a1 ~0.21 looks like. (DSpine conditions through depth for the
block positions; ksdraft's "block conv once at the head" deviation left
the offsets with a single injection.)
Fix: `bonus_token` — the trunk runs seq_len = 17 positions, the last being
the bonus token, whose KV stream slot repeats the anchor's (the target
has no KV for it yet; the trainer builds the same stream after the layout
trim). Block offset 0 becomes the first real draft (the proxy and the
speculator no longer replace it); serving: window 17 (KSDRAFT_WINDOW still
overrides), stream = the 16-window stream + the anchor's slot, requests
without a sampled token masked. ksdraft 4a0980e (tests: 17 positions with
the anchor's slot; unreplaced proxy; export roundtrip), fork b0c573f91b
(speculator). Serving path unverified until the next boot: a smoke gate
with BONUS_TOKEN=1 precedes cycle 3. Cycle 3's GPU1 arm is now
it4_b = resume it3_a ckpt_003999 + --seq-len 17 --bonus-token (clean A/B
against it4_c); the package moves to the fresh pair only.
Measured premise (agents/tmp/bonus_token_ablation.py, it3_a ckpt_003999,
128 held-out short-regime windows, anchor mix 0.5): the exact serving walk
gives acc1 0.25 / E 0.29 (rate form 0.29); with the predecessor token fed
to the head's last-write injection replaced by random ids, acc1 0.055 /
E 0.06. The first real draft lives almost entirely on the bonus token, and
today that dependence is one gated injection — the strongest evidence in
this loop for running the bonus token through the trunk.

## Open items

- First real serving gate after iteration 2; the production harness now
  runs as the service user (it loaded a tokenizer from /root before).
- Short-prompt regime (clamped streams) is untrained by D4; add a small
  short-prompt on-policy shard later if short prompts matter at serve.
- The speculator's Flint path has never run in serving (no export yet).
