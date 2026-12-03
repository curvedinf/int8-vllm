# Flint 1.1 W4A8 — implementation record (2026-12-02/03)

The TP4 MoE fault is fixed. On the same real layer-2 prefill input, each
of the four MI100 ranks matched the TP1 MoE output to 0.039% relative L2.
With decode graphs and shared-expert overlap enabled, the raw France
completion began with “Paris” and the arithmetic chat returned “126”.
The TP4/C12 serving recipe reproduced both answers and returned a complete
iterative Fibonacci function using the existing converted checkpoint.
Basis change (2026-12-03, user decision): the int4 checkpoint is now quantized
directly from the BF16 checkpoint (`scripts/convert_flint_bf16_to_w4a8.py`,
`<home>/models/Flint-1.1-W4A8-G128`, ~9.2% relative vs BF16); the
int4-export-derived artifact is kept as `.int4src`. Measured against the
served BF16 reference (kld_probe_v2, 52 greedy prompts): KLD median 0.045
(bf16 basis) vs 0.013 (int4-export basis), 40-char agreement 0/52 vs 1/52 —
the direct fit is the worse starting point today, so the PTQR rung has more
to recover; ledger `FLINT_1_1_W4A8_BF16_BASIS_20261203`. The recipe gained a
`DTYPE` lever and argument forwarding (needed to serve the BF16 reference).

Resumed 2026-12-02 21:30 UTC: the implementation landed in 0396337604 and was
validated on the production recipe (TP4, C12, fp16, int8_block_g128 KV, graphs):
coherent greedy output at TP1 quality, micro PASS, battery 4/4, Flint W4A8 MoE
TP test passed; `bench_prod_flint.py` W1 154 tok/s aggregate (TPOT 20.9 ms),
W2 384 tok/s (TPOT 22.8 ms), no draft. Ledger row
`FLINT_1_1_W4A8_TARGET_ONLY_20261202`; KV 5.78M tokens (11x the 524,288
context). The checkpoint was regenerated with the committed converter and the
README row updated. Everything below is the debugging record, kept for the
method (how the TP partial was found) and the tooling.

## Request

Serve Flint 1.1 from `RecursiveSI/flint-v1.1-int4` as an int8-vllm-spec int4
checkpoint on the same W4A8 infrastructure as the other int4 models
(`hy4_neuqi`: `HY4Linear` + `HY4Experts`), update the Flint recipe to it, no
draft for now.

## What is in place (committed in 0396337604 and the follow-up)

| Path | Change |
|---|---|
| `scripts/convert_flint_mlx_int4_to_w4a8.py` (new) | MLX int4 → fork W4A8 G128 converter |
| `scripts/serve_recipe_flint.sh` | Flint 1.1 W4A8 target, `SPEC=0` default, `--dtype float16`, GPTQ-only levers removed, `VLLM_GFX908_SHARED_OVERLAP=0`, `hy4_direct_fp16_output=True`, capture sizes follow C |
| `scripts/mi100-serve.sh` | flint case: download MLX export + convert on first use; `FLINT_TARGET=gptq` keeps the 1.0 pair |
| `scripts/vllm-flint.service` | description |
| `scripts/bench_prod_flint.py`, `scripts/flint_keepwarm.py` | tokenizer path → new checkpoint |
| `docs/recipes/flint.md` | Checkpoint section (conversion, error, PTQR note), no draft |
| `vllm/models/flint/model.py` | Attention accepts fp16 for `hy4_neuqi`. The int8 payload seams (`O_PROJ_I8`, `STREAM_I8`) default on only for GPTQ. |
| `vllm/model_executor/layers/quantization/hy4_neuqi.py` | `HY4Experts.weight_loader` accepts the `loaded_weight` keyword from `RoutedExperts.load_weights`. |

Artifacts (not in git): `<home>/models/flint-v1.1-int4-mlx` (upstream, 5
shards, 24 GiB, sha256 per shard verified against `flint-int4.json`) and
`<home>/models/Flint-1.1-W4A8-G128` (converted, 5 shards, 20.6 GiB,
`conversion_report.json`, owner = service user).

## The checkpoint (validated)

- Source layout (from headers): every quantized linear `X.weight` U8 [N, K/2]
  (even k in the low nibble), `X.scales`/`X.biases` BF16 [N, K/32];
  **dequant is `W = q*scales + biases` with no code offset** (the MLX
  textbook 2^(bits-1) offset is wrong for this export: q_proj mean is -2e-3
  with it vs 7e-7 without). Routed experts fused as
  `mlp.switch_mlp.{gate,up,down}_proj` [256, N, ...]. `embed_tokens` 8-bit
  (one byte per value, same affine form), `lm_head` 4-bit, router/norms/
  sinks bf16. Same architecture as Flint 1.0.
- Target layout: `weight` U8 [N, K/2], `weight_scale`/`weight_zero` F16
  [N, K/128], `W = (q - zero)*scale`; experts as per-expert
  `mlp.experts.{e}.{gate,up,down}_proj`; manifest in
  `config.json: quantization_config.quantized_modules` (243 modules, names
  like `layers.N.self_attn.qkv_proj`, `layers.N.mlp.experts`). Router, norms,
  sinks bf16; embeddings and lm_head stored dequantized bf16
  (`HY4NeUQIConfig` leaves `ParallelLMHead` unquantized).
- Re-fit: exact dequant, then per-128-group affine fit with an MSE search
  (12 shrinks × 7 shifts against the fp16-rounded scale/zero); groups with
  |w| < 1e-6 (pruned rows the source keeps at ~1e-7) become exact zeros;
  constant groups take a centered code. Error vs source: **~8.4% relative
  (cos 0.9965) uniformly** — re-rounding 32-group codes onto a 128-group grid
  (range ratio 1.07; a finer search gains 0.15 pt). The fork's own
  `dequantize_affine_weights` reproduces these numbers. PTQR on top is the
  documented next step (Inkling/HY4 do the same).
- Artifact caveat: the full conversion ran before the last two converter
  fixes; the 310 pruned rows were zeroed in place and the manifest was
  regenerated from the index. A fresh `--src ... --out ...` run (~20 min, one
  GPU) with the current script produces the same thing cleanly — do that
  before publishing.

## Observations before the MoE fix

- Boot: `scripts/serve_recipe_flint.sh start` as the service user with
  `VLLM_API_KEY= SPEC=0 VLLM_FS_GPU=0` and the unit's `MI100_CPU_MAP`; healthy
  in ~4 min; **GPU KV 5.78M tokens (11.0× the 524,288 context)** vs ~4.4M with
  the int8 target. Greedy sanity script: `agents/tmp/flint-sanity.sh`
  (disposable).
- **TP1: coherent.** "84 * 3 / 2?" → "126" with correct reasoning; code
  prompts structured. Yellow flag: greedy "The capital of France is" → "
  the" (not " Paris"), so TP1 may still carry residual error (requant or a
  smaller bug).
- **TP2: mildly wrong** (rambly, "The capital of France is" → " loc").
- **TP4: garbage** after ~12 coherent tokens. Invariant to: custom AR vs
  RCCL, `int8_block_g128` vs `int8_per_token_head` KV, attention int8 dots
  on/off, graphs vs eager, C=2 vs 12, MAXLEN, bf16-allowed diagnostic, and
  GPUs 2,3 vs 0,1 (TP2 on GPUs 2,3 is coherent → not a card fault).

## Localization of the TP>1 fault

Ruled out (each tested at the real Flint shapes/ranks):
- `HY4Linear._launch` on every Flint (n, k) at TP4 and TP2 for m ∈
  {1..2048}: 0.7% = activation-quant noise (`agents/tmp/hy4_linear_shape_test.py`).
- Expert `affine_g128` up/down with the real converted weights at TP4
  (`local_i=128`, w2 K=128 per rank) and TP2 shapes: 0.7% / 1.3%
  (`agents/tmp/hy4_expert_kernel_test.py`; note the expert GEMM returns rows
  in (token, k) order, the plan is internal). Fused SwiGLU+quantize clean at
  widths 128..1536 (`agents/tmp/hy4_swiglu_quant_test.py`).
- Loaders with HY4 params at TP4 on all ranks: QKV (per-shard rows), Row
  (input-dim slices incl. scale/zero), Merged, and `HY4Experts.weight_loader`
  (`agents/tmp/hy4_loader_test.py`, `agents/tmp/hy4_expert_loader_test.py`).
- The routed experts end to end at TP2: router logits, top-k weights and the
  runner's post-all-reduce output match TP1 within 0.6–2.4%.

Found:
- Residual stream (rank 0, TP2 vs TP4): layers 0–1 agree (0.5%, 2.6%);
  **layer 2 — the first MoE layer — diverges completely (rel 1.0)** and the
  residual norm collapses (0.40 → 0.08) at both TP2 and TP4.
- MoE block at TP2 vs TP1: **the shared expert's output has norm ratio 0.72
  ≈ 1/√2 (rel 0.69)** — the unreduced rank-local partial. Cause: Flint
  builds `FlintMLP(..., reduce_results=False)` for the shared expert (right
  for GPTQ, whose a8w8 combine epilogue reduces that payload; under HY4
  nobody does). Instrumentation showed `down_proj.reduce_results=False`.
- Fresh TP4 captures used `get_tensor_model_parallel_rank()` for filenames.
  All four historical workers wrote to the same rank-0 files. Adding only
  rank 3's shared partial to the full routed sum reproduces the archived
  bad layer-2 output exactly. Each routed partial agrees with the dequantized
  checkpoint reference within 0.26% on the same input.
- W4A8 now reduces the shared and routed branches on the caller's stream
  before their fp16 add. Only the GPTQ combine epilogue accepts a rank-local
  shared payload and waits on the shared stream. The TP4 regression in
  `tests/models/flint/test_w4a8_moe_tp.py` uses signed rank contributions
  to catch both a missing reduction and rounding caused by adding too soon.

Instrumentation (worker extension + offline driver, run as the service user;
disposable, recreate from this description if gone):
`agents/tmp/flint_layerdump_ext.py` hooks `model.model.layers[2].mlp`
(`shared_expert`, `experts`, `gate`, and wraps `HY4Experts.apply` /
`HY4Linear.apply`), `agents/tmp/flint_layerdump.py <tp> <out dir>` builds an
offline `LLM(..., tensor_parallel_size=tp, dtype float16, kv int8_block_g128,
enforce_eager, worker_extension_cls=...)`, generates one token for "The
capital of France is". Needs `PYTHONPATH` with `python_startup`, the
checkout, `../int8-aiter` and `agents/tmp`; `HIP_VISIBLE_DEVICES` 0..tp-1;
`VLLM_FS_GPU=0`; the driver must guard with `if __name__ == "__main__"`
(spawn). Per-layer residual dump: same driver with forward hooks on every
`FlintDecoderLayer` (output[0]) and `embed_tokens`.

## Remaining

1. PTQR rung for the W4A8 target from the BF16 basis (KLD median 0.045 vs
   BF16 today; the Inkling/HY4 pipeline: calibrate on the deployed numerics,
   train, export, gate), then publish the checkpoint.
2. A Flint 1.1 drafter (the GPTQ DFlash2 draft pairs with Flint 1.0); then
   the draft ledger row.

## Machine state

Flint server stopped after validation; no GPU processes; nginx, gpu-watch,
thermal controller and rocm-downclock remain stopped as the user asked
earlier; caps 105 W.
