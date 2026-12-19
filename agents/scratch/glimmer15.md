# Muse Glimmer 1.5 30B INT4 recipe (`glimmer15`)

Active goal: serve `meta-models/Muse-Glimmer-1.5-30B-INT4` with its DFlash-2
assistant `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` on 4x MI100 as
`MI100_RECIPE=glimmer15` (API model id `muse-glimmer-1.5-30b-int4`), with
4-GPU XGMI, 4-GPU PCIe, 3-GPU (PP3), 2-GPU and 1-GPU profiles, a compose file
(`docker/mi100/compose.glimmer15.yaml`), a systemd unit and docs, and tuned
kernels. Updated 2026-12-19.

## Numeric contract (frozen, no exceptions)

Every dtype stays as the checkpoint ships it; every quantize/dequantize is
bit-identical to Meta's eager reference (`pytorch/executorch`,
`examples/models/muse-glimmer`: `model/torchao_8da4w_reference.py`,
`model/model.py::fractional_q4_qdq`, `model/dflash2.py`), ported in
`vllm/model_executor/layers/quantization/fractional_q4/reference.py` (BSD-3,
Meta). No dequantize-at-load, no int8-dot reformulation, no FP16, no
`VLLM_GFX908_*` int8 lever, no int8 KV substitute, no retraining. The only
permitted difference from the reference is GEMM / all-reduce summation order.

| Surface | Storage | Math |
| --- | --- | --- |
| Target linears (416), lm_head | uint4 + fp16 scale + fp16 offset, gs256 | weights `bf16((q+off)*s)`; activations `scale=fp16(amax*(1/127))` floor 2^-24, `codes=rtne(x/scale)` clamp +-127, `x=bf16(codes*scale)`; bf16 GEMM |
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

Remaining, in order:

1. KV `q4_gs32_zpf16`: new `KVQuantMode` + `CacheDType` entry, page layout
   (80 B per token per head: 64 B codes + 4 fp16 scales + 4 fp16 offsets),
   write kernel with exact `fractional_q4_qdq`, read path in
   `vllm/v1/attention/ops/triton_unified_attention.py` (the per-token-head and
   int8-block modes are the models to follow), per-layer selection (global
   NoPE layers only) in `muse_glimmer.py`. `int4_per_token_head` is NOT the
   same format (RHT + asymmetric zp, one scale per token-head).
2. Boot on one GPU with real weights, then TP2 / TP4 XGMI / TP4 PCIe / PP3.
3. Recipe deliverables: `scripts/serve_recipe_glimmer15.sh`, `glimmer15` case
   in `scripts/mi100-serve.sh` (open the one-card profile), compose,
   Dockerfile `AITER_REV`, `scripts/vllm-glimmer15.service`, docs, bench.
4. Tuning: `GEMM-W4ZPF16` config JSONs for gfx908, kernel microbenchmarks,
   ledger rows; ladder (battery 4/4, serving regression, E2E).

Known facts for resumption: TP4 `down_proj` shard is 4992 columns (19.5
groups; the kernel takes `k_offset` and the touched groups); `o_proj` shard is
1024 (aligned). The target has 2 KV heads (TP4 duplicates the cache on pairs
of ranks). PP3 has no precedent for multimodal + hybrid KV + DFlash.
`/tmp/opencode` is root-owned and not writable; use `agents/tmp/`.
