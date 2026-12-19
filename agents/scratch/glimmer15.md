# Muse Glimmer 1.5 30B INT4 recipe (`glimmer15`)

Active goal: serve `meta-models/Muse-Glimmer-1.5-30B-INT4` with its DFlash-2
assistant `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` on 4x MI100 as
`MI100_RECIPE=glimmer15` (API model id `muse-glimmer-1.5-30b-int4`), with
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

Done since, uncommitted in the tree: KV `q4_gs32_zpf16` write kernel (exact
`fractional_q4_qdq`) and read kernels in `vllm/v1/attention/ops/
q4_gs32_zpf16.py` with `KVQuantMode`/`CacheDType` and the ROCm unified
attention wiring (5 tests pass); `scripts/serve_recipe_glimmer15.sh`, the
`glimmer15` case in `scripts/mi100-serve.sh`, `compose.glimmer15.yaml`,
`vllm-glimmer15.service`; a single-GPU TP1 boot of the target with real
weights (coherent greedy output).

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

Remaining, in order:

1. Kernel: cut accumulator and select traffic without more registers (peel the
   first k-step of a group; pick the activation half by address). Then the
   unaligned `down_proj` shard (K=4992 = 19.5 groups; mask activation and
   weight words outside the shard) and the M<=64 weight-streaming kernel.
2. Wire into `FractionalQ4W4A8Config` (replace the BF16-operand
   `gemm_w4_zpf16` for the target only) with an `int8_act_quant` kernel.
3. Boot TP2 / TP4 XGMI / TP4 PCIe / PP3; docs, bench, ledger rows; ladder
   (battery 4/4, serving regression, E2E); push both repos.

Known facts for resumption: `o_proj` shard is 1024 (4 groups, aligned); the
target has 2 KV heads (TP4 duplicates the cache on pairs of ranks). PP3 has no
precedent for multimodal + hybrid KV + DFlash. `alignbit`'s shift is 5 bits (a
shift of 32 reads as 0). `/tmp/opencode` is root-owned and not writable; use
`agents/tmp/`. `pkill -f` on a pattern that appears in the invoking shell's
command line kills that shell.
