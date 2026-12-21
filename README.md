<p align="center">
  <img src="int8-vllm-banner.png" alt="int8-vllm banner" width="880">
</p>

# int8-vllm

![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Hardware](https://img.shields.io/badge/hardware-1x--4x%20AMD%20MI100%20(gfx908)-red)

**vLLM with opt-in INT8 acceleration for AMD Instinct MI100.**

This fork retains all mainline [vLLM](https://github.com/vllm-project/vllm)
features through backports and can run **all models supported by stock vLLM**,
subject to the same hardware and backend requirements. The normal vLLM APIs,
serving commands and model workflows remain available.

**All fork-specific INT8 features are opt-in.** Enable them through the
relevant configuration, or use a recipe launcher that selects them for you.
The recipes below are heavily optimized for four 32 GB MI100 GPUs connected
over XGMI, combining INT8 matrix kernels, INT8 KV caching and speculative
decoding to reduce memory traffic and accelerate serving.

## Optimized model recipes

The table shows the serving defaults on four 32 GiB MI100s connected over XGMI. Sequence context length includes input and output tokens for one request.

| Model | Checkpoints | Concurrent sequences | Speculative tokens | Sequence Context Length | Total Context Tokens | Recipe |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | [INT4 PTQR target](https://huggingface.co/voodooquant/Qwen4-35B-A3B-INT4-PTQR) + [INT8 PTQR DFlash2 draft](https://huggingface.co/voodooquant/Qwen4-35B-A3B-DFlash2-INT8-PTQR) | 16 | 7 | 1,048,576 | ~3.02M | [Qwen4 setup](docs/recipes/qwen4-35b.md#serve-at-c16) |
| Qwen3.8-27B | [INT8 PTQR target](https://huggingface.co/curvedinf/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR) + [DFlash2 draft](https://huggingface.co/curvedinf/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR) | 8 | 7 | 262,144 | ~1.61M | [Qwen3.8 setup](docs/recipes/README.md) |
| Nemotron 3.5 Bolt 74B-A9B | [Official packed target](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) + [LiLiCorr draft](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr) | 8 | 7 | 262,144 | ~1.99M | [Bolt setup](docs/recipes/nemotron_bolt.md) |
| Flint | [INT8 PTQR target](https://huggingface.co/voodooquant/Flint-GPTQ-INT8-PTQR) + [DFlash2 draft](https://huggingface.co/voodooquant/Flint-DFlash2-GPTQ-INT8-PTQR) | 12 | 7 | 524,288 | ~4.4M | [Flint setup](docs/recipes/flint.md) |
| Hy4-flash | [INT4 NeUQI target](https://huggingface.co/voodooquant/Hy4-flash-INT4-NeUQI) + [DFly2 draft](https://huggingface.co/voodooquant/Hy4-flash-DFly2-INT8-PTQR) | 8 | 7 | 262,144 | ~1.34M | [HY4 setup](docs/recipes/hy4-flash.md) |
| Inkling 2 Mini | [INT4 PTQR target](https://huggingface.co/voodooquant/Inkling-2-Mini-INT4-PTQR) + [DSpark draft](https://huggingface.co/voodooquant/Inkling-2-Mini-DSpark-INT8-PTQR) | 12 | 7 | 1,048,576 | ~3.79M | [Inkling setup](https://huggingface.co/voodooquant/Inkling-2-Mini-INT4-PTQR#serving) |
| Muse Glimmer 1.5 30B | [INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) + [DFlash2 draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 32 | 3 | 1,048,576 | ~9.0M | [Glimmer 1.5 setup](docs/recipes/glimmer15.md) |

Qwen4's total is the measured GPU KV cache shared across active requests. Qwen4 also supports one to four MI100s with `MI100_XGMI=off`. On one 32 GiB card, the measured limit was 447,744 tokens per request with one DFlash2 proposal per step. [Qwen4 capacity by card count](docs/recipes/qwen4-35b.md#measured-no-xgmi-capacity)

Muse Glimmer 1.5's total is the GPU KV cache shared across active requests at TP4, about 9.0M tokens on each card.

Qwen3.8, Bolt and Flint were tested on two to four MI100s across PCIe and XGMI. HY4 supports TP4 on four 32 GiB MI100s with either XGMI or PCIe and keeps its packed Engram tables on SSD.

## Getting started

From the root of this checkout, start Qwen4-35B-A3B on four MI100s connected in a full XGMI mesh. The launcher downloads any missing checkpoints from VoodooQuant at the revisions pinned in the recipe.

```bash
MI100_RECIPE=qwen4 MI100_CARDS=4 MI100_XGMI=on \
  docker compose -f docker/mi100/compose.yaml up --build --wait
```

Once the service is healthy, send text, images or video to the OpenAI-compatible API at `http://127.0.0.1:8020/v1` using model ID `qwen4-35b-a3b`. [API key and connection details](docs/recipes/mi100-install.md#api-access)

`MI100_RECIPE` accepts `qwen4`, `qwen38` (the default), `flint`, `bolt`, `hy4`, `inkling2mini` or `glimmer15`. See [Docker and native installation](docs/recipes/mi100-install.md) for supported layouts and overrides. For GPU visibility, topology or startup errors, see [common issues](docs/recipes/mi100-install.md#common-issues).

For a native start from this checkout, use the same launcher after [building the environment](docs/recipes/mi100-install.md#native). This example selects Inkling 2 Mini on four XGMI-connected cards.

```bash
export MI100_RECIPE=inkling2mini MI100_CARDS=4 MI100_XGMI=on
scripts/mi100-serve.sh start
```

The API model name is `inkling-2-mini`. On four MI100s with XGMI, the recipe allows 1,048,576 tokens per stream. Up to 12 active streams share a GPU KV cache measured at 3,793,923 tokens. From the same shell, run `scripts/mi100-serve.sh status` to see the service state or `scripts/mi100-serve.sh stop` to shut it down.

For a native installation managed by systemd, see [service installation and selection](docs/recipes/services.md).

## Quality control

The optimized recipes are built for fast, dependable inference. **Rigorous
quality control covers the entire serving path**, from quantized weights and
GPU kernels to complete responses and sustained concurrent workloads.
Optimizations are evaluated for model fidelity, response quality and service
stability alongside their speed and memory benefits. HY4-Flash has a dedicated
release gate covering 64 original-teacher prefixes, 52 chat checks, 114
multiple-choice questions, image and video inputs, and DFly2 decoding.
[HY4-Flash release results](https://github.com/curvedinf/int8-vllm/blob/2660cf5ec3cfc9ded4b4b26c278bbacfc7c5cf44/docs/recipes/hy4-flash.md#quality-and-memory)

On four XGMI-connected MI100s, Qwen4 with DFlash2 matched the BF16 model's first token on 42 of 52 prompts. Sixteen requests with distinct 155,744-token inputs each generated 1,024 tokens with zero preemptions. [Qwen4 serving measurements](docs/mi100_decode_opt/qwen4_decode_fusion.md#production-validation)

- **Model fidelity:** compare 52 prompts with BF16 using KLD, output agreement and stop probability to measure quantization drift.
- **Weight integrity:** byte-check loaded/repacked weights and verify exports against the trained quantization grid to catch loading errors.
- **INT8 arithmetic:** require relative L2 error below **0.002%** for packed GEMMs and **2%** for quantized epilogues to bound numerical error.
- **Quantization and fusion:** check exact INT8 codes, **0.0002%** scale tolerance and fused-operation reference agreement to preserve calculations.
- **Attention and KV:** test masks, grouped heads, windows and page boundaries; basic reference checks limit maximum absolute error to **0.1**, or **0.05** for noncausal attention.
- **Kernel compatibility:** require **4/4** attention, GEMM and import checks so production kernels and serving interfaces work together.
- **Recurrent state:** compare updates and speculative rollback with sequential references across chunk boundaries, page boundaries and migrations to protect conversation state.
- **Multi-GPU execution:** test interleaved collectives and repeated graph replay against reference outputs to catch synchronization and replay errors.
- **Sampling correctness:** use **20,000 trials** against known probabilities, plus top-k/top-p and seeded/unseeded checks, to detect sampling bias.
- **Draft quality:** compare predictions on identical target states and track acceptance, rejection tails and long-context decay to protect speculative decoding efficiency.
- **Short answers:** require **zero detected empty or collapsed responses across 500 requests**, finite log-probabilities on 52 prompts and compliance with requested formats.
- **Long answers:** review eight **22k-input/4,096-output-token** workloads, serially and concurrently, for structural garble, repetition and progressive breakdown.
- **Token consistency:** replay exact generated tokens and measure log-probability drift, including deviations above **1 nat**, to detect inconsistent model state.
- **Mixed-load quality:** run three **32k-context/2,048-output-token** decoders alongside three fresh 32k prefills; require **zero tokens outside the reference's top 20**.
- **Cache continuity:** compare answers and token IDs after prefix reuse, RAM restoration, resets, restarts and appended prompts to verify preserved context.
- **Application behavior:** exercise arithmetic, reasoning, tools, image/video input, streaming, authentication and cross-recipe regressions to protect application compatibility.
- **Serving stability:** stress concurrent requests while checking finite activations, memory growth, allocation failures, startup/shutdown and unexpected restarts.

The [experiment ledger](docs/recipes/surface_experiments_ledger.jsonl) records individual runs. The [archived MI100 recipe notes](https://github.com/curvedinf/int8-vllm/tree/2660cf5ec3cfc9ded4b4b26c278bbacfc7c5cf44/docs/recipes) preserve the original write-ups.

## Kernels and features

The fork and companion [int8-aiter](https://github.com/curvedinf/int8-aiter)
provide these kernels and features to reduce memory traffic, accelerate
generation and reuse context. They are available beyond the standard recipes;
the second column identifies the models and architectures each path supports.

### Quantization and matrix kernels

| Kernel or feature | Applicable models |
| --- | --- |
| **AITER CK/Triton W8A8 and W8A16 GEMMs**, with tuned prefill/decode dispatch | Compatible symmetric GPTQ-8 models; W8A8 for GS128, W8A16 for other supported group sizes |
| **Fused round-to-nearest INT8 activation quantization** | Models using the fork's W8A8 linear layers |
| **INT8 embedding gathers and language-model heads** | Models using vLLM's vocabulary-parallel embedding/head layers on gfx908 |
| **Packed IQ2_XXS, Q8_0 and NVFP4 execution through GS128 INT8** | Compatible ModelOpt packed checkpoints, including Nemotron Bolt |
| **W4A8 decoder projections and experts in groups of 128**, with a row-scaled INT8 Engram table in host RAM and a W8A8 image/video encoder | Qwen4-35B-A3B |
| **NeUQI affine W4A8 at group 128**, with symmetric W8A8 companion projections, a FlyDSL G128 activation quantizer, split-K dense projections and packed-expert GEMMs | HY4-Flash |
| **PTQR INT4 G128 linears, experts and a trained INT4 output head**, with 4- or 8-bit vision towers | Inkling 2 Mini |
| **Meta `fractional_q4` W4A8 linears and output head:** packed uint4 weights with FP16 group scale/offset at group 256, per-token INT8 activation quantization, weight-streaming (M ≤ 64) and tiled (M > 64) GEMMs with split-K, and the per-token row amax exchanged across tensor-parallel row shards | Muse Glimmer 1.5 30B INT4 |
| **W4A16 INT4 weight-only drafts** over packed uint4 weights with BF16 operands | Muse Glimmer 1.5 DFlash-2 assistant |
| **Packed Q4_1/Q8_0 vision encoder:** affine int4 and symmetric int8 modules run from their packed weights (W4A16/W8A16), including a fused Q4_1/Q4_1/Q8_0 QKV projection | Muse Glimmer 1.5 30B INT4 |
| **Static dense-weight and adaptive expert INT8 caches** | Packed dense/MoE models using the gfx908 ModelOpt loader |
| **Native HIP packed-expert GEMMs, route-aware prefill tiles and weighted expert reduction** | Packed IQ2_XXS MoE models, including Nemotron Bolt |
| **Shared/routed expert overlap, fused MoE norm/quantization and INT8 prefill routing** | Nemotron-H latent/shared-expert models, including Bolt |
| **GS128 INT8 residual streams, activation epilogues and draft convolutions** | Nemotron Bolt and LiLiCorr |
| **INT8 MLP intermediates with deferred reduction** | Compatible GS128 GPTQ MLP down-projections, including Qwen |

### Attention and recurrent state

| Kernel or feature | Applicable models |
| --- | --- |
| **INT8 KV cache:** per-token/head scales and grouped scales from G4 to G128 | Attention models using the fork's AITER/Triton backends |
| **q4 group-32 KV cache** with FP16 group scale/offset, alongside BF16 sliding-window caches | Muse Glimmer 1.5 30B INT4 |
| **Gluon MFMA G128 decode/prefill attention**, including packed, split-K and segmented variants | Compatible 256-dimensional grouped-attention heads, including Qwen3.8-27B |
| **Native INT8-MFMA QK decode/verification attention** | Qwen-style 256-dimensional heads with 6:1 grouped-query attention at TP4 |
| **QSA (Qwen sparse attention):** FlyDSL MFMA indexer scoring, exact radix top-k selection of 2,048 tokens (512 compressed groups), a union planner and one union sparse-attention kernel that dequantizes each INT8 G128 K/V tile once, with FlyDSL planner and attention ports | Qwen4-35B-A3B |
| **Gluon split-window draft attention** | DFlash2 drafts with 128-dimensional heads and a 2,048-token sliding window |
| **FlyDSL q4 group-32 KV attention** with the checkpoint's FP16 group scale/offset, and a Triton fallback | Muse Glimmer 1.5 30B INT4 global-attention layers |
| **AITER unified attention with configurable 2D pipeline stages** (1–4 stages, identical outputs) | Models on the AITER unified backend, including Muse Glimmer 1.5 sliding-window layers |
| **Page-specialized G128 prefill attention** | Bolt-style 128-dimensional heads, 8:1 grouped-query attention and 4,256-token pages |
| **FP32-WY GDN prefill, exact scans, fused gating and tiny b/a projections** | Qwen3-Next/3.5/3.8 Gated DeltaNet hybrids |
| **Recurrent-state rollback, convolution-state handling and hybrid prefix restoration** | Supported GDN/Mamba hybrids, including Qwen and Nemotron Bolt |

### Normalization and multi-GPU communication

| Kernel or feature | Applicable models |
| --- | --- |
| **Fused residual/RMSNorm/INT8 quantization**, including a compiler fusion pass | Models using compatible RMSNorm and W8A8 layers |
| **Fused BF16 RMSNorm** that reproduces ATen's ROCm reduction exactly for rows one 32- or 64-lane wavefront wide, with an eager fallback elsewhere | Muse Glimmer 1.5 30B INT4 |
| **Small-batch fused Gemma RMSNorm** | Models using Gemma-style `1 + weight` normalization, including Qwen hybrids |
| **Fused all-reduce + residual + RMSNorm + INT8 quantization** | Qwen3-Next-style decoder layers through the optional eager epilogue |
| **Custom XGMI all-reduce**, FP32 accumulation and tunable launch geometry | Tensor-parallel models on supported MI100/XGMI topologies |
| **GS32 INT8 MLP transport and GS128 INT8/deferred collectives** | TP4 MLP down-projections and the Qwen/Bolt INT8 intermediate paths |

### Speculative decoding

| Kernel or feature | Applicable models |
| --- | --- |
| **DFlash/DFlash2, DSpark and LiLiCorr speculative decoding**, including INT8 draft projections, W4A16 INT4 drafts and optional INT8 convolution taps | Models with compatible drafts, including Qwen4-35B-A3B and Qwen3.8-27B with DFlash2, Inkling 2 Mini with DSpark, Muse Glimmer 1.5 with its INT4 DFlash-2 assistant, and Nemotron Bolt with LiLiCorr |
| **Adaptive speculative-token budgets and synchronized TP sampling** | Compatible speculative target/draft pairs |

### Scheduling, caching and loading

| Kernel or feature | Applicable models |
| --- | --- |
| **Decode-priority prefill budgets, fair prefix admission and short-prefill cohorts** | All models using the V1 scheduler |
| **Early hybrid prefix checkpoints and short-prefix hashing** | Attention + recurrent-state models, including Qwen and Bolt |
| **RAM and filesystem KV tiers**, bounded disk retention and rank-local pinned buffers | Models compatible with the KV OffloadingConnector |
| **AMD Infinity Storage (AIS) integration:** load weights directly from storage into GPU memory, with per-rank repack caches and startup prefetch for faster loading | Safetensors models on AIS-capable ROCm systems, including Qwen and Nemotron Bolt |

### Runtime and tooling

| Kernel or feature | Applicable models |
| --- | --- |
| **MI100 torch.compile and graph-replay integration** | Models using vLLM's supported compilation/graph paths |
| **Chunked prompt-logprob computation** | Models exposing prompt log-probabilities through the GPU runner |
| **PTQR target/draft retraining and quantized export tools** | Qwen4-35B-A3B, Qwen3.8-27B and their DFlash2 drafts |
| **Thermal power control and service supervision** | All models served on the MI100 host |

## Documentation

- [INT8 coverage audit](INT8_AUDIT_RESULTS.md) — precision choices and floating-point exceptions.
- [Experiment ledger](docs/recipes/surface_experiments_ledger.jsonl) — measured changes and adoption decisions.
- [Incremental builds](docs/contributing/incremental_build.md) — development workflow.
- [License](LICENSE) — Apache 2.0.
