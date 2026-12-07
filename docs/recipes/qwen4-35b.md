# Qwen4-35B-A3B on MI100

The target uses INT4 weights and INT8 activations in groups of 128 for all routed and shared experts, the gated delta network's QKV, Z and output projections, and the sparse attention layers' Q, K, V and output projections. The Engram fit uses native PLE activations to learn signed INT8 lookup rows with one FP16 scale per row. The shared image and video encoder uses trained W8A8 G128 patch, attention, MLP and merger projections, and a trained row-scaled INT8 position table. The checkpoint retains the original router, attention indexer, recurrent gates, hyperconnection mixers and vocabulary weights. It includes Qwen4's native chat encoder. [Qwen4-35B-A3B release](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)

The upstream deployment recipe covers AMD Instinct MI350X and MI355X. [vLLM Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)

## Build the standalone target

Run these commands from the serving checkout with its sibling AITER checkout present. Set `MODELS_DIR` to the model storage directory, `QUANT_PYTHON` to the Python executable in the separate ROCm PTQR environment, and `CORPUS` to a JSONL file with at least 120 distinct nonempty `text` records. The teacher uses the released Transformers implementation on four MI100s. Set `IMAGES` and `VIDEOS` to directories containing at least 60 distinct photos and nine distinct video clips. The vision and decoder trainers share a seeded train/validation split by media digest. The quantization environment needs OpenCV for video decoding.

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir "$MODELS_DIR/Qwen4-35B-A3B-source"

git clone https://github.com/huggingface/transformers "$MODELS_DIR/transformers-qwen4"
git -C "$MODELS_DIR/transformers-qwen4" checkout c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib
export GPU_ARCHS=gfx908 PYTORCH_ROCM_ARCH=gfx908 VLLM_TARGET_DEVICE=rocm
export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2
export PYTHONPATH="$MODELS_DIR/transformers-qwen4/src:$PWD:$PWD/../int8-aiter"

src="$MODELS_DIR/Qwen4-35B-A3B-source"
engram="$MODELS_DIR/Qwen4-35B-A3B-Engram-PTQR-INT8"
vision="$MODELS_DIR/Qwen4-35B-A3B-Vision-PTQR-INT8"
samples="$MODELS_DIR/Qwen4-35B-A3B-calibration-r2"

"$QUANT_PYTHON" -m scripts.ptqr_qwen4_engram "$src" "$CORPUS" "$engram"
HIP_VISIBLE_DEVICES=0 "$QUANT_PYTHON" -m scripts.ptqr_qwen4_vision \
  "$src" "$IMAGES" "$VIDEOS" "$vision"
"$QUANT_PYTHON" -m scripts.calibrate_qwen4 "$src" "$CORPUS" "$samples" \
  --engram "$engram" --vision "$vision" --images "$IMAGES" --videos "$VIDEOS"
"$QUANT_PYTHON" -m scripts.ptqr_qwen4 "$src" "$samples" \
  "$MODELS_DIR/Qwen4-35B-A3B-PTQR-fit-r2" "$MODELS_DIR/Qwen4-35B-A3B-PTQR-W4A8-G128-r2" \
  --engram "$engram" --vision "$vision"
```

The fit directory holds a checkpoint and validation errors for each completed layer. Repeating the training command resumes those layers. The final export contains the safetensors index, tokenizer, processor, and `ptqr.json` with the corpus and calibration hashes.

## Build DFlash2 and the native MTP

Build the standalone target first. The DFlash2 trainer needs target activations and tokens sampled from that exact checkpoint. The draft release has five layers, takes five target hidden states, and proposes up to seven tokens per verification step. [RadixArk DFlash2 release](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

Run the following from the serving checkout with the model directories, ROCm variables and PTQR environment from the target build. Use the same calibration corpus with enough additional text to form independent 32k-token training and validation prompts. The capture uses four GPUs. The draft fit uses one.

```bash
src="$MODELS_DIR/Qwen4-35B-A3B-source"
target="$MODELS_DIR/Qwen4-35B-A3B-PTQR-W4A8-G128-r2"
raw="$MODELS_DIR/Qwen4-35B-A3B-DFlash2-source"
cache="$MODELS_DIR/Qwen4-35B-A3B-DFlash2-W4-rollouts-r2"
fit="$MODELS_DIR/Qwen4-35B-A3B-DFlash2-PTQR-fit-r2"
draft="$MODELS_DIR/Qwen4-35B-A3B-DFlash2-PTQR-W8A8-GS128-r2"

hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$raw"
export PYTHONPATH="$PWD/python_startup:$PWD:$PWD/../int8-aiter"
.venv/bin/python -m scripts.prepare_qwen4_mtp \
  "$src" "$MODELS_DIR/Qwen4-35B-A3B-native-MTP"

export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
export VLLM_ROCM_USE_AITER_CUSTOM_AR=0 VLLM_GFX908_ACT_QUANT=round
export VLLM_TP_CAR_MAX_BYTES=67108864 VLLM_AIS_REPACK_CPU_WRITE=1
export VLLM_AIS_REPACK_WINDOW_MB=2 PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:16
HIP_VISIBLE_DEVICES=0,1,2,3 VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
  .venv/bin/python -m scripts.ptqr_qwen4_draft_cache "$target" "$raw" "$CORPUS" "$cache"
HIP_VISIBLE_DEVICES=0 PYTHONPATH="$MODELS_DIR/transformers-qwen4/src:$PWD:$PWD/../int8-aiter" \
  "$QUANT_PYTHON" -m scripts.ptqr_qwen4_draft "$target" "$raw" "$cache" "$fit" --export "$draft"
```

The cache builder resumes completed trajectories. The trainer chooses the target hidden-state representation on the training split. Its export verifies every trained projection against the saved weight grids. The five attention and MLP blocks use 35 packed INT8 GS128 projections. Their query path trains with the per-channel weights and per-token activation rounding used by AITER CK on each TP4 shard. The context projection reads the trained group scales. Twelve auxiliary projections retain their trained INT8 grids in BF16 storage. The selector codebooks and normalization weights keep the release precision.

## Serve at C16

The launcher uses checkpoints in `MODELS_DIR` when present and downloads the pinned VoodooQuant releases when needed. The model cards describe the quantization and held-out quality checks. [INT4 PTQR target](https://huggingface.co/voodooquant/Qwen4-35B-A3B-INT4-PTQR/tree/38f6bad714fadb8a9e81a796ae02b75f8caca8cc) · [INT8 PTQR DFlash2](https://huggingface.co/voodooquant/Qwen4-35B-A3B-DFlash2-INT8-PTQR/tree/ebaf9ccd06943146406a3592bfc087348ed6634a)

Open a new serving shell to use the pinned serving environment. If you built the weights locally, export `MODELS_DIR` with the same value used for training. The API model name is `qwen4-35b-a3b`.

```bash
MI100_RECIPE=qwen4 MI100_CARDS=4 MI100_XGMI=on scripts/mi100-serve.sh start
MI100_RECIPE=qwen4 scripts/mi100-serve.sh status
```

To start the recipe at boot, install [`scripts/vllm-qwen4.service`](../../scripts/vllm-qwen4.service) with the [systemd instructions](services.md). The unit runs the launcher's `supervise` mode in the foreground and lets systemd own the restarts; it conflicts with the other recipe units, which share the same cards and port.

The default TP4/C16 recipe uses the INT8 PTQR DFlash2 drafter with seven speculative tokens and a limit of 8,192 scheduled tokens per batch. Set `DRAFTER=mtp` to use the released native MTP head. The native MTP loads the original BF16 weights in the target’s FP16 compute dtype. DFlash2 uses BF16 hidden states and its own INT8 block-G128 KV cache. The standalone target is available with `DRAFTER=none`. Apply the setting when starting or restarting the recipe.

```bash
DRAFTER=mtp MI100_RECIPE=qwen4 MI100_CARDS=4 MI100_XGMI=on scripts/mi100-serve.sh restart
```

The launcher uses `int8_block_g128` KV, FP32 recurrent state, and automatic context sizing up to the model's 1,048,576-token limit. Its default GPU memory utilization is 0.92. It reserves 8 GiB of host RAM and budgets the pinned n-gram table and the runtime before assigning the remaining memory to CPU KV. The startup log reports the shared GPU KV pool separately from the limit on one request. On the four-card XGMI deployment the pool holds about 3.0 million logical tokens across all requests (3,035,131 with the host-embedding default below; 3,016,351 when it is disabled). Each request can use up to 1,048,576. [MI100 installation and API access](mi100-install.md)

Two startup defaults come from the 2026-12-06 pass ([ledger](surface_experiments_ledger.jsonl), `QWEN4_35B_C16_HOST_EMBEDDING_PAITON_PASS_20261206` and `QWEN4_35B_C16_STARTUP_WARMUP_PAITON_PASS_20261206`):

- `MI100_WARMUP=1`: after the server reports healthy, the launcher sends it one prompt longer than a prefill chunk before printing `warm-up running, log at .../warmup.log`. The first such prompt otherwise pays about 5.7 s of sparse-prefill kernel compilation. `MI100_WARMUP=0` skips it.
- `VLLM_GFX908_HOST_EMBED=1`: the INT8 input-embedding table (121 MiB per rank) is served from pinned host memory through a zero-copy view, returning its HBM footprint to the KV pool. Outputs are bit-identical (greedy 16/16, identical acceptance); at matched clock state W1 request time was 1.8% lower and the KV pool 0.6% larger. `VLLM_GFX908_HOST_EMBED=0` keeps it in HBM.

### gfx908 kernel defaults (2026-12-07)

The launcher enables the kernel stack validated in the 2026-12-07 optimization pass ([ledger](surface_experiments_ledger.jsonl), rows `QWEN4_35B_*_20261206/07`; [report](../mi100_decode_opt/qwen4_paiton_pass_kernels.md)). Each is on by default and has an environment switch that restores the previous kernel:

- QSA union sparse attention: one planner pass builds the union of each sixteen-query group's selected blocks with per-query masks, then one HIP kernel (int8-aiter `module_qsa_union`) dequantizes each int8 G128 K/V tile once and runs full MFMA tiles. `VLLM_QSA_UNION=0` restores the Triton split-K kernel; `VLLM_QSA_UNION_IMPL=flydsl` selects the bit-exact FlyDSL port of the attention and planner kernels.
- QSA indexer: the exact radix top-k replaces the bitonic selector (`VLLM_QSA_RADIX_TOPK=0` restores it) and the FlyDSL MFMA scorer replaces the Triton paged scorer (`VLLM_QSA_FLYDSL_SCORE=0`). The scorer is bit-identical to Triton on uniform row blocks and within one fp32 ulp where Triton takes its one-row path.
- Hyper-connections: the up-projection GEMM fuses the stream mix as its epilogue (`VLLM_HC_FUSED_UP_MIX=0` restores the separate kernels).
- Expert block: the down GEMM writes fp16 route values (`{"hy4_down_fp16": false}` in `ADDITIONAL_CONFIG` restores fp32) and the G128 activation quantizer runs the FlyDSL kernel, bit-identical to the Triton one (`{"hy4_flydsl_actquant": false}`).

On sixteen concurrent 40k-token prompts with 2k outputs, measured at the hot steady state (81–86 °C edge) under the 105 W cap: total completion 350 s (p95 356), prefill 222 s (2,950 tok/s aggregate, first token at 118 s median), decode 160 ms per step at 2.5 tokens per round (250 tok/s aggregate); the pre-pass baseline was 484 s (prefill 352 s, decode 170 ms per step). Greedy fixed outputs are identical to the pre-pass control; the quality gate (mixed media, tools, held-out, KLD vs bf16, long generations, anchored video) passes with one pre-existing exception documented in the report.

The recipe stays tensor-parallel by default. `QWEN4_EP=1` switches the 256 routed experts to expert parallelism (64 whole experts per card; the rest of the model keeps its TP4 layout), and `MI100_EP=auto` calibrates an uneven split per card before serving; see [Slow GPUs: uneven expert ownership](mi100-install.md#slow-gpus-uneven-expert-ownership). Expert parallelism needs `VLLM_QSA_UNION=0`: together with the union sparse-attention kernel it faults in the drafter's indexer on shared-prefix prefills (2026-12-07 bisect; the launcher refuses the combination). On sixteen concurrent 40k-token prompts the balanced split completed in 472 s against 484 s for the default at the same clock state, with prefill 2.7% and decode step time 1.8% lower and greedy outputs identical ([ledger](surface_experiments_ledger.jsonl), `QWEN4_35B_EP4_BALANCED_W6_W7_20261206`).

Boot time is dominated by the weight load, which is bound by this host's HDD-backed storage rather than the loader; see [the boot-time report](../mi100_decode_opt/qwen4_boot_time.md).

With separate prefixes, the four-card recipe served sixteen 155,744-token inputs with 1,024 output tokens each and zero preemptions. The same recipe also served sixteen requests sharing a native-length prefix. [Kernel profile and serving measurements](../mi100_decode_opt/qwen4_decode_fusion.md)

The server accepts ordinary text when a request supplies tools. If the model opens an automatic tool call, the recipe enforces the Qwen4 function header and argument delimiters.

## Serve without XGMI

Set `MI100_CARDS` to 1, 2, 3, or 4. The value selects the actual tensor-parallel size for both the target and DFlash2. Each profile uses one pipeline stage and serves up to 16 concurrent requests. The multi-GPU profiles route RCCL collectives through host memory with GPU peer transfers disabled, including on a host with physical XGMI links.

On one card, the launcher uses one DFlash2 proposal and schedules up to 2,208 tokens per batch. At C16, the 30 gated delta network layers need 1.875 GiB for two FP32 recurrent states per stream. Seven proposals would require 7.5 GiB for these states alone.

```bash
export MI100_RECIPE=qwen4 MI100_XGMI=off MI100_CARDS=3
scripts/mi100-serve.sh start
scripts/mi100-serve.sh status
scripts/mi100-serve.sh stop
```

On the first three-card start, the launcher prepares a TP3 layout of both trained checkpoints. It duplicates the KV head shared by two ranks and pads query heads, recurrent heads and expert groups. Every rank receives real heads and expert channels. The tokenizer, logical vocabulary, Engram lookup and vision encoder retain their trained values. Subsequent starts reuse the layouts.

Allow about 28 GiB of additional disk space for the three-rank target and draft, plus the serving loader’s own cache. The launcher writes the layouts beside the trained checkpoints when that directory is writable. With a read-only model mount, they go in the vLLM cache under `qwen4_tp3`. Set `QWEN4_TP3_CACHE_DIR` to select a different writable directory. Keep the trained checkpoints mounted while using the layouts.

### Measured no-XGMI capacity

All four profiles recovered the midpoint record at the API context limit and served sixteen independent requests with overlapping decode. The GPU KV pool is shared across requests. Host KV reflects memory available at startup. These measurements used MI100 cards with physical XGMI links and host-only RCCL transport for multi-GPU profiles.

| Tensor-parallel size | DFlash2 proposals | Maximum tokens per request | Shared GPU KV tokens | Independent C16 input per request | Host KV (GiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 447,744 | 449,690 | 3,952 | 4 |
| 2 | 7 | 1,048,576 | 2,145,362 | 16,128 | 4 |
| 3 | 7 | 1,048,576 | 2,220,332 | 16,128 | 4 |
| 4 | 7 | 1,048,576 | 3,063,302 | 16,128 | 3 |

Each concurrent request also generated 256 output tokens. The independent input column gives the tested length at C16. Each single-request input was 20 tokens below the reported maximum, leaving room for the answer.

On two separate four-card host-transport boots, automatic tool selection sometimes called the clock function for an airport lookup. Both boots scored 7/8 on the initial tool checks and 6/8 on each of three warm repeats. Named and required calls passed throughout. All four profiles passed the image, video, held-out text and long-answer checks. [Experiment ledger](surface_experiments_ledger.jsonl)
