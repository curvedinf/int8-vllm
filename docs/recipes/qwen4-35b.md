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

Open a new serving shell to use the pinned serving environment. Export `MODELS_DIR` with the same value used for training. The API model name is `qwen4-35b-a3b`.

```bash
MI100_RECIPE=qwen4 MI100_CARDS=4 MI100_XGMI=on scripts/mi100-serve.sh start
MI100_RECIPE=qwen4 scripts/mi100-serve.sh status
```

The default TP4/C16 recipe uses the INT8 PTQR DFlash2 drafter with seven speculative tokens and a limit of 8,192 scheduled tokens per batch. Set `DRAFTER=mtp` to use the released native MTP head. The native MTP loads the original BF16 weights in the target’s FP16 compute dtype. DFlash2 uses BF16 hidden states and its own INT8 block-G128 KV cache. The standalone target is available with `DRAFTER=none`. Apply the setting when starting or restarting the recipe.

```bash
DRAFTER=mtp MI100_RECIPE=qwen4 MI100_CARDS=4 MI100_XGMI=on scripts/mi100-serve.sh restart
```

The launcher uses `int8_block_g128` KV, FP32 recurrent state, and automatic context sizing up to the model's 1,048,576-token limit. Its default GPU memory utilization is 0.92. It reserves 8 GiB of host RAM and budgets the pinned n-gram table and the runtime before assigning the remaining memory to CPU KV. The startup log reports the shared GPU KV pool separately from the limit on one request. On the four-card XGMI deployment the pool holds 3,016,351 logical tokens across all requests. Each request can use up to 1,048,576. [MI100 installation and API access](mi100-install.md)

With separate prefixes, the four-card recipe served sixteen 155,744-token inputs with 1,024 output tokens each and zero preemptions. The same recipe also served sixteen requests sharing a native-length prefix. [Kernel profile and serving measurements](../mi100_decode_opt/qwen4_decode_fusion.md)

The server accepts ordinary text when a request supplies tools. If the model opens an automatic tool call, the recipe enforces the Qwen4 function header and argument delimiters.
