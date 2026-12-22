#!/usr/bin/env bash
# Muse Glimmer 1.5 30B INT4 (fractional_q4) with its INT4 DFlash-2 assistant,
# served with the checkpoint's numerics: no gfx908 INT8 lever touches it.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${VLLM_PYTHON:-$root/.venv/bin/python}"
model="${MODEL_DIR:-$HOME/models/Muse-Glimmer-1.5-30B-INT4}"
draft="${DRAFT_MODEL_DIR:-$HOME/models/Muse-Glimmer-1.5-30B-INT4-assistant}"
logs="${LOG_DIR:-$root/logs/serve_recipe_glimmer15}"
pid_file="$logs/server.pid"

launcher="$root/scripts/serve_recipe_glimmer15.sh"
served_name=muse-glimmer
recipe_label=GLIMMER15

# Every lever that would replace a published tensor or arithmetic with the
# gfx908 INT8 stack. A value that switches something on refuses the boot.
_glimmer15_lever_on() {
  local value="${1:-}"
  [[ -n "$value" && ! "$value" =~ ^(0|false|off|no)$ ]]
}

serve() {
  local tp="${TPS:-4}" pp="${MI100_PP_SIZE:-1}" load="${LOAD_FORMAT:-ais}" dps="${DPS:-1}"
  # LAYOUT names the two sizes (scripts/tp-layout.sh). tp4 (the default): every
  # layer's weights split four ways over XGMI, two all-reduces per row-parallel
  # layer. dp4: four whole-model replicas, no collective. tp2dp2: two replicas
  # of two-way TP. docs/gfx908_tp_layout_report.md has what each costs here
  # and why this recipe keeps tp4.
  if [[ -n "${LAYOUT:-}" ]]; then
    if ! read -r tp dps < <(source "$root/scripts/tp-layout.sh" && tp_layout_sizes "$LAYOUT"); then
      echo "glimmer15: LAYOUT=$LAYOUT is not one of $(source "$root/scripts/tp-layout.sh" && tp_layout_names)" >&2
      return 2
    fi
  fi
  local devices="${MI100_DEVICES:-0,1,2,3}" default_ar=1 lever
  if [[ "${MI100_XGMI:-on}" == off ]]; then
    default_ar=0
    export HSA_FORCE_FINE_GRAIN_PCIE="${HSA_FORCE_FINE_GRAIN_PCIE:-1}"
    # Four RCCL ranks need a fixed FP32 summation order across prefill
    # chunk sizes; the XGMI profile provides that order in custom AR.
    export VLLM_TP_AR_FP32="${VLLM_TP_AR_FP32:-gather}"
  else
    export VLLM_TP_CAR_MAX_BYTES="${VLLM_TP_CAR_MAX_BYTES:-67108864}"
    # A prefill chunk's all-reduces (2048 x 6656 BF16, 26 MiB) take the custom
    # all-reduce's BF16 kernel instead of the fp32 path (upcast, 52 MiB, downcast):
    # the same arithmetic bit for bit, 0.86 ms a call against 1.75. Decode messages
    # stay under 8 MiB and keep the fp32 path.
    export VLLM_TP_AR_OWN_DTYPE_MIN_BYTES="${VLLM_TP_AR_OWN_DTYPE_MIN_BYTES:-8388608}"
  fi
  for lever in VLLM_GFX908_INT8_EMBEDDING VLLM_GFX908_INT8_LM_HEAD \
    VLLM_GFX908_DF2_W8A8 VLLM_GFX908_DF2_CONV_I8 VLLM_GFX908_DF2_CODEBOOK_I8 \
    VLLM_GFX908_DF2_CTXKV_W8A8 VLLM_GFX908_RESIDUAL_INT8 VLLM_DECODE_INT8_INTERMEDIATES \
    VLLM_GFX908_O_PROJ_I8 VLLM_GFX908_DRAFT_GATED_I8 VLLM_MLP_CAR_INT8_GS32 \
    VLLM_GFX908_EAGER_EPILOGUE; do
    if _glimmer15_lever_on "${!lever:-}"; then
      echo "glimmer15: $lever=${!lever} would change the published numerics; unset it" >&2
      return 2
    fi
  done
  # The activation quantizer is the checkpoint's own (per-token INT8 fake
  # quant); the fork's lever selects a different one.
  if [[ -n "${VLLM_GFX908_ACT_QUANT:-}" ]]; then
    echo "glimmer15: VLLM_GFX908_ACT_QUANT is set; the checkpoint's quantizers are not selectable" >&2
    return 2
  fi
  if [[ ! -r "$model/config.json" ]]; then
    echo "Muse Glimmer 1.5 INT4 target checkpoint missing at $model" >&2
    return 1
  fi
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_PATH="${HIP_PATH:-/opt/rocm}"
  export PATH="$(dirname -- "$python"):$ROCM_PATH/bin:$PATH"
  export PYTHONPATH="$root/python_startup:$root:${AITER_DIR:-$root/../int8-aiter}${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export GPU_ARCHS=gfx908 PYTORCH_ROCM_ARCH=gfx908 VLLM_TARGET_DEVICE=rocm
  export FLYDSL_GPU_ARCH="${FLYDSL_GPU_ARCH:-gfx908}"
  export VLLM_AIS_REPACK_WINDOW_MB="${VLLM_AIS_REPACK_WINDOW_MB:-16}"
  # Prefill attention: the generic launch gives a program 16 rows (2 query
  # tokens at GQA 8:1), so every K/V tile is fetched (and, for the q4 global
  # layers, dequantized) once per query pair. 128 rows (16 tokens) is 3.3x
  # faster for the q4 kernel at every context and helps the BF16 one too.
  export VLLM_UA_PREFILL_BLOCKM="${VLLM_UA_PREFILL_BLOCKM:-128}"
  # The 39 sliding-window layers' attention at a verify batch (and their
  # prefill chunks) runs AITER's 2D kernel, whose default for that shape is one
  # stage: a program waits on every K and V page it loads. Three stages move
  # the loads under the arithmetic: the outputs are the default's bit for bit
  # and the call is 9% faster at the verify shape (ledger
  # GLIMMER15_EXCHANGE_ONE_COLLECTIVE_20261220).
  export AITER_UA_2D_STAGES="${AITER_UA_2D_STAGES:-3}"
  # A batch-shape invariant prefill (ledger
  # GLIMMER15_PREFILL_SHAPE_INVARIANT_20261222): a prompt continued
  # differently after a prefix-cache hit because its last partial block (79
  # of 21,967 tokens) is recomputed as a 79-token batch, and kernels chose
  # their summation shape from the batch the rows sat in. AITER's 2D kernel
  # for the 39 sliding-window layers ran 16-row programs under 256 query
  # tokens and 128-row programs above (the same rows 0.7 BF16 units apart):
  # AITER_UA_2D_BLOCKM pins the 128-row programs at every prefill batch
  # size, the verify-step config untouched; unset, AITER's own rule is back.
  # The others are code: the tile GEMM's split-K is Meta's shape-only split
  # on both GEMMs (6 at 79-128 rows, 1 at 1487 up before), and the q4 prefill
  # kernel a fixed 8 K/V segments (8 / 4 / 2 by the batch's query blocks
  # before).
  export AITER_UA_2D_BLOCKM="${AITER_UA_2D_BLOCKM:-128}"
  # The 39 sliding-window layers at a decode step (up to 8 query tokens a
  # sequence) take the fork's Triton unified kernel on its 3D split-KV path
  # with the window split over the segments. AITER's 2D kernel gives a
  # sequence's 2048-token window one program, 174 us a layer-call at any
  # context; the split takes 20-34 us, and an engine step is 6-7 ms shorter
  # from 2k up. Another summation order, within the rounding the un-split
  # kernel carries; 128 greedy tokens identical on 38 requests (ledger
  # GLIMMER15_SW_DECODE_SPLIT_20261221). VLLM_SW_DECODE_3D=0 keeps AITER.
  # The segments are a fixed 16 at every batch size (ledger
  # GLIMMER15_PREFILL_SHAPE_INVARIANT_20261222): the adaptive count (64 at
  # C1-C2, 32 at C4-C5, 16 at C8, 8 from C16) made a sequence's decode
  # rounding follow its company. 16 costs 8 us a layer-call at C1 and nothing
  # at C8; 32 is faster at C1-C4 and 50% slower at C16-C32.
  export VLLM_SW_DECODE_3D="${VLLM_SW_DECODE_3D:-1}"
  export VLLM_UA_3D_SPLIT_WINDOW="${VLLM_UA_3D_SPLIT_WINDOW:-1}"
  # In a batch that mixes decoding requests with another request's prefill
  # chunk, the decoders' rows (up to 8 query tokens a sequence) keep the
  # kernel path they take alone: the q4 layers split such a batch at 8 tokens
  # whatever this switch says, the 39 sliding-window layers behind it (their
  # rows to the 3D split above, the prefill's to AITER's 2D kernel). Without
  # it a decoder's attention moved with whatever else was scheduled in its
  # step. 0 keeps the whole batch on the prefill kernel.
  export VLLM_UA_MIXED_SPLIT="${VLLM_UA_MIXED_SPLIT:-8}"
  export HIP_VISIBLE_DEVICES="$devices" CUDA_VISIBLE_DEVICES="$devices"
  export VLLM_USE_V2_MODEL_RUNNER=1
  export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
  export VLLM_ROCM_USE_AITER_CUSTOM_AR="${VLLM_ROCM_USE_AITER_CUSTOM_AR:-0}"
  # The q4 K/V attention of the 13 global layers is the FlyDSL kernel
  # (int8-aiter aiter/ops/flydsl/kernels/gfx908_q4_gs32_attn.py): bit for bit
  # with the Triton kernel on the shapes it takes and faster on every one
  # (ledger GLIMMER15_Q4_ATTN_FLYDSL_20261220). The launcher falls back to
  # Triton for other shapes; VLLM_Q4_ATTN_FLYDSL=0 keeps Triton everywhere.
  export VLLM_Q4_ATTN_FLYDSL="${VLLM_Q4_ATTN_FLYDSL:-1}"
  # The decode step over those layers takes the same FlyDSL prefill kernel too,
  # with a fixed 128 K/V segments (ledger
  # GLIMMER15_Q4_DECODE_PREFILL_DEFAULT_20261222): the decode kernel does its
  # Q.K^T and P.V in 16-row MFMA chains and reads 37-46% longer a layer-call at
  # 110k-198k tokens at every concurrency. Another summation order (both kernels
  # 0.9-1.0 BF16 units from a float64 oracle); decode on the same K/V is bit for
  # bit reproducible. Below about 4k tokens it costs instead (C32 at 300 tokens:
  # 305 -> 831 us a layer-call). VLLM_Q4_DECODE_PREFILL=0 keeps the decode kernel.
  export VLLM_Q4_DECODE_PREFILL="${VLLM_Q4_DECODE_PREFILL:-1}"
  # Mixed prefill + decode (ledger GLIMMER15_MIXED_PREFILL_POLICY_20261221): a
  # prefill chunk that shares the cards with decoding requests is bounded to
  # 512 tokens and goes out every 8th step, so the decoders get pure decode
  # steps between it. Without it a decoding stream gets one step a prefill
  # chunk. Decoding streams run 12-13x faster while a cold prefill lands (0.7
  # -> 8.5-10 tok/s a stream) and the arriving prefill takes about 1.6x longer
  # (84.6 -> 135.6 s for 110k); where the streams finish inside a long prefill
  # both sides win (a 183k prefill 177 -> 163 s). Bulk chunks again:
  # VLLM_GFX908_MIXED_PREFILL_TOKENS=2048 VLLM_GFX908_MIXED_PREFILL_INTERVAL=1
  export VLLM_GFX908_MIXED_PREFILL_TOKENS="${VLLM_GFX908_MIXED_PREFILL_TOKENS:-512}"
  export VLLM_GFX908_MIXED_PREFILL_INTERVAL="${VLLM_GFX908_MIXED_PREFILL_INTERVAL:-8}"
  # The skip list takes bare layer kinds, one token each: the published
  # checkpoint keeps its 39 sliding-window layers in BF16 with a 2048 window
  # and quantizes only the 13 global layers. (Quoted as a JSON array the flag
  # is one literal string that matches no layer, and every layer gets q4 K/V
  # without a window.)
  # A set-but-empty VLLM_API_KEY serves without authentication; only an
  # unset variable falls back to LLAMA_API_KEY or an explicit key file.
  if [[ ! ${VLLM_API_KEY+x} ]]; then
    if [[ -n "${LLAMA_API_KEY:-}" ]]; then
      VLLM_API_KEY="$LLAMA_API_KEY"
    elif [[ -n "${API_KEY_FILE:-}" ]]; then
      VLLM_API_KEY="$(tr -d '\r\n' <"$API_KEY_FILE")"
    fi
  fi
  export VLLM_API_KEY
  echo "glimmer15 numeric contract: fractional_q4_w4a8 target (packed uint4 + FP16 scale/offset, per-token INT8 activation fake quant, BF16 GEMM); fractional_q4 W4A16 draft; KV q4_gs32_zpf16 on the 13 global layers and BF16 on the 39 sliding-window layers and the draft; packed Q4_1/Q8_0 vision; no gfx908 INT8 lever; TP=$tp DP=$dps PP=$pp XGMI=${MI100_XGMI:-on}" >&2
  source "$root/scripts/mi100-cpu-map.sh"
  if [[ "${VLLM_Q4_DECODE_PREFILL:-0}" == 1 && "${VLLM_Q4_ATTN_FLYDSL:-0}" == 1 ]]; then
    echo "glimmer15 decode q4 attention: the FlyDSL prefill kernel, 128 K/V segments" >&2
  else
    echo "glimmer15 decode q4 attention: the FlyDSL decode kernel" >&2
  fi
  if [[ "${AITER_UA_2D_BLOCKM:-0}" == 128 && "${VLLM_UA_MIXED_SPLIT:-0}" == 8 ]]; then
    echo "glimmer15 prefill: one summation shape at every batch size (GEMM split by shape; q4 prefill 8 K/V segments; window AITER 128-row programs; window decode 16 K/V segments; mixed batches split at 8 tokens)" >&2
  else
    echo "glimmer15 prefill: AITER_UA_2D_BLOCKM=${AITER_UA_2D_BLOCKM:-unset} VLLM_UA_MIXED_SPLIT=${VLLM_UA_MIXED_SPLIT:-unset}: a prompt's rows depend on their batch" >&2
  fi
  local mm_limit='{"image":4,"video":0}' spec
  local -a args=(
    -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$served_name" default
    "${cpu_bind_args[@]}"
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}"
    --tensor-parallel-size "$tp" --pipeline-parallel-size "$pp" --data-parallel-size "$dps"
    --dtype bfloat16 --load-format "$load"
    --kv-cache-dtype q4_gs32_zpf16 --kv-cache-dtype-skip-layers sliding_window
    --max-model-len "${MAXLEN:-1048576}" --max-num-seqs "${C:-32}"
    --max-num-batched-tokens "${MNBT:-2048}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}"
    --mm-encoder-tp-mode data --limit-mm-per-prompt "${MM_LIMIT:-$mm_limit}"
    --generation-config auto --enable-auto-tool-choice
    --tool-call-parser muse --reasoning-parser muse
  )
  if [[ "${SPEC:-1}" == 1 ]]; then
    if [[ ! -r "$draft/config.json" ]]; then
      echo "Muse Glimmer 1.5 INT4 DFlash-2 checkpoint missing at $draft" >&2
      return 1
    fi
    # NS=7 by default, one value for every concurrency (the owner's choice,
    # 2026-12-21; never NS by batch size). Chosen at C8 on the recipe's real
    # text under its sampling, per stream: at NS 3 / 7, W1 (agent-steady) reads
    # 36.8 / 29.1 tok/s and 22k / 110k / 198k contexts 31 / 20, 24 / 16, 17 / 11;
    # W2 (cold 2k prompts whose continuations stay acceptable deep into the
    # block) 31.7 / 38.3. NS=3 decodes ordinary prose faster; the longer draft
    # is kept for the workloads that take it. NS=4/5/6/15 read below both
    # (ledger GLIMMER15_NS_AT_C8_20261221).
    spec="$("$python" - "$draft" "${NS:-7}" <<'PY'
import json, sys
# The assistant stores a BF16 KV cache on every layer: it never inherits the
# target's quantized cache.
print(json.dumps(dict(method="dflash", model=sys.argv[1],
                      num_speculative_tokens=int(sys.argv[2]),
                      kv_cache_dtype="bfloat16")))
PY
)"
    args+=(--speculative-config "$spec")
  fi
  [[ "${AR:-$default_ar}" == 1 ]] || args+=(--disable-custom-all-reduce)
  [[ "${EAGER:-0}" == 0 ]] || args+=(--enforce-eager)
  [[ -z "${COMPILATION_CONFIG:-}" ]] || args+=(--compilation-config "$COMPILATION_CONFIG")
  local -a launch=()
  if [[ "${ROCPROF:-0}" == 1 ]]; then
    # rocprofv3 boot (the Flint recipe's switch): kernel dispatch trace of
    # the whole process tree, graph replays traced individually; CSV is
    # written incrementally. ROCPROF_PERIOD=start:length:repeat in seconds
    # keeps the boot untraced: tracing during the weight load wedges the
    # workers.
    local pdir="${ROCPROF_DIR:-$logs/rocprof}"
    mkdir -p "$pdir"
    local -a period=()
    [[ -z "${ROCPROF_PERIOD:-}" ]] || period=(--collection-period "$ROCPROF_PERIOD")
    launch=(rocprofv3 --kernel-trace -f csv -d "$pdir" "${period[@]}" --)
  fi
  exec "${launch[@]}" "$python" "${args[@]}" "$@"
}

source "$root/scripts/mi100-recipe-lifecycle.sh"
