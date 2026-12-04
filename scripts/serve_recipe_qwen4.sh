#!/usr/bin/env bash
# Qwen4-35B-A3B W4A8 PTQR on MI100.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launcher="$root/scripts/serve_recipe_qwen4.sh"
served_name=qwen4-35b-a3b
recipe_label=Qwen4-35B-A3B
python="${VLLM_PYTHON:-$root/.venv/bin/python}"
model="${MODEL_DIR:-${MODELS_DIR:-$HOME/models}/Qwen4-35B-A3B-PTQR-W4A8-G128-r2}"
logs="${LOG_DIR:-$root/logs/serve_recipe_qwen4}"
pid_file="$logs/server.pid"

serve() {
  if [[ ! -r "$model/model.safetensors.index.json" || ! -r "$model/ptqr.json" ||
        ! -r "$model/engram.json" || ! -r "$model/vision.json" ]]; then
    echo "Missing Qwen4 PTQR export at $model. Build it with scripts/ptqr_qwen4.py." >&2
    return 1
  fi
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_PATH="${HIP_PATH:-/opt/rocm}"
  export PATH="$(dirname -- "$python"):$ROCM_PATH/bin:$PATH"
  export PYTHONPATH="$root/python_startup:$root:${AITER_DIR:-$root/../int8-aiter}${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTORCH_ROCM_ARCH=gfx908 GPU_ARCHS=gfx908 VLLM_TARGET_DEVICE=rocm
  export HIP_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}" CUDA_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}"
  export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
  export VLLM_ROCM_USE_AITER_CUSTOM_AR=0 VLLM_GFX908_ACT_QUANT=round
  export VLLM_TP_CAR_MAX_BYTES="${VLLM_TP_CAR_MAX_BYTES:-67108864}"
  export VLLM_AIS_REPACK_WINDOW_MB="${VLLM_AIS_REPACK_WINDOW_MB:-2}"
  if [[ ! ${VLLM_API_KEY+x} && -n "${API_KEY_FILE:-}" ]]; then
    VLLM_API_KEY="$(tr -d '\r\n' <"$API_KEY_FILE")"
    export VLLM_API_KEY
  fi
  source "$root/scripts/mi100-cpu-map.sh"
  local host_kv_gib runtime_gib
  # The C16 runner, including a native-length request, needs its own allowance
  # in addition to the pinned n-gram table and the machine-wide RAM reserve.
  runtime_gib="$("$python" -S -c 'import json, math, sys
with open(sys.argv[1]) as source:
    table_bytes = json.load(source)["ngram_storage_bytes"]
runtime = float(sys.argv[2])
if not 0 <= runtime < math.inf or table_bytes < 1:
    sys.exit("Invalid runtime allowance or n-gram table size")
print(runtime + math.ceil(table_bytes / 2**30))' "$model/ptqr.json" "${QWEN4_HOST_RUNTIME_GIB:-16}")"
  host_kv_gib="$("$python" -S "$root/scripts/mi100_host_kv.py" \
    --ram-reserve-gib "${QWEN4_HOST_RAM_RESERVE_GIB:-8}" \
    --runtime-gib "$runtime_gib" \
    --host-kv-gib "${QWEN4_HOST_KV_GIB:-auto}")"
  local -a args=(
    -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$served_name"
    "${cpu_bind_args[@]}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}"
    --tensor-parallel-size "${TPS:-4}" --max-num-seqs "${C:-16}"
    --max-model-len "${MAXLEN:-auto}" --max-num-batched-tokens "${MNBT:-4096}"
    --block-size "${BLOCK_SIZE:-16}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}"
    --mm-encoder-tp-mode data --dtype float16 --kv-cache-dtype int8_block_g128 --mamba-ssm-cache-dtype float32
    --load-format "${LOAD_FORMAT:-auto}" --engram-config '{"cpu_offload":true}'
    --trust-remote-code --tokenizer-mode qwen4 --reasoning-parser qwen4
    --enable-auto-tool-choice --tool-call-parser qwen4 --tool-strict-level function
    --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20}'
  )
  local alloc_conf="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_HIP_ALLOC_CONF:-}}}"
  if [[ "$alloc_conf" != *pinned_max_round_threshold_mb:* ]]; then
    export PYTORCH_ALLOC_CONF="${alloc_conf:+$alloc_conf,}pinned_max_round_threshold_mb:16"
  fi
  if (( host_kv_gib > 0 )); then
    args+=(--kv-offloading-backend native --kv-offloading-size "$host_kv_gib")
  fi
  if [[ -n "${ADDITIONAL_CONFIG:-}" ]]; then
    args+=(--additional-config "$ADDITIONAL_CONFIG")
  fi
  if [[ "${EAGER:-0}" == 1 ]]; then
    args+=(--enforce-eager)
  else
    args+=(--compilation-config "${COMPILATION_CONFIG:-$graph}")
  fi
  exec "$python" "${args[@]}" "$@"
}

graph='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16]}'
source "$root/scripts/mi100-recipe-lifecycle.sh"
