#!/usr/bin/env bash
# Official Flint 1.1 W4A8 recipe; peer script to
# serve_recipe_qwen38.sh / serve_recipe_bolt.sh / serve_recipe_inkling2mini.sh.
#
# Stack (see docs/recipes/flint.md):
#   - target: Flint 1.1 int4 weights in the fork's W4A8 G128 layout
#     (<models>/Flint-1.1-W4A8-G128), quantized from the BF16 checkpoint
#     RecursiveSI/flint-v1.1 by scripts/convert_flint_bf16_to_w4a8.py (the
#     basis for a PTQR rung).
#     quant_method hy4_neuqi: HY4Linear dense projections and HY4Experts
#     routed experts (int4 weights, fp16 scale/zero per 128-group, int8
#     activations), the same kernels as the Inkling 2 Mini and HY4 models.
#   - no draft yet: SPEC=0. The GPTQ DFlash2 draft below was trained against
#     the Flint 1.0 target; SPEC=1 keeps it available for bisection only.
#   - AITER unified attention, vLLM CUSTOM all-reduce
#   - int8_block_g128 KV
#   - TP4 / C12 (twelve concurrent sequences)
#   - 512k per-request cap (Flint announcement; card recommends <=256k)
set -euo pipefail

# int8-only contract: no lever may select a 16-bit KV dtype.
for _kv in "${KV_DTYPE:-}" "${DRAFT_KV_DTYPE:-}"; do
  if [[ -n "${_kv}" && "${_kv}" != int8* ]]; then
    echo "refusing non-int8 KV dtype '${_kv}': this fork is int8-only" >&2
    exit 2
  fi
done
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${HOME}/models/Flint-1.1-W4A8-G128}"  # converted Flint 1.1 int4 (basis for a PTQR rung)
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:-${HOME}/models/flint-dflash2-ptqr-r1-int8}"  # Flint 1.0 pair; SPEC=1 only
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/serve_recipe_flint}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8020}"
mkdir -p "${LOG_DIR}"
PID_FILE="${LOG_DIR}/supervisor.pid"

alive() {
  [[ -r "${PID_FILE}" ]] || return 1
  local pid argument previous=''
  pid="$(cat "${PID_FILE}")"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/${pid}/cmdline" ]] || return 1
  while IFS= read -r -d '' argument; do
    if [[ "$previous" == */serve_recipe_flint.sh || "$previous" == serve_recipe_flint.sh ]]; then
      [[ "$argument" == supervise ]] && return 0
    fi
    previous="$argument"
  done < "/proc/${pid}/cmdline"
  return 1
}

serve() {
  # A set-but-empty VLLM_API_KEY serves without authentication; only an
  # unset variable falls back to LLAMA_API_KEY or the key file.
  if [[ -z "${VLLM_API_KEY+x}" ]]; then
    export VLLM_API_KEY="${LLAMA_API_KEY:-}"
    if [[ -z "${VLLM_API_KEY}" ]]; then
      local key_file="${API_KEY_FILE:-/etc/llama/llama-api.key}"
      [[ -r "$key_file" ]] || { echo "Cannot read API key file: $key_file" >&2; return 1; }
      VLLM_API_KEY="$(tr -d '\r\n' < "$key_file")"
      [[ -n "${VLLM_API_KEY}" ]] || { echo 'API key is empty' >&2; return 1; }
    fi
  fi
  export VLLM_API_KEY
  export PATH="/opt/rocm/bin:${ROOT_DIR}/.venv/bin:${PATH}"
  export PYTHONPATH="${ROOT_DIR}/python_startup:${ROOT_DIR}:${ROOT_DIR}/../int8-aiter:${PYTHONPATH:-}"
  export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
  export GPU_ARCHS=gfx908 PYTORCH_ROCM_ARCH=gfx908 VLLM_TARGET_DEVICE=rocm
  export HIP_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}" CUDA_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}"
  export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
  # vLLM CUSTOM all-reduce is the measured fastest on this mesh; AITER CAR is
  # coherent and remains available via VLLM_ROCM_USE_AITER_CUSTOM_AR=1.
  export VLLM_ROCM_USE_AITER_CUSTOM_AR="${VLLM_ROCM_USE_AITER_CUSTOM_AR:-0}"
  # Fused round-to-nearest activation quant (quality default, see
  # INT8_AUDIT_RESULTS.md).
  export VLLM_GFX908_ACT_QUANT=round
  # Prefill attention: the generic 2D path defaults to BLOCK_M=16 (2 query
  # tokens per CTA at GQA 8:1), which measures 2.85k tok/s at the 2048-token
  # chunk shape. BLOCK_M=128 (16 tokens/CTA) measures 4.73k tok/s (-40%);
  # warps/stages/tile stay at their measured-optimal defaults.
  export VLLM_UA_PREFILL_BLOCKM="${VLLM_UA_PREFILL_BLOCKM:-128}"
  # Unified-attention single-group block-g128: keep K/V int8 through both
  # dots (2x the MI100 matrix rate). Both levers default ON: the whole
  # forward has no float matmuls left.
  export VLLM_G8_INT8_DOT="${VLLM_G8_INT8_DOT:-1}"
  export VLLM_G8_INT8_PV="${VLLM_G8_INT8_PV:-1}"
  export VLLM_G8_INT8_DOT_CAUSAL="${VLLM_G8_INT8_DOT_CAUSAL:-1}"
  # The shared expert's side stream served the GPTQ fused expert gather; the
  # HY4 expert path has no such epilogue, so the per-block stream is off.
  export VLLM_GFX908_SHARED_OVERLAP="${VLLM_GFX908_SHARED_OVERLAP:-0}"
  # Direct FS->GPU weight loading through AMD Infinity Storage (per-rank
  # repack cache written on first boot). VLLM_FS_GPU=0 is the plain
  # safetensors fallback.
  export VLLM_FS_GPU="${VLLM_FS_GPU:-auto}"
  # Flint's checkpoint documents 262,144 but is released with 512k support
  # (recursive.com announcement; card recommends staying <=256k). The guard
  # must be lifted for --max-model-len > the config's max_position_embeddings;
  # the rope tables are extended to the runtime length in the model code.
  export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
  export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_P2P_DISABLE=0 NCCL_DMABUF_ENABLE=0
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

  local spec
  local additional
  additional="$("${ROOT_DIR}/.venv/bin/python" - "${ADDITIONAL_CONFIG:-}" <<'PY'
import json, sys
# HY4 GEMM options shared with the Inkling recipe: unsplit packet GEMMs
# store fp16 directly instead of rounding an fp32 accumulator.
config = dict(hy4_direct_fp16_output=True)
config.update(json.loads(sys.argv[1] or "{}"))
print(json.dumps(config))
PY
)"
  # KSDRAFT: swap the DFlash2 draft for a ksdraft export (KSDRAFT_DIR) using
  # the custom speculator; default remains the recipe's DFlash2 draft.
  if [[ "${SPEC_METHOD:-dflash}" == "ksdraft" ]]; then
    if [[ -z "${KSDRAFT_DIR:-}" ]]; then
      echo 'SPEC_METHOD=ksdraft requires KSDRAFT_DIR=<export dir>' >&2
      return 2
    fi
    spec="$("${ROOT_DIR}/.venv/bin/python" -c 'import json,sys; print(json.dumps(dict(method="ksdraft",model=sys.argv[1],num_speculative_tokens=int(sys.argv[2]))))' "${KSDRAFT_DIR}" "${NS:-7}")"
  else
    # DRAFT_KV_DTYPE lets the draft's KV layout differ from the target's
    # (phase-3 decision lever); default mirrors KV_DTYPE.
    spec="$("${ROOT_DIR}/.venv/bin/python" -c 'import json,sys; print(json.dumps(dict(method="dflash",model=sys.argv[1],num_speculative_tokens=int(sys.argv[2]),kv_cache_dtype=sys.argv[3])))' "$DRAFT_MODEL_DIR" "${NS:-7}" "${DRAFT_KV_DTYPE:-${KV_DTYPE:-int8_block_g128}}")"
  fi
  # Phase-1 isolation (docs/recipes/optimization_procedure.md section 4):
  # synthetic rejection at zero rates keeps the draft forward and the
  # C*(NS+1) verify batch intact while accepting nothing, so step time is
  # measured with acceptance pinned at 1. Never a production setting.
  if [[ "${FORCE_REJECT:-0}" == "1" ]]; then
    spec="$("${ROOT_DIR}/.venv/bin/python" -c 'import json,sys; d=json.loads(sys.argv[1]); d["rejection_sample_method"]="synthetic"; d["synthetic_acceptance_rates"]=[0.0]*int(d["num_speculative_tokens"]); print(json.dumps(d))' "$spec")"
  fi
  source "$ROOT_DIR/scripts/mi100-cpu-map.sh"
  local args=(
    -m vllm.entrypoints.openai.api_server
    "${cpu_bind_args[@]}"
    --model "$MODEL_DIR" --served-model-name flint
    --host "$HOST" --port "$PORT"
    --pipeline-parallel-size "${MI100_PP_SIZE:-1}" --tensor-parallel-size "${TPS:-4}"
    --max-num-seqs "${C:-12}"
    # DTYPE=bfloat16 serves the unquantized BF16 checkpoint as a reference.
    --dtype "${DTYPE:-float16}"
    --max-model-len "${MAXLEN:-524288}"
    --max-num-batched-tokens "${MNBT:-2048}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}"
    --additional-config "$additional"
    # int8 KV on target and draft (bf16 is banned by int8-first). Recipe
    # default is int8_block_g128 (int8 data + one fp16 scale per 128-dim
    # group, 16-byte-aligned rows since 2026-11-12). int8_per_token_head is
    # the rollback lever (per-token-head scale, group = head_dim).
    --kv-cache-dtype "${KV_DTYPE:-int8_block_g128}"
    # Flint's own reasoning parser: the template's <think>…</think> blocks
    # are optional. Plain answers and direct calls start in content.
    --reasoning-parser "${REASONING_PARSER:-flint}"
    --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20}'
  )
  if [[ "${AR:-1}" == 0 ]]; then args+=(--disable-custom-all-reduce); fi
  # SPEC=0 (default) serves the target alone. SPEC=1 adds the Flint 1.0
  # DFlash2 draft: diagnostic bisection only until a 1.1 draft exists.
  if [[ "${SPEC:-0}" == "1" ]]; then
    args+=(--speculative-config "$spec")
  fi
  # Flint's tool preamble defines the GLM-4.7 XML call format
  # (<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>)
  # and <|observation|><tool_response> replies. The `flint` parser is that
  # format plus Recursive's serving-kit grammar: every request with tools is
  # constrained by the `flint` structural tag (protocol markers and foreign
  # harness dialects out of free text, calls only in Flint's envelope, at
  # least one for tool_choice=required, one total when parallel_tool_calls is
  # false). `--tool-strict-level function` is that kit default made explicit.
  # TOOLPARSER="" boots without tool calling.
  local toolparser="${TOOLPARSER-flint}"
  if [[ -n "$toolparser" ]]; then
    args+=(--enable-auto-tool-choice --tool-call-parser "$toolparser"
           --tool-strict-level "${TOOL_STRICT_LEVEL:-function}")
  fi
  if [[ -n "${PROFILE_DIR:-}" ]]; then
    # torch-profiler diagnostic boot: exposes /start_profile + /stop_profile.
    args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFILE_DIR}\"}")
  fi
  # Mamba prefix-cache mode lever (FlashStates-style recurrent-state reuse).
  # "align" turns on MambaManager's checkpoint machinery so a prefix hit can
  # restore the recurrent state instead of rebuilding it.
  # Default on: without it mamba groups never cache and a warm prefix hit
  # rebuilds the recurrent state (warm TTFT 1165ms vs 391ms for a miss).
  export MAMBA_MODE="${MAMBA_MODE:-align}"
  if [[ -n "${MAMBA_MODE}" ]]; then
    args+=(--mamba-cache-mode "${MAMBA_MODE}")
  fi
  # Mamba group block size. It must exceed the prefix hash unit (64) for
  # partial (sub-block) Mamba hits, i.e. for a warm hit to resume at 64-token
  # granularity instead of a 128-token boundary.
  if [[ -n "${MAMBA_BLOCK:-}" ]]; then
    args+=(--mamba-block-size "${MAMBA_BLOCK}")
  fi
  # Prefix hash unit. Must stay below the Mamba kernel block size (64) for
  # partial (sub-block) Mamba hits -> warm hits resume at this granularity.
  if [[ -n "${MATCH_UNIT:-}" ]]; then
    args+=(--prefix-match-unit "${MATCH_UNIT}")
  fi
  # Async-scheduling A/B lever (None=default). 0 forces sync, 1 forces on.
  if [[ "${ASYNC_SCHED:-}" == "0" ]]; then
    args+=(--no-async-scheduling)
  elif [[ "${ASYNC_SCHED:-}" == "1" ]]; then
    args+=(--async-scheduling)
  fi
  # Batch-sharded sampling: each rank runs the int8 head only for the rows it
  # owns and an all-to-all exchanges vocab shards, replacing the per-step
  # full-vocab logits all-gather. Requires compute_logits_local (Flint has it).
  if [[ "${BATCH_SHARDED:-0}" == "1" ]]; then
    args+=(--enable-batch-sharded-sampling)
  fi
  if [[ "${EAGER:-0}" == 1 ]]; then
    args+=(--enforce-eager)
  else
    # FULL_DECODE_ONLY graphs; the HY4 expert path is capture-safe. Without a
    # draft a decode step schedules C tokens, so the capture sizes follow C.
    local sizes="${CUDAGRAPH_SIZES:-$([[ "${SPEC:-0}" == 1 ]] && echo 16,32,48,64,96,128 || echo 1,2,4,8,12)}"
    args+=(--compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[${sizes}]}")
  fi
  local _launch=()
  if [[ "${ROCPROF:-0}" == "1" ]]; then
    # rocprofv3 boot: kernel dispatch trace for whole-process-tree (graphs
    # included; HIP graph replay dispatches are traced individually). CSV is
    # written incrementally so a SIGTERM stop still leaves usable data.
    local _pdir="${ROCPROF_DIR:-${LOG_DIR}/rocprof}"
    mkdir -p "$_pdir"
    local _period=()
    if [[ -n "${ROCPROF_PERIOD:-}" ]]; then
      # e.g. ROCPROF_PERIOD=420:90:0 -> collect from t=420s for 90s, once.
      # Keeps boot untraced (tracing during weight load wedges the workers).
      _period=(--collection-period "${ROCPROF_PERIOD}")
    fi
    _launch=(rocprofv3 --kernel-trace -f csv -d "$_pdir" "${_period[@]}" --)
  fi
  "${_launch[@]}" "${ROOT_DIR}/.venv/bin/python" "${args[@]}" "$@" &
  child=$!
  wait "$child"
}

case "${1:-status}" in
  supervise)
    if alive; then echo 'Flint supervisor is already running' >&2; exit 1; fi
    echo "$$" > "$PID_FILE"
    child=''
    trap 'if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi; rm -f "$PID_FILE"; exit' TERM INT
    trap 'rm -f "$PID_FILE"' EXIT
    serve
    ;;
  start)
    if alive; then echo 'Flint supervisor is already running'; exit 0; fi
    nohup setsid bash "$0" supervise "$@" >> "${LOG_DIR}/server.log" 2>&1 < /dev/null &
    for _ in $(seq 1 100); do
      if alive; then
        echo "Flint starting; log: ${LOG_DIR}/server.log"
        exit 0
      fi
      sleep 0.1
    done
    echo "Flint supervisor failed to start; see ${LOG_DIR}/server.log" >&2
    exit 1
    ;;
  stop)
    if alive; then
      pid="$(cat "$PID_FILE")"
      if [[ "$(ps -o pgid= -p "$pid" | tr -d ' ')" == "$pid" ]]; then
        kill -TERM -- "-$pid"
      else
        kill -TERM "$pid"
      fi
      for _ in $(seq 1 180); do alive || break; sleep 1; done
      if alive; then
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        for _ in $(seq 1 30); do alive || break; sleep 1; done
      fi
      if alive; then echo 'Supervisor has not exited' >&2; exit 1; fi
    fi
    ;;
  restart) bash "$0" stop; bash "$0" start ;;
  status)
    if alive; then
      echo "Flint supervisor running (PID $(cat "$PID_FILE"))"
      curl --fail --silent --show-error --max-time 3 "http://${HOST}:${PORT}/health"
    else echo 'Flint stopped'; exit 1; fi
    ;;
  *) echo "Usage: $0 {start|stop|restart|status|supervise}" >&2; exit 2 ;;
esac
