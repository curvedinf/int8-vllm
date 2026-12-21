#!/usr/bin/env bash
# Inkling-2-Mini PTQR W4A8 on four MI100s.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launcher="$root/scripts/serve_recipe_inkling2mini.sh"
served_name=inkling-2-mini
recipe_label=Inkling-2-Mini
python="${VLLM_PYTHON:-$root/.venv/bin/python}"
models="${MODELS_DIR:-$HOME/models}"
model="${MODEL_DIR:-$models/Inkling-2-Mini-PTQR-W4A8-Vision-PTQR-INT8-r2}"
if [[ -z "${MODEL_DIR:-}" && ! -r "$model/model.safetensors.index.json" ]]; then
  model="$models/Inkling-2-Mini-PTQR-W4A8-G128"
fi
logs="${LOG_DIR:-$root/logs/serve_recipe_inkling2mini}"
pid_file="$logs/server.pid"

serve() {
  if [[ ! -r "$model/model.safetensors.index.json" ]]; then
    echo "Inkling-2-Mini checkpoint missing at $model" >&2
    return 1
  fi
  if [[ "${INKLING_WARM_CHECKPOINT:-0}" == 1 ]]; then
    "$python" -S "$root/scripts/warm_hy4_engram.py" "$model" --checkpoint --auto \
      --workers 1 --threshold-ms 1
  fi
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_PATH="${HIP_PATH:-/opt/rocm}"
  export PATH="$(dirname -- "$python"):$ROCM_PATH/bin:$PATH"
  export PYTHONPATH="$root/python_startup:$root:${AITER_DIR:-$root/../int8-aiter}${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export GPU_ARCHS=gfx908 PYTORCH_ROCM_ARCH=gfx908 VLLM_TARGET_DEVICE=rocm
  export HIP_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}" CUDA_VISIBLE_DEVICES="${MI100_DEVICES:-0,1,2,3}"
  export FLYDSL_GPU_ARCH=gfx908 VLLM_USE_V2_MODEL_RUNNER=1
  export VLLM_GFX908_MIXED_PREFILL_TOKENS="${VLLM_GFX908_MIXED_PREFILL_TOKENS:-1024}"
  export VLLM_AIS_REPACK_WINDOW_MB="${VLLM_AIS_REPACK_WINDOW_MB:-2}"
  export VLLM_OFFLOAD_ASYNC_CLASSIC_STORES="${VLLM_OFFLOAD_ASYNC_CLASSIC_STORES:-1}"
  export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
  export VLLM_ROCM_USE_AITER_CUSTOM_AR="${VLLM_ROCM_USE_AITER_CUSTOM_AR:-0}"
  # A set-but-empty VLLM_API_KEY serves without authentication; the key
  # file is only read when the variable is unset.
  if [[ ! ${VLLM_API_KEY+x} && -n "${API_KEY_FILE:-}" ]]; then
    VLLM_API_KEY="$(tr -d '\r\n' <"$API_KEY_FILE")"
    export VLLM_API_KEY
  else
    export VLLM_API_KEY
  fi
  source "$root/scripts/mi100-cpu-map.sh"
  if [[ -n "${MI100_CPU_MAP:-}" ]]; then
    # Workers are bound through --numa-bind. Once they exist, the API server
    # and engine core move to the first free cores (numa_utils.apply_cpu_affinity);
    # left to the scheduler they share a rank's cores and slow its launches.
    # Disjoint sets, eight for the API server and twelve for the engine core:
    # the API server tokenizes long prompts while the engine core schedules,
    # and sharing four cores slowed admission.
    local api_cpus="${MI100_PARENT_CPUS:-$("$python" -S "$root/scripts/mi100_cpu_map.py" --parent 8 0 2>/dev/null || true)}"
    local core_cpus="${MI100_ENGINE_CORE_CPUS:-$("$python" -S "$root/scripts/mi100_cpu_map.py" --parent 12 8 2>/dev/null || true)}"
    if [[ -n "$api_cpus" && "$api_cpus" != none ]]; then
      export VLLM_API_SERVER_CPUS="${VLLM_API_SERVER_CPUS:-$api_cpus}"
      export VLLM_ENGINE_CORE_CPUS="${VLLM_ENGINE_CORE_CPUS:-$core_cpus}"
    elif [[ "$api_cpus" == none ]]; then
      export MI100_PARENT_CPUS=none
    fi
  fi
  # DSpark is the recipe default. SPEC_METHOD=dflash serves the PTQR int8
  # GS128 export of the stock incoai/Inkling-2-Mini-DFlash2 drafter instead
  # (scripts/ptqr_*_inkling_*); DRAFT_MODEL_DIR overrides either checkpoint
  # (the stock bf16 DFlash2 dir works as is).
  local spec_method="${SPEC_METHOD:-dspark}"
  case "$spec_method" in
    dspark) local draft_file=mtp.safetensors ;;
    dflash) local draft_file=model.safetensors ;;
    *) echo "SPEC_METHOD must be dspark or dflash; got '$spec_method'" >&2; return 2 ;;
  esac
  local draft="${DRAFT_MODEL_DIR:-$models/Inkling-2-Mini-DSpark-PTQR-W8A8-G128-r2}"
  if [[ "$spec_method" == dflash ]]; then draft="${DRAFT_MODEL_DIR:-$models/Inkling-2-Mini-DFlash2-PTQR-W8A8-GS128-r1}"; fi
  if [[ "$spec_method" == dspark && -z "${DRAFT_MODEL_DIR:-}" && ! -r "$draft/mtp.safetensors" ]]; then
    draft="$models/Inkling-2-Mini-source"
  fi
  local use_draft=0
  if [[ -n "${DRAFT_MODEL_DIR:-}" || -r "$draft/$draft_file" ]]; then use_draft=1; fi
  local runtime_gib=14
  if [[ "${MI100_XGMI:-on}" == off ]]; then runtime_gib=18; fi
  # The native draft and its verification graphs increase the TP4 host footprint.
  if [[ "${SPEC:-$use_draft}" == 1 ]]; then runtime_gib=$((runtime_gib + 6)); fi
  local host_kv_gib
  host_kv_gib="$("$python" -S -m scripts.mi100_host_kv \
    --ram-reserve-gib "${INKLING_HOST_RAM_RESERVE_GIB:-8}" \
    --runtime-gib "${INKLING_HOST_RUNTIME_GIB:-$runtime_gib}" \
    --host-kv-gib "${INKLING_HOST_KV_GIB:-auto}")"
  # TP2 over PCIe replaces custom all-reduce with RCCL; on the native ROCm 10.2
  # stack the KV allocation at 0.92 then overran free memory by about 0.13 GiB
  # (#5). 0.91 is verified on that host and costs under 2% of TP2 KV tokens.
  local gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.92}"
  if [[ "${TPS:-4}" == 2 ]]; then gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.91}"; fi
  local -a args=(
    -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$served_name" default
    "${cpu_bind_args[@]}"
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}" --tensor-parallel-size "${TPS:-4}"
    --dtype float16 --load-format "${LOAD_FORMAT:-ais}" --kv-cache-dtype int8_block_g128
    --max-model-len "${MAXLEN:-1048576}" --max-num-seqs "${C:-12}"
    --block-size "${BLOCK_SIZE:-16}" --max-num-batched-tokens "${MNBT:-4096}"
    --gpu-memory-utilization "$gpu_memory_utilization"
    --tokenizer-mode inkling --reasoning-parser inkling
    --enable-auto-tool-choice --tool-call-parser inkling
    --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20}'
  )
  # Images longer than this side are scaled down before encoding, so none is
  # refused for exceeding the encoder budget (0 keeps every original size).
  local image_max_side="${INKLING_IMAGE_MAX_SIDE:-2048}"
  if [[ ! "$image_max_side" =~ ^[0-9]+$ ]]; then
    echo "INKLING_IMAGE_MAX_SIDE must be a number of pixels, 0 to disable; got '$image_max_side'" >&2
    return 1
  fi
  if [[ "$image_max_side" != 0 ]]; then
    args+=(--mm-processor-kwargs "{\"max_side\": $image_max_side}")
  fi
  local capture_sizes='[1,2,4,8,12]'
  if [[ "${SPEC:-$use_draft}" == 1 ]]; then
    if [[ ! -r "$draft/$draft_file" || ! -r "$draft/config.json" ]]; then
      echo "Missing Inkling-2-Mini $spec_method checkpoint at $draft" >&2
      return 1
    fi
    # Both drafts use the fork's int8 KV: DSpark was PTQR-trained against it,
    # and the fork's fp16 draft-KV path is broken (acceptance ~1.0); bf16 KV
    # is rejected by the draft config. DRAFT_KV_DTYPE overrides.
    local draft_kv="${DRAFT_KV_DTYPE:-int8_block_g128}"
    if [[ "$spec_method" == dflash ]]; then
      # The DFlash2 fc / conv kernel projections / selector surfaces and
      # codebooks stay bf16: with the PTQR export the fork's load-time W8A8
      # and conv-plane int8 paths cost about 0.4 tokens/round (3.11 -> 2.70 on
      # the acceptance probe) and ~20 ms/step; only the 35 GPTQ linears run
      # int8. The stock bf16 checkpoint is served the same way.
      export VLLM_GFX908_DF2_CODEBOOK_I8="${VLLM_GFX908_DF2_CODEBOOK_I8:-0}"
      export VLLM_GFX908_DF2_W8A8="${VLLM_GFX908_DF2_W8A8:-0}"
      export VLLM_GFX908_DF2_CONV_I8="${VLLM_GFX908_DF2_CONV_I8:-0}"
    fi
    local spec
    spec="$("$python" -S -c '
import json, sys
draft, load_format, method, kv_dtype = sys.argv[1:]
spec = dict(method=method, model=draft, num_speculative_tokens=7,
            kv_cache_dtype=kv_dtype)
if method == "dspark":
    spec["draft_load_config"] = {"load_format": load_format}
print(json.dumps(spec))' "$draft" "${DRAFT_LOAD_FORMAT:-ais}" "$spec_method" "$draft_kv")"
    args+=(--speculative-config "$spec")
    capture_sizes='[8,16,32,64,96]'
  fi
  if [[ "${EAGER:-0}" == 1 ]]; then
    args+=(--enforce-eager)
  else
    local graph='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":'"${capture_sizes}"'}'
    args+=(--compilation-config "${COMPILATION_CONFIG:-$graph}")
  fi
  local additional
  additional="$("$python" -S -c '
import json, sys
config = dict(
    inkling_merge_query_gate=False,
    inkling_merge_rel_sink=False,
    inkling_share_attention_input=True,
    inkling_dspark_fused_residual=True,
    inkling_fused_prefill_epilogue=False,
    inkling_fused_expert_activation=True,
    inkling_fused_router=False,
    inkling_fused_loop_mix=True,
    inkling_fused_message_gate=False,
    inkling_batch_message_max_tokens=0,
    hy4_direct_fp16_output=True,
    hy4_wide_head_tiles=[32, 128, 4],
    inkling_direct_weighted_sum=True,
    inkling_skip_past_bias=True,
    inkling_mi100_attention_tiles=True,
    inkling_fused_expert_combine=True,
    inkling_tabulate_swiglu=True,
    inkling_controller_epilogue="tanh",
    inkling_stable_top8=True,
    inkling_mi100_expert_tiles=True,
    mixed_prefill_new_arrivals_only=True,
    trace_prefill_shapes=True,
    inkling_dspark_tiled_argmax=True,
    inkling_attention_quant_output=True,
    inkling_residual_normalization=True,
    inkling_dspark_argmax_gather="car",
    inkling_parallel_controllers=True,
    inkling_parallel_projections=True,
    inkling_parallel_router_quant=True,
    inkling_router_kernel="triton",
    inkling_rel_proj_kernel="triton",
)
config.update(json.loads(sys.argv[1] or "{}"))
print(json.dumps(config))
' "${ADDITIONAL_CONFIG:-}")"
  args+=(--additional-config "$additional")
  # Experts split evenly across ranks by default. EXPERT_RANK_COUNTS gives one
  # count per rank in rank order, summing to the model's expert count, to move
  # expert work off a slow card; see docs/recipes/mi100-install.md#slow-gpus-uneven-expert-ownership.
  if [[ -n "${EXPERT_RANK_COUNTS:-}" ]]; then
    local -a expert_counts
    read -r -a expert_counts <<<"$EXPERT_RANK_COUNTS"
    if (( ${#expert_counts[@]} != ${TPS:-4} )); then
      echo "EXPERT_RANK_COUNTS needs one count per tensor-parallel rank (${TPS:-4}); got '$EXPERT_RANK_COUNTS'" >&2
      return 1
    fi
    args+=(--expert-rank-counts "${expert_counts[@]}")
  fi
  [[ -z "${PROFILER_CONFIG:-}" ]] || args+=(--profiler-config "$PROFILER_CONFIG")
  if (( host_kv_gib > 0 )); then
    # Inkling's host KV has several large tensors per rank. Power-of-two
    # rounding of each pinned tensor can exceed the reserve by many GiB.
    local alloc_conf="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_HIP_ALLOC_CONF:-}}}"
    if [[ "$alloc_conf" != *pinned_max_round_threshold_mb:* ]]; then
      export PYTORCH_ALLOC_CONF="${alloc_conf:+$alloc_conf,}pinned_max_round_threshold_mb:16"
    fi
    args+=(--kv-offloading-backend native --kv-offloading-size "$host_kv_gib")
  fi
  case "${MI100_XGMI:-on}" in
    on) export VLLM_TP_CAR_MAX_BYTES="${VLLM_TP_CAR_MAX_BYTES:-67108864}" ;;
    off)
      export HSA_FORCE_FINE_GRAIN_PCIE="${HSA_FORCE_FINE_GRAIN_PCIE:-1}"
      export VLLM_TP_AR_FP32="${VLLM_TP_AR_FP32:-gather}"
      args+=(--disable-custom-all-reduce) ;;
    *) echo "MI100_XGMI must be on or off" >&2; return 2 ;;
  esac
  # A cold-storage boot (the weight load falling to the disks) can exceed
  # vLLM's 10-minute engine-ready wait; the wait costs nothing when unused.
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
  if [[ "${INKLING_MODEL_PREWARM:-1}" == 1 && -d "$model" ]]; then
    # Cold-cache insurance for the weight load (the Qwen4 launcher's lesson,
    # 2026-12-07): when the bcache set behind the model storage has been
    # emptied, the loader's windowed reads come from the spinning disks at a
    # few MB/s per rank. Sequential readers pull the safetensors into the page
    # cache faster than the loader consumes them, so the load runs from RAM.
    ( { find "$model" -maxdepth 1 -name '*.safetensors' -print0
        if [[ -n "${draft:-}" && -d "$draft" ]]; then find "$draft" -maxdepth 1 -name '*.safetensors' -print0; fi
      } 2>/dev/null | xargs -0 -r -P 4 -I{} dd if={} of=/dev/null bs=32M status=none ) &
  fi
  exec "$python" "${args[@]}" "$@"
}

source "$root/scripts/mi100-recipe-lifecycle.sh"
