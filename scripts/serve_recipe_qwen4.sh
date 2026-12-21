#!/usr/bin/env bash
# Qwen4-35B-A3B W4A8 PTQR on MI100.
#
# gfx908 kernel defaults (2026-12-07 pass; docs/recipes/qwen4-35b.md and
# docs/mi100_decode_opt/qwen4_paiton_pass_kernels.md): QSA union sparse
# attention (VLLM_QSA_UNION=1; _IMPL/_PLAN = hip|flydsl), the exact radix
# top-k (VLLM_QSA_RADIX_TOPK=1) and the FlyDSL MFMA scorer
# (VLLM_QSA_FLYDSL_SCORE=1) in the QSA indexer, the hyper-connection fused
# up-projection (VLLM_HC_FUSED_UP_MIX=1), fp16 route values from the expert
# down GEMM and the FlyDSL G128 activation quantizer (ADDITIONAL_CONFIG
# hy4_down_fp16 / hy4_flydsl_actquant). Each switch restores the previous
# kernel; the 2026-12-07 stack is the validated default.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launcher="$root/scripts/serve_recipe_qwen4.sh"
served_name=qwen4-35b-a3b
recipe_label=Qwen4-35B-A3B
# One chunked-prefill request after health: the first >8192-token prompt otherwise
# pays ~5.7 s of sparse-prefill JIT compiles (warmup arm, 2026-12-06). The
# lifecycle's start path reads this before launching the server.
export MI100_WARMUP="${MI100_WARMUP:-1}"
# The INT8 input-embedding table (121 MiB per rank) is served from pinned host
# memory through a zero-copy view: bit-identical outputs, ~0.6% more KV tokens,
# 1.8% lower W1 request time at matched clock state (2026-12-06). Set
# VLLM_GFX908_HOST_EMBED=0 to keep the table in HBM.
export VLLM_GFX908_HOST_EMBED="${VLLM_GFX908_HOST_EMBED:-1}"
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
  export VLLM_GDN_ZVIEW="${VLLM_GDN_ZVIEW:-1}"
  export VLLM_OFFLOAD_ASYNC_CLASSIC_STORES="${VLLM_OFFLOAD_ASYNC_CLASSIC_STORES:-1}"
  export VLLM_TP_CAR_MAX_BYTES="${VLLM_TP_CAR_MAX_BYTES:-67108864}"
  export VLLM_AIS_REPACK_WINDOW_MB="${VLLM_AIS_REPACK_WINDOW_MB:-2}"
  if [[ ! ${VLLM_API_KEY+x} && -n "${API_KEY_FILE:-}" ]]; then
    VLLM_API_KEY="$(tr -d '\r\n' <"$API_KEY_FILE")"
    export VLLM_API_KEY
  fi
  source "$root/scripts/mi100-cpu-map.sh"
  local host_kv_gib runtime_gib runtime_default=16
  local drafter="${DRAFTER:-dflash}" draft="" ns=0
  local dflash_width=7 batch_tokens=8192
  if [[ "${TPS:-4}-${MI100_XGMI:-on}" == 1-off ]]; then
    # Seven proposed tokens require 7.5 GiB of FP32 GDN states at C16.
    # Use one proposal and cap prefill at the 2,208-token page measured there.
    dflash_width=1
    batch_tokens=2208
  fi
  case "$drafter" in
    none) ;;
    mtp)
      draft="${DRAFT_MODEL_DIR:-${MODELS_DIR:-$HOME/models}/Qwen4-35B-A3B-native-MTP}"
      ns="${SPECULATIVE_TOKENS:-3}"
      ;;
    dflash)
      draft="${DRAFT_MODEL_DIR:-${MODELS_DIR:-$HOME/models}/Qwen4-35B-A3B-DFlash2-PTQR-W8A8-GS128-r2}"
      ns="${SPECULATIVE_TOKENS:-$dflash_width}"
      # The trained auxiliary projections are stored on a dequantized INT8
      # grid. Preserve that grid, the original selector codebooks and ctx KV.
      export VLLM_GFX908_CK_W8A8=1 VLLM_GFX908_DECODE_BLOCKSCALE=0
      export VLLM_GFX908_DF2_CODEBOOK_I8=0 VLLM_GFX908_DF2_W8A8=0 VLLM_GFX908_DF2_CONV_I8=0
      export VLLM_DISABLED_KERNELS="${VLLM_DISABLED_KERNELS:-TritonW8A16LinearKernel}"
      ;;
    *) echo "DRAFTER must be none, mtp or dflash." >&2; return 2 ;;
  esac
  if [[ "${MI100_XGMI:-on}" == off ]]; then
    # Force the host transport even on machines with physically connected peers.
    export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0 NCCL_IB_DISABLE=1
    export NCCL_NET=Socket
    export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-1048576}"
    export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-4}"
    if [[ "${TPS:-4}" == 3 ]]; then
      model="$("$python" "$root/scripts/qwen4_tp3_layout.py" "$model")"
      if [[ "$drafter" == dflash ]]; then
        draft="$("$python" "$root/scripts/qwen4_tp3_layout.py" "$draft")"
      fi
    fi
  fi
  if [[ "$drafter" != none ]]; then
    if [[ ! -r "$draft/config.json" ]]; then
      echo "Missing Qwen4 $drafter checkpoint at $draft." >&2
      return 1
    fi
    runtime_default=$((runtime_default + 6))
  fi
  # The C16 runner, including a native-length request, needs its own allowance
  # in addition to the pinned n-gram table and the machine-wide RAM reserve.
  runtime_gib="$("$python" -S -c 'import json, math, sys
with open(sys.argv[1]) as source:
    table_bytes = json.load(source)["ngram_storage_bytes"]
runtime = float(sys.argv[2])
if not 0 <= runtime < math.inf or table_bytes < 1:
    sys.exit("Invalid runtime allowance or n-gram table size")
print(runtime + math.ceil(table_bytes / 2**30))' "$model/ptqr.json" "${QWEN4_HOST_RUNTIME_GIB:-$runtime_default}")"
  host_kv_gib="$("$python" -S "$root/scripts/mi100_host_kv.py" \
    --ram-reserve-gib "${QWEN4_HOST_RAM_RESERVE_GIB:-8}" \
    --runtime-gib "$runtime_gib" \
    --host-kv-gib "${QWEN4_HOST_KV_GIB:-auto}")"
  local -a args=(
    -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$served_name" default
    "${cpu_bind_args[@]}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}"
    --tensor-parallel-size "${TPS:-4}" --max-num-seqs "${C:-16}"
    --max-model-len "${MAXLEN:-auto}" --max-num-batched-tokens "${MNBT:-$batch_tokens}"
    --block-size "${BLOCK_SIZE:-16}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}"
    --mm-encoder-tp-mode data --dtype float16 --kv-cache-dtype int8_block_g128 --mamba-ssm-cache-dtype float32
    --load-format "${LOAD_FORMAT:-auto}" --engram-config '{"cpu_offload":true}'
    --trust-remote-code --tokenizer-mode qwen4 --reasoning-parser qwen4
    --enable-auto-tool-choice --tool-call-parser qwen4 --tool-strict-level function
    --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20}'
  )
  # Expert parallelism: whole experts per rank over the TP group (the rest of
  # the model stays tensor-parallel). QWEN4_EP=1 splits the 256 routed experts
  # evenly; EXPERT_RANK_COUNTS gives one count per rank in rank order (summing
  # to the routed expert count) so a slower card can own fewer experts;
  # MI100_EP=auto calibrates and caches that split before serving. The
  # drafter is dense and unaffected. See docs/recipes/mi100-install.md.
  if [[ "${MI100_EP:-0}" == 1 || "${QWEN4_EP:-0}" == 1 || -n "${EXPERT_RANK_COUNTS:-}" ]]; then
    if [[ "${VLLM_QSA_UNION:-1}" != 0 ]]; then
      # Expert parallelism together with the union sparse-attention kernel
      # faults in the drafter's indexer scorer on the W1 shared-prefix shape
      # (2026-12-07 bisect: each alone is fine). Refuse until fixed.
      echo "Qwen4 EP needs VLLM_QSA_UNION=0 (EP + union sparse attention is a known fault)." >&2
      return 1
    fi
    args+=(--enable-expert-parallel)
    if [[ -n "${EXPERT_RANK_COUNTS:-}" ]]; then
      local -a expert_counts
      read -r -a expert_counts <<<"$EXPERT_RANK_COUNTS"
      if (( ${#expert_counts[@]} != ${TPS:-4} )); then
        echo "EXPERT_RANK_COUNTS needs one count per tensor-parallel rank (${TPS:-4}); got '$EXPERT_RANK_COUNTS'" >&2
        return 1
      fi
      args+=(--expert-rank-counts "${expert_counts[@]}")
    fi
  fi
  if [[ "${MI100_XGMI:-on}" == off ]]; then
    args+=(--disable-custom-all-reduce)
  fi
  local alloc_conf="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_HIP_ALLOC_CONF:-}}}"
  if [[ "$alloc_conf" != *pinned_max_round_threshold_mb:* ]]; then
    export PYTORCH_ALLOC_CONF="${alloc_conf:+$alloc_conf,}pinned_max_round_threshold_mb:16"
  fi
  if (( host_kv_gib > 0 )); then
    args+=(--kv-offloading-backend native --kv-offloading-size "$host_kv_gib")
  fi
  if [[ "$drafter" != none ]]; then
    local spec
    spec="$("$python" -S -c 'import json, sys
method, model, ns, forced = sys.argv[1:]
ns = int(ns)
if ns < 1 or (method == "dflash" and ns > 7):
    sys.exit("Invalid verification width for the Qwen4 drafter")
config = dict(method=method, model=model, num_speculative_tokens=ns,
              kv_cache_dtype="int8_block_g128")
if forced == "1":
    config.update(rejection_sample_method="synthetic", synthetic_acceptance_rates=[0] * ns)
elif forced != "0":
    sys.exit("QWEN4_FORCE_REJECTION must be 0 or 1")
print(json.dumps(config))' "$drafter" "$draft" "$ns" "${QWEN4_FORCE_REJECTION:-0}")"
    args+=(--speculative-config "$spec")
  fi
  local extra="${ADDITIONAL_CONFIG:-}"
  if [[ "${C:-16}" == 16 ]]; then
    extra="$("$python" -S -c 'import json, sys
config = json.loads(sys.argv[1] or "{}")
config.setdefault("qwen4_decode_fusion", True)
if sys.argv[2:] == ["4", "on"]:
    config.setdefault("qwen4_tp4_parallel_index", True)
print(json.dumps(config))' "$extra" "${TPS:-4}" "${MI100_XGMI:-on}")"
  fi
  if [[ -n "$extra" ]]; then
    args+=(--additional-config "$extra")
  fi
  if [[ "${EAGER:-0}" == 1 ]]; then
    args+=(--enforce-eager)
  else
    local graph
    graph="$("$python" -S -c 'import json, sys
c, ns = map(int, sys.argv[1:3])
sizes = sorted({n for n in (1, 2, 4, 8, 12, 16, c) if n <= c})
print(json.dumps(dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                      cudagraph_capture_sizes=[n*(ns+1) for n in sizes])))' "${C:-16}" "$ns")"
    args+=(--compilation-config "${COMPILATION_CONFIG:-$graph}")
  fi
  if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
    # Extra vLLM CLI arguments (space-separated) for harness boots, e.g. a
    # profiler config; mi100-serve.sh itself does not forward arguments.
    read -r -a extra_args <<<"$QWEN4_EXTRA_ARGS"
    args+=("${extra_args[@]}")
  fi
  # A cold-storage boot (the weight load falling to the disks) can exceed
  # vLLM's 10-minute engine-ready wait; the wait costs nothing when unused.
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
  if [[ "${QWEN4_MODEL_PREWARM:-1}" == 1 && -d "$model" ]]; then
    # Cold-cache insurance for the weight load. The AIS loader reads in
    # windows; when the bcache NVMe set has been emptied those reads come
    # from the spinning disks at ~5 MB/s per rank (observed 2026-12-07: a
    # load that normally takes 160 s was heading for an hour). Sequential
    # readers pull the safetensors into the page cache far faster than the
    # loader consumes them, so the load then runs from RAM within a minute.
    ( { find "$model" -maxdepth 1 -name '*.safetensors' -print0
        if [[ -n "${draft:-}" && -d "$draft" ]]; then find "$draft" -maxdepth 1 -name '*.safetensors' -print0; fi
      } 2>/dev/null | xargs -0 -r -P 4 -I{} dd if={} of=/dev/null bs=32M status=none ) &
  fi
  exec "$python" "${args[@]}" "$@"
}

source "$root/scripts/mi100-recipe-lifecycle.sh"
