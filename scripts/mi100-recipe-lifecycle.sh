# Sourced after the recipe defines serve(), launcher, served_name, logs and recipe_label.
is_running() {
  [[ -r "$pid_file" ]] || return 1
  local pid arg previous='' api=0
  read -r pid <"$pid_file"
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/cmdline" ]] || return 1
  while IFS= read -r -d '' arg; do
    if [[ "$previous" == "$launcher" && "$arg" == serve ]]; then return 0; fi
    if [[ "$arg" == vllm.entrypoints.openai.api_server ]]; then api=1; fi
    if [[ "$previous" == --served-model-name && "$arg" == "$served_name" && "$api" == 1 ]]; then return 0; fi
    previous="$arg"
  done <"/proc/$pid/cmdline"
  return 1
}

case "${1:-serve}" in
  serve|supervise) [[ $# -eq 0 ]] || shift; serve "$@" ;;
  start)
    mkdir -p -- "$logs"
    exec 9>"$logs/recipe.lock"
    flock 9
    if is_running; then echo "$recipe_label is already running"; exit 0; fi
    shift
    setsid "$launcher" serve "$@" </dev/null >>"$logs/server.log" 2>&1 9>&- &
    pid=$!
    printf '%s\n' "$pid" >"$pid_file"
    # Keep the start lock through the short fork/exec interval. Other callers
    # can identify the process once it enters the launcher or API server.
    for ((attempt=0; attempt<200; attempt++)); do
      if is_running; then
        echo "$recipe_label starting, log at $logs/server.log"
        if [[ "${MI100_WARMUP:-0}" == 1 ]]; then
          # Exercise every request count and a chunked prefill in the background
          # so the first real request at each count does not prepare kernels.
          setsid "$launcher" warmup </dev/null >>"$logs/warmup.log" 2>&1 9>&- &
          echo "$recipe_label warm-up running, log at $logs/warmup.log"
        fi
        exit 0
      fi
      kill -0 "$pid" 2>/dev/null || { rm -f -- "$pid_file"; wait "$pid"; exit 1; }
      sleep 0.01
    done
    echo "$recipe_label launch could not be verified. See $logs/server.log" >&2
    exit 1
    ;;
  stop)
    [[ -d "$logs" ]] || exit 0
    exec 9>"$logs/recipe.lock"
    flock 9
    if is_running; then
      read -r pid <"$pid_file"
      # A startup failure can let the API process exit before its workers
      # finish loading. Signal the dedicated group while its leader is known.
      if [[ "$(ps -o sid= -p "$pid" | tr -d ' ')" == "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
      else
        kill -TERM "$pid" 2>/dev/null || true
      fi
      while is_running; do sleep 1; done
      while ps -s "$pid" -o stat= | grep -Eq '^[[:blank:]]*[^Z[:space:]]'; do sleep 1; done
    fi
    rm -f -- "$pid_file"
    ;;
  restart) shift; "$launcher" stop; exec "$launcher" start "$@" ;;
  warmup)
    shift
    root="${root:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
    key_args=()
    if [[ -n "${VLLM_API_KEY:-}" ]]; then key_args=(--api-key-env VLLM_API_KEY)
    elif [[ -r "${API_KEY_FILE:-}" ]]; then key_args=(--api-key-file "$API_KEY_FILE"); fi
    exec "${VLLM_PYTHON:-$root/.venv/bin/python}" "$root/scripts/mi100_warmup.py" \
      --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}" --model "$served_name" \
      --max-concurrency "${C:-16}" --prefill-chunk "${MNBT:-8192}" "${key_args[@]}" "$@"
    ;;
  status) if is_running; then echo "$recipe_label is running"; else echo "$recipe_label is stopped"; exit 1; fi ;;
  *) echo "Usage: $0 {serve|start|stop|restart|status|warmup} [vLLM options]" >&2; exit 2 ;;
esac
