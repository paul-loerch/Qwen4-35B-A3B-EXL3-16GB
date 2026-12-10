#!/usr/bin/env bash
# launch/up.sh -- start Qwen4-35B-A3B / Qwen3.8-27B EXL3 OpenAI server on 16 GB NVIDIA GPUs.
#
#   launch/up.sh [--profile speed|headless|quality|512k|dense27b] [--dry-run] [--wait] [--timeout MIN] [--foreground]
#
#   1. preflight: read-only checks (GPU sm_75+, VRAM, venv/ExLlamaV3, weights, port, PID);
#                 one failure and nothing is started
#   2. start server/openai_server.py in the background (or --foreground) writing to logs/exl3-server.log
#   3. check that the process stays alive
#   4. with --wait: follow the log against launch/readiness.txt until /health=200 and /v1/models matches
#
# Nothing is killed or stopped here; launch/down.sh does that.
# Exit status: 0 ok, 1 gate failed, 2 usage or configuration error.
set -euo pipefail
# shellcheck source=lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

usage() {
  cat <<'EOF'
usage: launch/up.sh [--profile NAME] [--dry-run] [--wait] [--timeout MIN] [--foreground]
  --profile NAME  override PROFILE from local.env (speed, headless, quality, 512k, dense27b)
  --dry-run       run the read-only preflight, print the exact command, change nothing
  --wait          follow the server log against launch/readiness.txt until the API answers
  --timeout MIN   with --wait: give up after MIN minutes (default 5; decimals allowed)
  --foreground    run the server in the foreground instead of daemonizing
exit status: 0 ok, 1 a check failed, 2 usage or configuration error
EOF
}

DRY=0 WAIT=0 FOREGROUND=0 TIMEOUT_MIN=5 PROFILE_ARG=''
while [ $# -gt 0 ]; do
  case $1 in
    --profile)
      [ $# -ge 2 ] || die "--profile needs a profile name (speed, headless, quality, 512k, dense27b)" 2
      PROFILE_ARG=$2
      shift
      ;;
    --profile=*) PROFILE_ARG=${1#*=} ;;
    --dry-run) DRY=1 ;;
    --wait) WAIT=1 ;;
    --foreground) FOREGROUND=1 ;;
    --timeout)
      [ $# -ge 2 ] || die "--timeout needs a number of minutes" 2
      TIMEOUT_MIN=$2
      shift
      ;;
    --timeout=*) TIMEOUT_MIN=${1#*=} ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" 2 ;;
  esac
  shift
done

if [ "$FOREGROUND" = 1 ] && [ "$WAIT" = 1 ]; then
  die "--foreground and --wait cannot be combined" 2
fi
if ! is_num "$TIMEOUT_MIN" || ! fge "$TIMEOUT_MIN" 0.02; then
  die "--timeout must be a number of minutes, at least 0.02 (got '$TIMEOUT_MIN')" 2
fi
TIMEOUT_S=$(awk -v m="$TIMEOUT_MIN" 'BEGIN { printf "%d", m * 60 }')

load_config "$PROFILE_ARG"
READINESS_FILE=${READINESS_FILE:-$LAUNCH_DIR/readiness.txt}

# ---- readiness rules ------------------------------------------------------------------------------------
REQ_RE=() BAD_RE=() INFO_RE=() INFO_SEEN=()
load_readiness() {
  local line kind rest n=0 rc
  [ -r "$READINESS_FILE" ] || die "readiness rules not found: $READINESS_FILE" 2
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line=$(trim "$line")
    case $line in '' | '#'*) continue ;; esac
    kind=${line%%[[:space:]]*}
    rest=${line#"$kind"}
    rest=${rest#"${rest%%[![:space:]]*}"}
    rest=${rest//@API_HOST@/$API_HOST}
    rest=${rest//@API_PORT@/$API_PORT}
    [ -n "$rest" ] || die "$READINESS_FILE:$n: '$kind' has no pattern" 2
    rc=0
    grep -E -- "$rest" /dev/null >/dev/null 2>&1 || rc=$?
    [ "$rc" -le 1 ] || die "$READINESS_FILE:$n: not a valid extended regular expression: $rest" 2
    case $kind in
      require) REQ_RE[${#REQ_RE[@]}]=$rest ;;
      fail) BAD_RE[${#BAD_RE[@]}]=$rest ;;
      info) INFO_RE[${#INFO_RE[@]}]=$rest; INFO_SEEN[${#INFO_SEEN[@]}]=0 ;;
      *) die "$READINESS_FILE:$n: unknown rule '$kind' (use require, fail or info)" 2 ;;
    esac
  done <"$READINESS_FILE"
}
if [ "$WAIT" = 1 ]; then load_readiness; fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [ "$DRY" = 1 ]; then
  say "DRY RUN: preflight is read-only; the exact launch command is printed and nothing is started"
fi
say "Qwen4-35B-A3B EXL3 (16 GB) | profile=$PROFILE (${M_PROFILE_DESC:-custom}) | API http://${API_HOST}:${API_PORT}"

# ---- 1. preflight ---------------------------------------------------------------------------------------
PROBLEMS=()
problem() { PROBLEMS[${#PROBLEMS[@]}]="$*"; }

PROBE_OUT=$TMP/probe.kv
probe_local "$PROBE_OUT" full

# Existing process & port
if [ "$(pget "$PROBE_OUT" server_alive)" = 1 ]; then
  problem "server is already running (PID $(pget "$PROBE_OUT" server_pid)) -- stop it with launch/down.sh first"
fi
busy=$(pget "$PROBE_OUT" port_busy)
if [ -n "$busy" ]; then
  problem "API port $API_PORT is already in use ($busy); stop the existing listener or change API_PORT in local.env"
fi

# GPU checks (sm_75+ Turing / Ampere / Ada / Blackwell, >= 16 GB VRAM)
if [ "$(pget "$PROBE_OUT" gpu_ok)" != 1 ]; then
  problem "nvidia-smi failed for GPU $CUDA_VISIBLE_DEVICES: $(pget "$PROBE_OUT" gpu_err)"
else
  g_name=$(pget "$PROBE_OUT" gpu_name)
  g_cc=$(pget "$PROBE_OUT" gpu_cc)
  g_drv=$(pget "$PROBE_OUT" gpu_driver)
  g_tot_gib=$(mib_to_gib "$(pget "$PROBE_OUT" gpu_mem_total_mib)")
  g_free_gib=$(mib_to_gib "$(pget "$PROBE_OUT" gpu_mem_free_mib)")
  g_used_gib=$(mib_to_gib "$(pget "$PROBE_OUT" gpu_mem_used_mib)")
  printf '  GPU %-2s  %-28s  cc %-4s  drv %-9s  VRAM %5s / %5s GiB (%5s GiB free)  %s W  %s C  util %s%%\n' \
    "$CUDA_VISIBLE_DEVICES" "$g_name" "$g_cc" "${g_drv:-?}" "$g_used_gib" "$g_tot_gib" "$g_free_gib" \
    "$(pget "$PROBE_OUT" gpu_power_w)" "$(pget "$PROBE_OUT" gpu_temp_c)" "$(pget "$PROBE_OUT" gpu_util)"

  if [ -n "$g_drv" ]; then
    g_drv_major=${g_drv%%.*}
    if [[ $g_drv_major =~ $RE_INT ]] && [ "$g_drv_major" -lt 570 ]; then
      problem "NVIDIA driver $g_drv is too old for PyTorch cu128 (requires >= 570; Debian 12 users should install >= 570 from NVIDIA's CUDA repo)"
    fi
  fi
  if ! is_num "$g_cc" || flt "$g_cc" 7.5; then
    problem "GPU compute capability is $g_cc ($g_name); ExLlamaV3 recipe requires sm_75+ (Turing T4 / Ampere / Ada / Blackwell)"
  elif flt "$g_cc" 8.0; then
    # Auto-enable Turing sm_75 safe flags (prevents QSA BCKernelTooLarge and unlocks Turing IMMA INT8 prefill)
    SERVER_ENV+=(
      "EXL3_BC_ATTN=0"
      "EXL3_BC_GDN=1"
      "EXL3_INT8_PREFILL=2"
      "EXL3_INT8_SLICE_N=8192"
      "EXL3_INT8_GEMV=0"
    )
    say "turing  detected sm_75 ($g_name); auto-enabling EXL3_BC_ATTN=0 + EXL3_INT8_PREFILL=2 + EXL3_INT8_GEMV=0"
  fi
  if is_num "$g_tot_gib" && flt "$g_tot_gib" "$VRAM_MIN_TOTAL_GIB"; then
    problem "GPU total VRAM is $g_tot_gib GiB, minimum for 16 GB recipe is $VRAM_MIN_TOTAL_GIB GiB"
  fi
  if is_num "$g_free_gib" && flt "$g_free_gib" "$EFFECTIVE_MIN_FREE_GIB"; then
    if [ "${EXL3_SKIP_VRAM_CHECK:-0}" = 1 ]; then
      warn "free VRAM is $g_free_gib GiB (< $EFFECTIVE_MIN_FREE_GIB GiB target for profile=$PROFILE); EXL3_SKIP_VRAM_CHECK=1 overrides"
    else
      problem "free VRAM is $g_free_gib GiB, profile '$PROFILE' wants >= $EFFECTIVE_MIN_FREE_GIB GiB free (${g_used_gib} GiB currently used); close GPU apps, switch to PROFILE=speed, or set EXL3_SKIP_VRAM_CHECK=1"
    fi
  fi
  apps=$(pget "$PROBE_OUT" gpu_compute_pids)
  if [ -n "$apps" ]; then
    warn "other CUDA compute process(es) are active on GPU $CUDA_VISIBLE_DEVICES: PID(s) $apps"
  fi
fi

# Host RAM check (CPU embeddings ~2.4 GiB + CPU KV cache + recurrent cache)
mem_avail=$(pget "$PROBE_OUT" mem_avail_gib)
need_ram=$(awk -v c="$CPU_CACHE_SIZE_GIB" -v r="$RECURRENT_CACHE_SIZE_GIB" 'BEGIN { printf "%.1f", c + r + 5.0 }')
if is_num "$mem_avail" && flt "$mem_avail" "$need_ram"; then
  warn "host MemAvailable is $mem_avail GiB; embeddings + CPU KV + recurrent cache may use up to ~$need_ram GiB"
fi

# Venv & ExLlamaV3 check
if [ "$(pget "$PROBE_OUT" venv_ok)" != 1 ]; then
  problem "Python venv executable not found: $PYTHON_BIN (run tools/setup.sh)"
else
  exl3_v=$(pget "$PROBE_OUT" exl3_ver)
  if [ -z "$exl3_v" ] || [ "$exl3_v" = missing ]; then
    problem "exllamav3 is not installed in $VENV_DIR (run tools/setup.sh)"
  fi
  if [ "$(pget "$PROBE_OUT" ext_ok)" != 1 ]; then
    problem "exllamav3_ext failed to import in $VENV_DIR: $(pget "$PROBE_OUT" ext_err)"
  fi
  if [ "$M_DRAFT_MODE" = dflash2 ] && [ "$(pget "$PROBE_OUT" has_dflash2)" != 1 ]; then
    problem "profile '$PROFILE' uses DFlash2 but exllamav3_ext was built without HAS_DFLASH2"
  fi
  if [ "$(pget "$PROBE_OUT" aiohttp_ok)" != 1 ]; then problem "aiohttp is not installed in $VENV_DIR"; fi
  if [ "$M_VISION_MODE" != off ] && [ "$(pget "$PROBE_OUT" pil_ok)" != 1 ]; then
    problem "Pillow (PIL) is required for vision but is not installed in $VENV_DIR"
  fi
  if [ "$(pget "$PROBE_OUT" llguidance_ok)" != 1 ]; then
    warn "llguidance is not installed in $VENV_DIR; response_format json_schema will be unavailable"
  fi
fi

# Weights check
mf=$(pget "$PROBE_OUT" model_files)
if [ -z "$mf" ] || [ "$mf" = -1 ]; then
  problem "target model directory does not exist: $M_MODEL_DIR (run tools/download.py $PROFILE --models-root $MODELS_ROOT)"
elif [ "$(pget "$PROBE_OUT" model_cfg)" != 1 ] || [ "$(pget "$PROBE_OUT" model_st)" = 0 ]; then
  problem "target model directory $M_MODEL_DIR is incomplete (missing config.json or .safetensors shards)"
fi
if [ "$M_DRAFT_MODE" = dflash2 ]; then
  df=$(pget "$PROBE_OUT" draft_files)
  if [ -z "$df" ] || [ "$df" = -1 ]; then
    problem "draft model directory does not exist: $M_DRAFT_MODEL_DIR (run tools/download.py $PROFILE --models-root $MODELS_ROOT)"
  elif [ "$(pget "$PROBE_OUT" draft_cfg)" != 1 ] || [ "$(pget "$PROBE_OUT" draft_st)" = 0 ]; then
    problem "draft model directory $M_DRAFT_MODEL_DIR is incomplete (missing config.json or .safetensors)"
  fi
fi

PREFLIGHT_OK=1
if [ "${#PROBLEMS[@]}" -gt 0 ]; then
  for p in "${PROBLEMS[@]}"; do bad "$p"; done
  if [ "$DRY" = 1 ]; then
    warn "a real run would stop here (${#PROBLEMS[@]} problem(s)); dry run continues to print the command"
    PREFLIGHT_OK=0
  else
    die "preflight failed (${#PROBLEMS[@]} problem(s)); nothing was changed" 1
  fi
else
  say "model   $M_MODEL_DIR ($(pget "$PROBE_OUT" model_files) files, $(gib "$(pget "$PROBE_OUT" model_bytes)") GiB)"
  if [ "$M_DRAFT_MODE" = dflash2 ]; then
    say "drafter $M_DRAFT_MODEL_DIR ($(pget "$PROBE_OUT" draft_files) files, $(gib "$(pget "$PROBE_OUT" draft_bytes)") GiB)"
  fi
  say "context $M_CACHE_SIZE tokens | KV cache_quant=$M_CACHE_QUANT | vision=$M_VISION_MODE | draft=$M_DRAFT_MODE"
  ok "preflight passed"
fi

# ---- 2. dry run or launch -------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then
  printf '\n# [dry-run] command (log -> %s, pid -> %s)\n' "$LOG_FILE" "$PID_FILE"
  print_launch_cmd
  printf '\n'
  if [ "$WAIT" = 1 ]; then say "dry run: --wait ignored"; fi
  if [ "$PREFLIGHT_OK" = 1 ]; then
    ok "dry run complete: nothing was changed"
    exit 0
  fi
  warn "dry run complete: nothing was changed, but a real run would have been refused (see above)"
  exit 1
fi

mkdir -p "$LOG_DIR" "$RUN_DIR"
if [ -n "$DISK_CACHE_DIR" ]; then mkdir -p "$DISK_CACHE_DIR"; fi

if [ "$FOREGROUND" = 1 ]; then
  say "starting in foreground (Ctrl-C to stop)"
  exec env "${SERVER_ENV[@]}" "${SERVER_CMD[@]}"
fi

: >"$LOG_FILE"
nohup env "${SERVER_ENV[@]}" "${SERVER_CMD[@]}" >>"$LOG_FILE" 2>&1 </dev/null &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" >"$PID_FILE"
cat >"$META_FILE" <<EOF
PROFILE=$PROFILE
SERVED_NAME=$SERVED_NAME
API_HOST=$API_HOST
API_PORT=$API_PORT
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF
say "started server PID $SERVER_PID (log: $LOG_FILE)"

# ---- 3. verify process stays alive ----------------------------------------------------------------------
deadline=$((SECONDS + UP_WITHIN_S))
settled=0
while :; do
  if ! pid_alive "$SERVER_PID"; then
    bad "server PID $SERVER_PID exited right after launch; tail of $LOG_FILE:"
    tail -n 25 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  settled=$((settled + 1))
  if [ "$settled" -ge 2 ] || [ "$SECONDS" -ge "$deadline" ]; then break; fi
  sleep "$UP_POLL_S"
done
ok "server process PID $SERVER_PID is running"

if [ "$WAIT" != 1 ]; then
  say "follow boot with: tail -f $LOG_FILE"
  say "check health with: launch/status.sh   (or pass --wait to up.sh)"
  exit 0
fi

# ---- 4. --wait: readiness rules + HTTP /health & /v1/models ---------------------------------------------
boot_failed() {
  bad "$1"
  if [ -n "${2:-}" ]; then printf '          %s\n' "${2:0:300}" >&2; fi
  printf 'log: %s\n' "$LOG_FILE" >&2
  printf 'Nothing was stopped. Inspect the log, then stop with: launch/down.sh --force\n' >&2
  exit 1
}

t0=$SECONDS last_lines=0 last_change=$SECONDS last_report=$SECONDS last_stall=0
say "waiting for readiness (timeout $TIMEOUT_MIN min); rules: $READINESS_FILE"
while :; do
  lines=$(wc -l <"$LOG_FILE" 2>/dev/null | tr -d ' ' || echo 0)
  if [ "$lines" != "$last_lines" ]; then last_lines=$lines; last_change=$SECONDS; fi

  for ((i = 0; i < ${#BAD_RE[@]}; i++)); do
    if hit=$(grep -E -m1 -- "${BAD_RE[$i]}" "$LOG_FILE" 2>/dev/null); then
      boot_failed "boot failed: log matched fail rule /${BAD_RE[$i]}/" "$hit"
    fi
  done
  for ((i = 0; i < ${#INFO_RE[@]}; i++)); do
    if [ "${INFO_SEEN[$i]}" = 0 ] && hit=$(grep -E -m1 -- "${INFO_RE[$i]}" "$LOG_FILE" 2>/dev/null); then
      INFO_SEEN[$i]=1
      say "info: ${hit:0:180}"
    fi
  done
  if grep -q 'Application startup complete' "$LOG_FILE" 2>/dev/null; then break; fi

  if ! pid_alive "$SERVER_PID"; then
    boot_failed "server PID $SERVER_PID exited before startup completed; last log line:" "$(tail -n 1 "$LOG_FILE" 2>/dev/null)"
  fi
  elapsed=$((SECONDS - t0))
  quiet=$((SECONDS - last_change))
  if [ "$elapsed" -ge "$TIMEOUT_S" ]; then
    boot_failed "not ready after ${elapsed}s (--timeout $TIMEOUT_MIN min); last log line:" "$(tail -n 1 "$LOG_FILE" 2>/dev/null)"
  fi
  if [ "$quiet" -ge $((STALL_WARN_MIN * 60)) ] && [ $((SECONDS - last_stall)) -ge 60 ]; then
    warn "server log has been silent for ${quiet}s (may be compiling kernels or warming CUDA graphs)"
    last_stall=$SECONDS
  fi
  if [ $((SECONDS - last_report)) -ge 20 ]; then
    say "booting... ${elapsed}s, $lines log lines"
    last_report=$SECONDS
  fi
  sleep "$READY_POLL_S"
done

missing=''
for ((i = 0; i < ${#REQ_RE[@]}; i++)); do
  if ! grep -q -E -- "${REQ_RE[$i]}" "$LOG_FILE" 2>/dev/null; then
    missing="$missing"$'\n''          '"${REQ_RE[$i]}"
  fi
done
if [ -n "$missing" ]; then
  boot_failed "server started, but log lacks required lines:$missing"
fi
ok "readiness rules satisfied ($(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$LOG_FILE" || echo 'KV ok'))"

sleep "$SETTLE_S"
code=$(api_code /health)
[ "$code" = 200 ] || boot_failed "GET /health on ${API_CONNECT_HOST}:${API_PORT} returned $code (expected 200)"
models=$(api_get /v1/models | models_summary)
case $'\n'"$models" in
  *$'\n'"$SERVED_NAME "*) ;;
  *) boot_failed "GET /v1/models does not list '$SERVED_NAME' (got: ${models:-nothing})" ;;
esac

probe_local "$TMP/ready.kv" quick
vision_loaded=$(grep -m1 -oE 'vision tower loaded \([^)]+\)' "$LOG_FILE" 2>/dev/null | sed -E 's/.*\(([^)]+)\)/\1/' || true)
ok "READY: $SERVED_NAME (profile=$PROFILE, ctx=$M_CACHE_SIZE, vision=${vision_loaded:-off}, draft=$M_DRAFT_MODE) on http://${API_HOST}:${API_PORT} | VRAM $(mib_to_gib "$(pget "$TMP/ready.kv" gpu_mem_used_mib)") / $(mib_to_gib "$(pget "$TMP/ready.kv" gpu_mem_total_mib)") GiB | $((SECONDS - t0))s"
