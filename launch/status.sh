#!/usr/bin/env bash
# launch/status.sh -- show server process, GPU telemetry, and OpenAI API state. Read-only.
#
#   launch/status.sh
#
# Exit status: 0 when server is running and /health returns 200, 1 otherwise, 2 config/usage error.
set -euo pipefail
# shellcheck source=lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

case ${1:-} in
  '') ;;
  -h | --help)
    printf 'usage: launch/status.sh\n  Shows server process, GPU VRAM/power/temp, and OpenAI API health. Read-only.\n'
    exit 0
    ;;
  *) die "unknown argument: $1 (usage: launch/status.sh)" 2 ;;
esac

load_config
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

probe_local "$TMP/st.kv" quick
healthy=1

pid=$(pget "$TMP/st.kv" server_pid)
alive=$(pget "$TMP/st.kv" server_alive)
state=stopped
if [ "$alive" = 1 ]; then
  state="running (PID $pid)"
else
  healthy=0
fi

active_profile=$PROFILE
if [ -r "$META_FILE" ]; then
  active_profile=$(awk -F= '$1 == "PROFILE" { print $2; exit }' "$META_FILE" 2>/dev/null || echo "$PROFILE")
fi

printf 'Server\n'
printf '  %-14s %s\n' state "$state"
printf '  %-14s %s\n' profile "$active_profile"
printf '  %-14s %s\n' log "$LOG_FILE"

printf '\nGPU %s\n' "$CUDA_VISIBLE_DEVICES"
if [ "$(pget "$TMP/st.kv" gpu_ok)" = 1 ]; then
  printf '  %-14s %s (cc %s)\n' device "$(pget "$TMP/st.kv" gpu_name)" "$(pget "$TMP/st.kv" gpu_cc)"
  printf '  %-14s %s / %s GiB (%s GiB free)\n' vram \
    "$(mib_to_gib "$(pget "$TMP/st.kv" gpu_mem_used_mib)")" \
    "$(mib_to_gib "$(pget "$TMP/st.kv" gpu_mem_total_mib)")" \
    "$(mib_to_gib "$(pget "$TMP/st.kv" gpu_mem_free_mib)")"
  printf '  %-14s %s W  |  %s C  |  util %s%%\n' power/temp \
    "$(pget "$TMP/st.kv" gpu_power_w)" "$(pget "$TMP/st.kv" gpu_temp_c)" "$(pget "$TMP/st.kv" gpu_util)"
else
  healthy=0
  printf '  %-14s nvidia-smi failed: %s\n' device "$(pget "$TMP/st.kv" gpu_err)"
fi
printf '  %-14s %s / %s GiB available\n' host-ram \
  "$(pget "$TMP/st.kv" mem_avail_gib)" "$(pget "$TMP/st.kv" mem_total_gib)"

printf '\nAPI on http://%s:%s\n' "$API_CONNECT_HOST" "$API_PORT"
code=$(api_code /health)
if [ "$code" != 200 ]; then healthy=0; fi
printf '  %-14s %s\n' /health "$code"

models=$(api_get /v1/models | models_summary)
if [ -n "$models" ]; then
  while IFS=' ' read -r id len vis drf cq; do
    printf '  %-14s %s (ctx=%s, vision=%s, draft=%s, kv=%s)\n' /v1/models "$id" "$len" "$vis" "$drf" "$cq"
  done <<<"$models"
else
  printf '  %-14s %s\n' /v1/models "no answer"
fi

api_get /metrics >"$TMP/metrics"
running=$(metric_val exl3_num_requests_running "$TMP/metrics")
waiting=$(metric_val exl3_num_requests_waiting "$TMP/metrics")
ptoks=$(metric_val exl3_prompt_tokens_total "$TMP/metrics")
ctoks=$(metric_val exl3_completion_tokens_total "$TMP/metrics")
dacc=$(metric_val exl3_draft_accepted_total "$TMP/metrics")
drej=$(metric_val exl3_draft_rejected_total "$TMP/metrics")
printf '  %-14s running %s, waiting %s\n' requests "$running" "$waiting"
if [ "$ptoks" != unknown ]; then
  printf '  %-14s prompt %s, completion %s, draft accepted %s / rejected %s\n' totals "$ptoks" "$ctoks" "$dacc" "$drej"
fi

printf '\n'
if [ "$healthy" = 1 ]; then
  ok "server is running and /health answered 200"
  exit 0
fi
warn "not healthy: see the lines above"
exit 1
