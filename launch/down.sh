#!/usr/bin/env bash
# launch/down.sh -- stop the EXL3 server cleanly and verify the GPU context is released.
#
#   launch/down.sh [--force] [--verify]
#
#   (no flags)  refuse while /metrics reports running or waiting requests, or while /metrics
#               cannot be read; otherwise send SIGTERM, wait for clean shutdown, and verify GPU idle
#   --force     stop anyway (e.g. if the server is stuck or died during boot)
#   --verify    only check that no server PID is running and GPU memory is released; changes nothing
#
# Exit status: 0 stopped & verified, 1 refused or still running, 2 usage or configuration error.
set -euo pipefail
# shellcheck source=lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

usage() {
  cat <<'EOF'
usage: launch/down.sh [--force] [--verify]
  --force    stop the server even if requests are active or /metrics is unreadable
  --verify   only check that the server is stopped and GPU compute context is released
exit status: 0 stopped & idle, 1 refused or still active, 2 usage or configuration error
EOF
}

FORCE=0 VERIFY=0
while [ $# -gt 0 ]; do
  case $1 in
    --force) FORCE=1 ;;
    --verify) VERIFY=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" 2 ;;
  esac
  shift
done

load_config
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

check_clean() {
  local kv=$TMP/verify.kv pid alive apps rc=0
  probe_local "$kv" quick
  pid=$(pget "$kv" server_pid)
  alive=$(pget "$kv" server_alive)
  apps=$(pget "$kv" gpu_compute_pids)

  if [ "$alive" = 1 ]; then
    bad "server PID $pid is still running"
    rc=1
  fi
  if [ -n "$pid" ] && [ -n "$apps" ]; then
    case " $apps " in
      *" $pid "*) bad "PID $pid still holds a CUDA context on GPU $CUDA_VISIBLE_DEVICES"; rc=1 ;;
    esac
  fi
  if [ "$(pget "$kv" gpu_ok)" = 1 ]; then
    printf '  GPU %-2s  %-28s  VRAM %5s / %5s GiB (%5s GiB free)  %s W  util %s%%\n' \
      "$CUDA_VISIBLE_DEVICES" "$(pget "$kv" gpu_name)" \
      "$(mib_to_gib "$(pget "$kv" gpu_mem_used_mib)")" \
      "$(mib_to_gib "$(pget "$kv" gpu_mem_total_mib)")" \
      "$(mib_to_gib "$(pget "$kv" gpu_mem_free_mib)")" \
      "$(pget "$kv" gpu_power_w)" "$(pget "$kv" gpu_util)"
  else
    bad "nvidia-smi failed: $(pget "$kv" gpu_err)"
    rc=1
  fi
  return "$rc"
}

if [ "$VERIFY" = 1 ]; then
  say "verifying EXL3 server is stopped and GPU context is released"
  if check_clean; then
    ok "server is stopped and GPU $CUDA_VISIBLE_DEVICES is clean"
    exit 0
  fi
  die "server or GPU context is still active" 1
fi

probe_local "$TMP/before.kv" quick
pid=$(pget "$TMP/before.kv" server_pid)
alive=$(pget "$TMP/before.kv" server_alive)

if [ "$alive" != 1 ]; then
  if [ -f "$PID_FILE" ]; then
    rm -f "$PID_FILE"
    say "removed stale PID file ($PID_FILE); server was not running"
  else
    say "server is not running; nothing to stop"
  fi
  if check_clean; then
    ok "GPU $CUDA_VISIBLE_DEVICES is clean"
    exit 0
  fi
  exit 1
fi

if [ "$FORCE" = 0 ]; then
  api_get /metrics >"$TMP/metrics"
  running=$(metric_val exl3_num_requests_running "$TMP/metrics")
  waiting=$(metric_val exl3_num_requests_waiting "$TMP/metrics")
  if [ "$running" = unknown ] || [ "$waiting" = unknown ]; then
    die "refusing: /metrics on ${API_CONNECT_HOST}:${API_PORT} is not readable (running=$running, waiting=$waiting). Server may still be booting or busy; use launch/down.sh --force if you are sure." 1
  fi
  if [ "$running" != 0 ]; then
    die "refusing: $running request(s) are running on ${API_CONNECT_HOST}:${API_PORT}. Wait until idle or pass --force." 1
  fi
  if [ "$waiting" != 0 ]; then
    die "refusing: $waiting request(s) are waiting on ${API_CONNECT_HOST}:${API_PORT}. Wait until idle or pass --force." 1
  fi
else
  warn "--force: stopping PID $pid without checking /metrics"
fi

say "sending SIGTERM to server PID $pid"
kill -TERM "$pid" 2>/dev/null || true

deadline=$((SECONDS + STOP_GRACE_S))
while pid_alive "$pid"; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    warn "PID $pid did not exit within ${STOP_GRACE_S}s; sending SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
    sleep 1
    break
  fi
  sleep 1
done

rm -f "$PID_FILE"

v_deadline=$((SECONDS + VERIFY_WITHIN_S))
while :; do
  if check_clean >"$TMP/check.out" 2>&1; then
    cat "$TMP/check.out"
    ok "server PID $pid stopped cleanly and GPU $CUDA_VISIBLE_DEVICES context released"
    exit 0
  fi
  if [ "$SECONDS" -ge "$v_deadline" ]; then
    cat "$TMP/check.out"
    die "server stopped, but verification did not pass within ${VERIFY_WITHIN_S}s" 1
  fi
  sleep "$VERIFY_POLL_S"
done
