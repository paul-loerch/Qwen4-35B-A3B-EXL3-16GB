#!/usr/bin/env bash
# tests/launcher_dryrun.sh -- offline test suite for launch/up.sh, launch/down.sh and launch/status.sh (16 GB recipe).
#
# Exercises RTX 4060 Ti 16GB (sm_89), RTX 4080 16GB (sm_89), and Tesla T4 16GB (sm_75 Turing auto-flags)
# using local stand-ins for nvidia-smi, ss, curl, and the venv Python executable. Touches nothing outside a temp dir.
# Exit status: 0 if every check passes, 1 otherwise.
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
UP=$REPO/launch/up.sh
DOWN=$REPO/launch/down.sh
STATUS=$REPO/launch/status.sh

T=$(mktemp -d "${TMPDIR:-/tmp}/exl3-16gb-launcher-test.XXXXXX")
trap 'rm -rf "$T"' EXIT
trap 'exit 130' INT TERM

BIN=$T/bin
STATE=$T/state
LOG=$T/log
FAKE_VENV=$T/venv
FAKE_MODELS=$T/models
FAKE_LOG_DIR=$T/logs
FAKE_RUN_DIR=$T/run
mkdir -p "$BIN" "$STATE" "$LOG" "$FAKE_VENV/bin"

LOCAL=$T/local.env
GOOD_LOCAL=$T/local.good.env
RECIPE=$T/recipe.env
PROFILE_TMP=$T/profile.tmp.env
READY=$T/readiness.txt

cat >"$GOOD_LOCAL" <<EOF
VENV_DIR=$FAKE_VENV
MODELS_ROOT=$FAKE_MODELS
PROFILE=speed
CUDA_VISIBLE_DEVICES=0
API_HOST=127.0.0.1
API_PORT=8000
CPU_CACHE_SIZE_GIB=4.0
RECURRENT_CACHE_SIZE_GIB=2.0
DISK_CACHE_DIR=
DISK_CACHE_SIZE_GIB=50.0
VISION_URLS=0
LOG_DIR=$FAKE_LOG_DIR
RUN_DIR=$FAKE_RUN_DIR
VRAM_MIN_TOTAL_GIB=14.8
VRAM_MIN_FREE_GIB=
SERVER_ARGS_EXTRA=
EOF

# ---- stand-ins ------------------------------------------------------------------------------------------
cat >"$BIN/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
if [ -e "$STUB_STATE/no_nvidia" ]; then
  echo "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver." >&2
  exit 9
fi
case "$*" in
  *--query-compute-apps*)
    [ -f "$STUB_STATE/compute_apps" ] && cat "$STUB_STATE/compute_apps"
    exit 0
    ;;
  *--query-gpu*)
    cat "$STUB_STATE/gpu"
    exit 0
    ;;
  *)
    echo "nvidia-smi stand-in: unsupported args: $*" >&2
    exit 2
    ;;
esac
EOF

cat >"$BIN/ss" <<'EOF'
#!/usr/bin/env bash
echo "State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process"
[ -f "$STUB_STATE/listen" ] && cat "$STUB_STATE/listen"
exit 0
EOF

cat >"$BIN/curl" <<'EOF'
#!/usr/bin/env bash
url=${!#}
code=0
for a in "$@"; do [ "$a" = -w ] && code=1; done
printf 'curl %s\n' "$url" >>"$STUB_LOG/curl.log"
if [ -e "$STUB_STATE/api_down" ]; then
  [ $code = 1 ] && printf '000\n'
  exit 7
fi
case $url in
  http://127.0.0.1:*/health)
    if [ -e "$STUB_STATE/health_503" ]; then
      [ $code = 1 ] && printf '503\n'
      exit 0
    fi
    [ $code = 1 ] && printf '200\n'
    [ $code = 0 ] && echo '{"status":"ok"}'
    ;;
  http://127.0.0.1:*/v1/models)
    cat "$STUB_STATE/models.json"
    ;;
  http://127.0.0.1:*/metrics)
    [ -e "$STUB_STATE/metrics_broken" ] && exit 22
    cat "$STUB_STATE/metrics.txt"
    ;;
  *)
    echo "curl stand-in: unexpected URL $url" >&2
    exit 2
    ;;
esac
EOF

cat >"$FAKE_VENV/bin/python" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "-" ]; then
  if [ -e "$STUB_STATE/no_exl3" ]; then
    printf 'exl3_ver=missing\ntorch_ver=2.11.0+cu128\naiohttp_ok=1\npil_ok=1\nllguidance_ok=1\next_ok=0\next_err=ModuleNotFoundError\n'
    exit 0
  fi
  printf 'exl3_ver=1.7.1+cu128.torch2.11.0\ntorch_ver=2.11.0+cu128\naiohttp_ok=1\npil_ok=1\nllguidance_ok=1\next_ok=1\nhas_dflash2=1\n'
  exit 0
fi
printf '%s\n' "$@" >"$STUB_LOG/server.args"
env | sort >"$STUB_LOG/server.env"
if [ -e "$STUB_STATE/die_immediately" ]; then
  echo "RuntimeError: simulated crash on boot"
  exit 1
fi
if [ -f "$STUB_STATE/server.log.template" ]; then
  cat "$STUB_STATE/server.log.template"
fi
trap 'exit 0' TERM INT
while true; do sleep 1; done
EOF
chmod +x "$BIN"/* "$FAKE_VENV/bin/python"

# ---- fake GPU state helpers -----------------------------------------------------------------------------
set_gpu_4060ti_desktop() {
  # 16380 MiB total, 14950 MiB free (~14.60 GiB free, ~1.4 GiB desktop used)
  echo "NVIDIA GeForce RTX 4060 Ti, 8.9, 16380, 14950, 1430, 12.0, 38, 1, 595.45.04" >"$STATE/gpu"
}
set_gpu_4060ti_headless() {
  # 16380 MiB total, 15990 MiB free (~15.62 GiB free)
  echo "NVIDIA GeForce RTX 4060 Ti, 8.9, 16380, 15990, 390, 10.0, 34, 0, 595.45.04" >"$STATE/gpu"
}
set_gpu_t4_16gb() {
  # Turing sm_75 16 GB
  echo "Tesla T4, 7.5, 15360, 15000, 360, 18.0, 37, 0, 580.65.06" >"$STATE/gpu"
}
set_metrics() {
  cat >"$STATE/metrics.txt" <<EOF
exl3_num_requests_running $1
exl3_num_requests_waiting $2
exl3_prompt_tokens_total 1200
exl3_completion_tokens_total 340
exl3_draft_accepted_total 210
exl3_draft_rejected_total 50
EOF
}
set_good_log() {
  local sm=${1:-89} gpu=${2:-NVIDIA GeForce RTX 4060 Ti} mode=${3:-pinned} draft=${4:-mtp} ctx=${5:-131,072}
  cat >"$STATE/server.log.template" <<EOF
[exl3-server] ExLlamaV3 1.7.1+cu128.torch2.11.0 | torch 2.11.0+cu128 (CUDA 12.8) | GPU: $gpu (sm_${sm}, 15.62 GiB total, 14.60 GiB free)
[exl3-server] kernels: EXL3_INT8_PREFILL=1 EXL3_FP32_GEMV=1 EXL3_INT8_GEMV=2 EXL3_HGEMM_F16ACC=auto EXL3_QC_STAGING=1 EXL3_QC_STAGING_PAGES=128 EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=1
[exl3-server] target+kv loaded in 8.4s | GPU KV cache size: $ctx tokens (quant(4k,4v), recurrent=fp16) | VRAM alloc=13.51 GiB reserved=13.93 GiB
[exl3-server] vision tower loaded ($mode) | VRAM alloc=13.51 GiB reserved=13.93 GiB
[exl3-server] warming up kernels and CUDA graphs...
[exl3-server] generator ready | draft=$draft num_draft=3 sparse_head=16384 hybrid=16 dynamic_draft=False cpu_cache=4.0GiB max_batch=2
[exl3-server] Starting OpenAI server on http://127.0.0.1:8000
[exl3-server] Application startup complete
EOF
}

stop_fake_server() {
  if [ -r "$FAKE_RUN_DIR/exl3-server.pid" ]; then
    local p
    p=$(cat "$FAKE_RUN_DIR/exl3-server.pid" 2>/dev/null || true)
    [ -n "$p" ] && kill -KILL "$p" 2>/dev/null || true
  fi
}

build_state() {
  stop_fake_server
  rm -rf "$STATE" "$LOG" "$FAKE_MODELS" "$FAKE_LOG_DIR" "$FAKE_RUN_DIR" "$T/root"
  mkdir -p "$STATE" "$LOG" "$FAKE_LOG_DIR" "$FAKE_RUN_DIR" "$T/root/proc"
  for d in Qwen4-35B-A3B-EXL3-2.65bpw Qwen4-35B-A3B-EXL3-3.17bpw Qwen3.8-27B-EXL3-SCP-3.00bpw; do
    mkdir -p "$FAKE_MODELS/$d"
    echo '{}' >"$FAKE_MODELS/$d/config.json"
    echo 'stub' >"$FAKE_MODELS/$d/model.safetensors"
  done
  printf 'MemTotal:       32768000 kB\nMemAvailable:   26000000 kB\n' >"$T/root/proc/meminfo"
  set_gpu_4060ti_desktop
  set_metrics 0 0
  set_good_log 89 "NVIDIA GeForce RTX 4060 Ti" pinned mtp "131,072"
  cat >"$STATE/models.json" <<'EOF'
{"object":"list","data":[{"id":"qwen4-35b-a3b-exl3-speed","object":"model","max_model_len":131072,"vision":true,"vision_mode":"pinned","draft_mode":"mtp","cache_quant":"4"}]}
EOF
  cp "$GOOD_LOCAL" "$LOCAL"
  cp "$REPO/config/recipe.env" "$RECIPE"
  cp "$REPO/launch/readiness.txt" "$READY"
}

run() {
  OUT=$(env PATH="$BIN:$PATH" LOCAL_ENV="$LOCAL" RECIPE_ENV="$RECIPE" READINESS_FILE="$READY" \
    PROBE_ROOT="$T/root" STUB_STATE="$STATE" STUB_LOG="$LOG" \
    UP_POLL_S=0 READY_POLL_S=0 SETTLE_S=0 STOP_GRACE_S=2 VERIFY_POLL_S=0 VERIFY_WITHIN_S=0 \
    "$@" 2>&1)
  RC=$?
}

# ---- assertions -----------------------------------------------------------------------------------------
PASS=0 NFAIL=0
failed() {
  NFAIL=$((NFAIL + 1))
  printf 'FAIL: %s\n' "$1" >&2
  [ -n "${2:-}" ] && printf '%s\n' "$2" | head -n 10 | sed 's/^/        /' >&2
  [ -n "${OUT:-}" ] && printf '      last output:\n' >&2 && printf '%s\n' "$OUT" | tail -n 12 | sed 's/^/        /' >&2
}
good() { PASS=$((PASS + 1)); }
eq() { if [ "$2" = "$3" ]; then good; else failed "$1 (want '$2', got '$3')"; fi; }
has() { case $2 in *"$3"*) good ;; *) failed "$1 (missing: $3)" ;; esac; }
lacks() { case $2 in *"$3"*) failed "$1 (unexpected: $3)" ;; *) good ;; esac; }
rc_is() { eq "$1 (exit status)" "$2" "$RC"; }

# =========================================================================================================
echo "== static & hygiene checks"
for f in "$REPO"/launch/lib.sh "$REPO"/launch/up.sh "$REPO"/launch/down.sh "$REPO"/launch/status.sh "$REPO"/tools/setup.sh "$REPO"/tools/check-public.sh "$HERE/launcher_dryrun.sh"; do
  OUT=$(bash -n "$f" 2>&1) && good || failed "bash -n $(basename "$f")"
done
OUT=''
if command -v shellcheck >/dev/null 2>&1; then
  for f in "$REPO"/launch/*.sh "$REPO"/tools/setup.sh "$HERE/launcher_dryrun.sh"; do
    OUT=$(shellcheck -x "$f" 2>&1) && good || failed "shellcheck $(basename "$f")"
  done
  OUT=''
else
  echo "   (shellcheck not installed; skipped)"
fi
for f in launch/up.sh launch/down.sh launch/status.sh tools/setup.sh tools/check-public.sh tools/download.py; do
  [ -x "$REPO/$f" ] && good || failed "$f is not executable"
done

# =========================================================================================================
echo "== config validation (exit 2 before touching hardware)"
build_state
cp "$REPO/local.env.example" "$LOCAL"
run "$UP" --dry-run
rc_is "unedited local.env.example" 2
has "names VENV_DIR" "$OUT" "VENV_DIR"
has "names MODELS_ROOT" "$OUT" "MODELS_ROOT"
run "$STATUS"
rc_is "status.sh with unedited example" 2
run "$DOWN" --verify
rc_is "down.sh --verify with unedited example" 2

build_state
sed -E 's|^VENV_DIR=.*|VENV_DIR=relative/venv|' "$GOOD_LOCAL" >"$LOCAL"
run "$UP" --dry-run
rc_is "relative VENV_DIR rejected" 2

sed -E 's/^API_PORT=.*/API_PORT=70000/' "$GOOD_LOCAL" >"$LOCAL"
run "$UP" --dry-run
rc_is "out-of-range API_PORT rejected" 2

sed -E 's/^PROFILE=.*/PROFILE=nonexistent/' "$GOOD_LOCAL" >"$LOCAL"
run "$UP" --dry-run
rc_is "unknown profile rejected" 2

cp "$GOOD_LOCAL" "$LOCAL"
sed 's/M_CACHE_SIZE=131072/M_CACHE_SIZE=4096/' "$REPO/config/profile.speed.env" >"$PROFILE_TMP"
run PROFILE_ENV="$PROFILE_TMP" "$UP" --dry-run
rc_is "context < 16k rejected" 2
has "context minimum error" "$OUT" "16,384"

sed 's/M_CACHE_QUANT="4"/M_CACHE_QUANT="fp8"/' "$REPO/config/profile.speed.env" >"$PROFILE_TMP"
run PROFILE_ENV="$PROFILE_TMP" "$UP" --dry-run
rc_is "FP8 KV cache rejected for Turing/Ampere parity" 2
has "mentions sm_75/sm_86" "$OUT" "sm_75/sm_86"

run "$UP" --bogus
rc_is "unknown flag rejected" 2
run "$UP" --foreground --wait
rc_is "--foreground + --wait rejected" 2

# =========================================================================================================
echo "== 16 GB profile dry-run checks (RTX 4060 Ti sm_89 & Tesla T4 sm_75)"
build_state
run "$UP" --dry-run
rc_is "RTX 4060 Ti desktop speed --dry-run" 0
has "prints GPU 4060 Ti" "$OUT" "RTX 4060 Ti"
has "prints sm_89 cc 8.9" "$OUT" "8.9"
has "prints 131072" "$OUT" "--cache-size 131072"
has "prints EXL3_NGRAM_STREAM=1" "$OUT" "EXL3_NGRAM_STREAM=1"
has "prints EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=1" "$OUT" "EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=1"
has "prints EXL3_MOE_CPU_PROMOTE=2" "$OUT" "EXL3_MOE_CPU_PROMOTE=2"
has "prints mtp draft mode" "$OUT" "--draft-mode mtp"
has "prints num_draft_tokens 3" "$OUT" "--num-draft-tokens 3"
has "prints dry run complete" "$OUT" "dry run complete: nothing was changed"
lacks "speed has no moe-cpu-split" "$OUT" "--moe-cpu-split"
[ ! -f "$FAKE_RUN_DIR/exl3-server.pid" ] && good || failed "dry-run must not create PID file"

build_state
run "$UP" --profile quality --dry-run
rc_is "RTX 4060 Ti desktop quality --dry-run" 0
has "quality uses 3.17bpw" "$OUT" "Qwen4-35B-A3B-EXL3-3.17bpw"
has "quality uses 262144" "$OUT" "--cache-size 262144"
has "quality uses moe-cpu-split 80" "$OUT" "--moe-cpu-split 80"
has "quality uses moe-pinned-arena" "$OUT" "--moe-pinned-arena"

build_state
set_gpu_4060ti_headless
run "$UP" --profile headless --dry-run
rc_is "RTX 4060 Ti headless 262k --dry-run" 0
has "headless uses 2.65bpw" "$OUT" "Qwen4-35B-A3B-EXL3-2.65bpw"
has "headless uses 262144" "$OUT" "--cache-size 262144"
lacks "headless has no moe-cpu-split" "$OUT" "--moe-cpu-split"

build_state
set_gpu_4060ti_headless
run "$UP" --profile 512k --dry-run
rc_is "RTX 4060 Ti 512k --dry-run" 0
has "512k uses 524288" "$OUT" "--cache-size 524288"
has "512k uses moe-cpu-split 80" "$OUT" "--moe-cpu-split 80"

build_state
set_gpu_t4_16gb
run "$UP" --profile speed --dry-run
rc_is "Tesla T4 sm_75 Turing auto-flags --dry-run" 0
has "Turing auto-enables EXL3_BC_ATTN=0" "$OUT" "EXL3_BC_ATTN=0"
has "Turing auto-enables EXL3_INT8_PREFILL=2" "$OUT" "EXL3_INT8_PREFILL=2"
has "Turing auto-enables EXL3_INT8_GEMV=0" "$OUT" "EXL3_INT8_GEMV=0"

build_state
set_gpu_4060ti_desktop
run "$UP" --profile headless
rc_is "desktop 4060 Ti (14.60 GiB free) refused for headless profile (needs 15.0)" 1
has "headless min free VRAM enforced" "$OUT" "15.0 GiB"

# =========================================================================================================
echo "== preflight refusals (exit 1, nothing started)"
build_state
echo "NVIDIA GeForce RTX 4060 Ti, 8.9, 16380, 15500, 880, 12.0, 38, 0, 535.183.01" >"$STATE/gpu"
run "$UP"
rc_is "old driver 535.x (Debian 12 default) refused" 1
has "mentions driver >= 570" "$OUT" ">= 570"

build_state
echo "Tesla P100-PCIE-16GB, 6.0, 16280, 15900, 380, 25.0, 40, 0, 580.65.06" >"$STATE/gpu"
run "$UP"
rc_is "Pascal sm_60 GPU refused" 1
has "mentions sm_75+" "$OUT" "sm_75+"

build_state
echo "NVIDIA GeForce RTX 2070, 7.5, 8192, 7600, 592, 15.0, 38, 0, 595.45.04" >"$STATE/gpu"
run "$UP"
rc_is "8 GB GPU refused on 16 GB recipe" 1
has "mentions minimum total VRAM" "$OUT" "minimum for 16 GB recipe"

build_state
echo "NVIDIA GeForce RTX 4060 Ti, 8.9, 16380, 10000, 6380, 45.0, 50, 12, 595.45.04" >"$STATE/gpu"
run "$UP"
rc_is "low free VRAM refused" 1
has "mentions free VRAM" "$OUT" "free VRAM is"

build_state
touch "$STATE/no_nvidia"
run "$UP"
rc_is "nvidia-smi failure refused" 1

build_state
echo "LISTEN 0 128 127.0.0.1:8000 0.0.0.0:*" >"$STATE/listen"
run "$UP"
rc_is "port busy refused" 1
has "mentions port 8000" "$OUT" "port 8000 is already in use"

build_state
touch "$STATE/no_exl3"
run "$UP"
rc_is "missing exllamav3 refused" 1

build_state
rm -rf "$FAKE_MODELS/Qwen4-35B-A3B-EXL3-2.65bpw"
run "$UP"
rc_is "missing target weights refused" 1

# =========================================================================================================
echo "== full lifecycle: up --wait, status, down"
build_state
run "$UP" --wait
rc_is "RTX 4060 Ti up --wait" 0
has "READY on 4060 Ti" "$OUT" "READY: qwen4-35b-a3b-exl3-speed"
has "readiness KV confirmed" "$OUT" "GPU KV cache size: 131,072 tokens"

run "$STATUS"
rc_is "status.sh healthy" 0
has "status shows running" "$OUT" "running (PID"
has "status shows /health 200" "$OUT" "200"
has "status shows ctx=131072" "$OUT" "ctx=131072"

run "$UP"
rc_is "second up.sh refused while running" 1
has "names already running" "$OUT" "already running"

set_metrics 2 0
run "$DOWN"
rc_is "down.sh refuses with running requests" 1
has "mentions running requests" "$OUT" "2 request(s) are running"

set_metrics 0 3
run "$DOWN"
rc_is "down.sh refuses with waiting requests" 1
has "mentions waiting requests" "$OUT" "3 request(s) are waiting"

touch "$STATE/metrics_broken"
run "$DOWN"
rc_is "down.sh refuses when /metrics unreadable" 1
rm -f "$STATE/metrics_broken"

run "$DOWN" --verify
rc_is "down.sh --verify fails while server runs" 1

set_metrics 0 0
run "$DOWN"
rc_is "down.sh stops cleanly when idle" 0
has "stopped cleanly" "$OUT" "stopped cleanly"

run "$DOWN" --verify
rc_is "down.sh --verify passes after stop" 0

run "$STATUS"
rc_is "status.sh reports unhealthy when stopped" 1

# Readiness failure tests
build_state
printf '[exl3-server] loading\ntorch.OutOfMemoryError: CUDA out of memory\n' >"$STATE/server.log.template"
run "$UP" --wait
rc_is "up --wait aborts on OutOfMemoryError" 1
has "names fail rule" "$OUT" "fail rule /OutOfMemoryError/"
stop_fake_server

build_state
sed 's/vision tower loaded (pinned)/vision tower disabled/' "$STATE/server.log.template" >"$T/bad_vis.log"
mv "$T/bad_vis.log" "$STATE/server.log.template"
run "$UP" --wait
rc_is "up --wait aborts if vision is disabled" 1
stop_fake_server

build_state
touch "$STATE/api_down"
run "$UP" --wait
rc_is "up --wait fails if /health unreachable" 1
stop_fake_server

# =========================================================================================================
echo
if [ "$NFAIL" -eq 0 ]; then
  echo "launcher_dryrun: $PASS passed, 0 failed"
  exit 0
fi
echo "launcher_dryrun: $PASS passed, $NFAIL failed" >&2
exit 1
