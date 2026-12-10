# shellcheck shell=bash disable=SC2034
# launch/lib.sh -- helpers shared by up.sh, down.sh and status.sh (sourced, never executed).
#
#   load_config [profile]  reads and validates local.env, config/recipe.env and config/profile.<name>.env
#   probe_local <out.kv>   read-only facts about GPU, VRAM, compute capability, venv, weights, port & PID
#   server_launch_cmd      formats the exact environment + python command (used by both real start & --dry-run)
#   api_get / api_code / metric_val / models_summary
#
# Files:
#   local.env                    $LOCAL_ENV,   default <repo>/local.env
#   config/recipe.env            $RECIPE_ENV,  default <repo>/config/recipe.env
#   config/profile.<name>.env    $PROFILE_ENV, default <repo>/config/profile.<PROFILE>.env
#
# Needs bash 4+, awk, grep, sed, ss, curl, nvidia-smi, and the configured Python venv.

export LC_ALL=C
LAUNCH_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(dirname "$LAUNCH_DIR")

# Timing (seconds). Offline tests override these via environment variables.
UP_POLL_S=${UP_POLL_S:-2}
UP_WITHIN_S=${UP_WITHIN_S:-15}
READY_POLL_S=${READY_POLL_S:-2}
SETTLE_S=${SETTLE_S:-2}
STALL_WARN_MIN=${STALL_WARN_MIN:-3}
STOP_GRACE_S=${STOP_GRACE_S:-15}
VERIFY_WITHIN_S=${VERIFY_WITHIN_S:-20}
VERIFY_POLL_S=${VERIFY_POLL_S:-2}

# ---- output ---------------------------------------------------------------------------------------------
if [ -t 1 ]; then
  C_RED=$'\033[31m' C_GRN=$'\033[32m' C_YEL=$'\033[33m' C_OFF=$'\033[0m'
else
  C_RED='' C_GRN='' C_YEL='' C_OFF=''
fi
say()  { printf '%s %s\n' "$(date +%T)" "$*"; }
ok()   { printf '%s %sok%s    %s\n' "$(date +%T)" "$C_GRN" "$C_OFF" "$*"; }
warn() { printf '%s %swarn%s  %s\n' "$(date +%T)" "$C_YEL" "$C_OFF" "$*" >&2; }
bad()  { printf '%s %sFAIL%s  %s\n' "$(date +%T)" "$C_RED" "$C_OFF" "$*" >&2; }
die()  { bad "$1"; exit "${2:-1}"; }   # 1 = gate failed, 2 = usage or config error

# ---- small helpers --------------------------------------------------------------------------------------
fge() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }
flt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 < b + 0) }'; }
is_num() { case ${1:-} in '' | . | *[!0-9.]* | *.*.*) return 1 ;; esac; return 0; }
trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}; printf '%s' "$s"; }
gib() { awk -v b="${1:-0}" 'BEGIN { printf "%.2f", b / 1073741824 }'; }
mib_to_gib() { awk -v m="${1:-0}" 'BEGIN { printf "%.2f", m / 1024 }'; }

pid_alive() {
  local p=${1:-} st
  [[ $p =~ $RE_INT ]] || return 1
  kill -0 "$p" 2>/dev/null || return 1
  if [ -r "/proc/$p/stat" ]; then
    st=$(awk '{ print $3 }' "/proc/$p/stat" 2>/dev/null || true)
    [ "$st" = Z ] && return 1
  fi
  return 0
}

q() {
  case $1 in
    '') printf "''" ;;
    *[!A-Za-z0-9_@%+=:,./-]*) printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")" ;;
    *) printf '%s' "$1" ;;
  esac
}

# ---- configuration validation ---------------------------------------------------------------------------
RE_PATH='^/[A-Za-z0-9_./+@%=,~-]+$'
RE_HOST='^[A-Za-z0-9][A-Za-z0-9._:-]*$'
RE_PORT='^[0-9]{1,5}$'
RE_INT='^[0-9]+$'
RE_PROFILE='^[a-z0-9][a-z0-9_-]*$'
RE_GPU_IDX='^[0-9]+$'

CFG_ERRORS=()
cfg_err() { CFG_ERRORS[${#CFG_ERRORS[@]}]=$1; }
cfg_fail_if_errors() {
  local e
  if [ "${#CFG_ERRORS[@]}" -gt 0 ]; then
    bad "$1 has ${#CFG_ERRORS[@]} problem(s):"
    for e in "${CFG_ERRORS[@]}"; do printf '          - %s\n' "$e" >&2; done
    exit 2
  fi
}

is_placeholder() { case $1 in *CHANGE_ME* | *'<'*'>'*) return 0 ;; esac; return 1; }

check_var() {
  local name=$1 re=$2 hint=$3 val
  val=${!name:-}
  if [ -z "$val" ]; then
    cfg_err "$name is not set ($hint)"
  elif is_placeholder "$val"; then
    cfg_err "$name still has the example value '$val' ($hint)"
  elif ! [[ $val =~ $re ]]; then
    cfg_err "$name='$val' is not valid ($hint)"
  fi
  return 0
}

render_file() {
  R_MODELS_ROOT=$MODELS_ROOT \
  R_API_HOST=$API_HOST \
  R_API_PORT=$API_PORT \
  R_CPU_CACHE_SIZE_GIB=$CPU_CACHE_SIZE_GIB \
  R_RECURRENT_CACHE_SIZE_GIB=$RECURRENT_CACHE_SIZE_GIB \
  R_DISK_CACHE_DIR=$DISK_CACHE_DIR \
  R_DISK_CACHE_SIZE_GIB=$DISK_CACHE_SIZE_GIB \
  R_REPO_DIR=$REPO_DIR \
  R_PROFILE=$PROFILE \
  awk '
    BEGIN {
      n = split("MODELS_ROOT API_HOST API_PORT CPU_CACHE_SIZE_GIB RECURRENT_CACHE_SIZE_GIB DISK_CACHE_DIR DISK_CACHE_SIZE_GIB REPO_DIR PROFILE", names, " ")
    }
    {
      line = $0
      for (i = 1; i <= n; i++) {
        key = "@" names[i] "@"
        val = ENVIRON["R_" names[i]]
        out = ""
        while ((p = index(line, key)) > 0) {
          out = out substr(line, 1, p - 1) val
          line = substr(line, p + length(key))
        }
        line = out line
      }
      print line
    }' "$1" >"$2"
}

source_rendered() {
  local src=$1 rendered left
  rendered=$(mktemp "${TMPDIR:-/tmp}/exl3-cfg.XXXXXX") || die "cannot create temporary file" 2
  render_file "$src" "$rendered"
  left=$(grep -oE '@[A-Z][A-Z0-9_]*@' "$rendered" | sort -u | tr '\n' ' ' || true)
  if [ -n "$left" ]; then
    rm -f "$rendered"
    cfg_err "$src has unknown placeholder(s): $left"
    cfg_fail_if_errors "$src"
  fi
  if ! bash -n "$rendered" 2>/dev/null; then
    rm -f "$rendered"
    die "$src has a shell syntax error (check: bash -n $src)" 2
  fi
  # shellcheck disable=SC1090
  . "$rendered" || true
  rm -f "$rendered"
}

load_config() {
  local profile_override=${1:-}
  LOCAL_FILE=${LOCAL_ENV:-$REPO_DIR/local.env}
  RECIPE_FILE=${RECIPE_ENV:-$REPO_DIR/config/recipe.env}

  if [ ! -r "$LOCAL_FILE" ]; then
    die "local configuration not found: $LOCAL_FILE
        Copy local.env.example to local.env and fill in VENV_DIR and MODELS_ROOT." 2
  fi
  [ -r "$RECIPE_FILE" ] || die "recipe configuration not found: $RECIPE_FILE" 2
  bash -n "$LOCAL_FILE" 2>/dev/null || die "$LOCAL_FILE has a shell syntax error (check: bash -n $LOCAL_FILE)" 2

  # Clear before sourcing so prior shell exports cannot mask missing local.env values
  unset VENV_DIR MODELS_ROOT PROFILE CUDA_VISIBLE_DEVICES API_HOST API_PORT \
        CPU_CACHE_SIZE_GIB RECURRENT_CACHE_SIZE_GIB DISK_CACHE_DIR DISK_CACHE_SIZE_GIB \
        VISION_URLS LOG_DIR RUN_DIR VRAM_MIN_TOTAL_GIB VRAM_MIN_FREE_GIB SERVER_ARGS_EXTRA
  # shellcheck disable=SC1090
  . "$LOCAL_FILE" || true

  PROFILE=${profile_override:-${PROFILE:-speed}}
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
  API_HOST=${API_HOST:-127.0.0.1}
  API_PORT=${API_PORT:-8000}
  CPU_CACHE_SIZE_GIB=${CPU_CACHE_SIZE_GIB:-4.0}
  RECURRENT_CACHE_SIZE_GIB=${RECURRENT_CACHE_SIZE_GIB:-2.0}
  DISK_CACHE_DIR=${DISK_CACHE_DIR:-}
  DISK_CACHE_SIZE_GIB=${DISK_CACHE_SIZE_GIB:-50.0}
  VISION_URLS=${VISION_URLS:-0}
  LOG_DIR=${LOG_DIR:-$REPO_DIR/logs}
  RUN_DIR=${RUN_DIR:-$REPO_DIR/run}
  VRAM_MIN_TOTAL_GIB=${VRAM_MIN_TOTAL_GIB:-14.8}
  VRAM_MIN_FREE_GIB=${VRAM_MIN_FREE_GIB:-}
  SERVER_ARGS_EXTRA=${SERVER_ARGS_EXTRA:-}

  CFG_ERRORS=()
  check_var VENV_DIR "$RE_PATH" "absolute path to the Python 3.12 venv (run tools/setup.sh)"
  check_var MODELS_ROOT "$RE_PATH" "absolute path holding the downloaded model directories"
  check_var PROFILE "$RE_PROFILE" "profile name, e.g. quality or speed"
  check_var CUDA_VISIBLE_DEVICES "$RE_GPU_IDX" "single GPU index (e.g. 0)"
  check_var API_HOST "$RE_HOST" "listen address, e.g. 127.0.0.1 or 0.0.0.0"
  check_var API_PORT "$RE_PORT" "TCP port 1..65535"
  if [[ ${API_PORT:-} =~ $RE_PORT ]]; then
    if [ "$API_PORT" -lt 1 ] || [ "$API_PORT" -gt 65535 ]; then
      cfg_err "API_PORT=$API_PORT must be between 1 and 65535"
    fi
  fi
  is_num "$CPU_CACHE_SIZE_GIB" || cfg_err "CPU_CACHE_SIZE_GIB='$CPU_CACHE_SIZE_GIB' must be a number"
  is_num "$RECURRENT_CACHE_SIZE_GIB" || cfg_err "RECURRENT_CACHE_SIZE_GIB='$RECURRENT_CACHE_SIZE_GIB' must be a number"
  is_num "$DISK_CACHE_SIZE_GIB" || cfg_err "DISK_CACHE_SIZE_GIB='$DISK_CACHE_SIZE_GIB' must be a number"
  is_num "$VRAM_MIN_TOTAL_GIB" || cfg_err "VRAM_MIN_TOTAL_GIB='$VRAM_MIN_TOTAL_GIB' must be a number"
  if [ -n "$VRAM_MIN_FREE_GIB" ] && ! is_num "$VRAM_MIN_FREE_GIB"; then
    cfg_err "VRAM_MIN_FREE_GIB='$VRAM_MIN_FREE_GIB' must be a number"
  fi
  if [ -n "$DISK_CACHE_DIR" ] && ! [[ $DISK_CACHE_DIR =~ $RE_PATH ]]; then
    cfg_err "DISK_CACHE_DIR='$DISK_CACHE_DIR' must be an absolute path without spaces"
  fi
  case $VISION_URLS in 0 | 1) ;; *) cfg_err "VISION_URLS must be 0 or 1 (got '$VISION_URLS')" ;; esac
  check_var LOG_DIR "$RE_PATH" "absolute path for log files"
  check_var RUN_DIR "$RE_PATH" "absolute path for PID/state files"
  cfg_fail_if_errors "$LOCAL_FILE"

  PROFILE_FILE=${PROFILE_ENV:-$REPO_DIR/config/profile.${PROFILE}.env}
  if [ ! -r "$PROFILE_FILE" ]; then
    die "profile configuration not found: $PROFILE_FILE (available profiles: $(ls "$REPO_DIR"/config/profile.*.env 2>/dev/null | sed -E 's|.*/profile\.([^.]+)\.env|\1|' | tr '\n' ' '))" 2
  fi

  M_ENV=()
  M_ENV_EXTRA=()
  unset M_PROFILE_DESC M_SERVED_NAME M_MODEL_DIR M_DRAFT_MODE M_DRAFT_MODEL_DIR \
        M_NUM_DRAFT_TOKENS M_CACHE_QUANT M_CACHE_SIZE M_CHUNK_SIZE M_MAX_BATCH_SIZE \
        M_AUTOSPLIT_MAX_BATCH_SIZE M_MOE_CPU_SPLIT M_MOE_PINNED_ARENA M_EMBED_STREAM \
        M_VISION_MODE M_VISION_MIN_FREE_GIB M_IMAGE_MAX_PIXELS \
        M_DEFAULT_MAX_TOKENS M_DEFAULT_THINKING M_DEFAULT_REASONING_EFFORT \
        M_DEFAULT_TEMPERATURE M_DEFAULT_TOP_P M_DEFAULT_TOP_K M_DEFAULT_REPETITION_PENALTY \
        M_SPARSE_DRAFT_HEAD M_HYBRID_DRAFT_TOKENS M_DYNAMIC_DRAFT M_RECURRENT_STATE_FP32 \
        M_MIN_VRAM_FREE_GIB

  source_rendered "$RECIPE_FILE"
  source_rendered "$PROFILE_FILE"

  CFG_ERRORS=()
  [ -n "${M_MODEL_DIR:-}" ] || cfg_err "M_MODEL_DIR is not set"
  [ -n "${M_SERVED_NAME:-}" ] || cfg_err "M_SERVED_NAME is not set"
  case ${M_DRAFT_MODE:-none} in
    dflash2)
      [ -n "${M_DRAFT_MODEL_DIR:-}" ] || cfg_err "M_DRAFT_MODE=dflash2 requires M_DRAFT_MODEL_DIR"
      ;;
    mtp | none) ;;
    *) cfg_err "M_DRAFT_MODE must be dflash2, mtp, or none (got '${M_DRAFT_MODE:-}')" ;;
  esac
  if ! [[ ${M_CACHE_SIZE:-} =~ $RE_INT ]]; then
    cfg_err "M_CACHE_SIZE='${M_CACHE_SIZE:-}' must be an integer"
  elif [ "${ALLOW_SHORT_CONTEXT:-0}" != 1 ] && [ "$M_CACHE_SIZE" -lt 16384 ]; then
    cfg_err "M_CACHE_SIZE=$M_CACHE_SIZE is below the 16,384-token minimum (set ALLOW_SHORT_CONTEXT=1 to override)"
  fi
  case ${M_CACHE_QUANT:-} in
    *fp8* | *FP8* | *nvfp4* | *NVFP4*)
      cfg_err "M_CACHE_QUANT='$M_CACHE_QUANT' is not compatible with Turing/Ampere (sm_75/sm_86); use Hadamard integer bitwidths (e.g. '4', '5,5') or 'fp16'"
      ;;
  esac
  case ${M_VISION_MODE:-auto} in
    auto | resident | pinned | off) ;;
    *) cfg_err "M_VISION_MODE must be auto, resident, pinned, or off (got '${M_VISION_MODE:-}')" ;;
  esac
  cfg_fail_if_errors "$PROFILE_FILE"

  # Effective minimum free VRAM (local.env overrides profile default if non-empty)
  EFFECTIVE_MIN_FREE_GIB=${VRAM_MIN_FREE_GIB:-${M_MIN_VRAM_FREE_GIB:-13.5}}
  SERVED_NAME=$M_SERVED_NAME
  PYTHON_BIN="$VENV_DIR/bin/python"
  PID_FILE="$RUN_DIR/exl3-server.pid"
  META_FILE="$RUN_DIR/exl3-server.meta"
  LOG_FILE="$LOG_DIR/exl3-server.log"
  API_CONNECT_HOST="$API_HOST"
  if [ "$API_CONNECT_HOST" = "0.0.0.0" ] || [ "$API_CONNECT_HOST" = "::" ]; then
    API_CONNECT_HOST="127.0.0.1"
  fi

  # Assemble exact environment + argv arrays used by both real launch and --dry-run
  SERVER_ENV=(
    "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "${M_ENV[@]}"
  )
  if [ "${#M_ENV_EXTRA[@]}" -gt 0 ]; then
    SERVER_ENV+=("${M_ENV_EXTRA[@]}")
  fi
  SERVER_CMD=(
    "$PYTHON_BIN" "-u" "$REPO_DIR/server/openai_server.py"
    "--model-dir" "$M_MODEL_DIR"
    "--served-model-name" "$M_SERVED_NAME"
    "--host" "$API_HOST"
    "--port" "$API_PORT"
    "--cache-size" "$M_CACHE_SIZE"
    "--cache-quant" "${M_CACHE_QUANT:-4}"
    "--chunk-size" "${M_CHUNK_SIZE:-2048}"
    "--max-batch-size" "${M_MAX_BATCH_SIZE:-2}"
    "--autosplit-max-batch-size" "${M_AUTOSPLIT_MAX_BATCH_SIZE:-1}"
    "--cpu-cache-size" "$CPU_CACHE_SIZE_GIB"
    "--recurrent-cache-size" "$RECURRENT_CACHE_SIZE_GIB"
    "--draft-mode" "${M_DRAFT_MODE:-none}"
    "--sparse-draft-head" "${M_SPARSE_DRAFT_HEAD:-0}"
    "--hybrid-draft-tokens" "${M_HYBRID_DRAFT_TOKENS:-0}"
    "--vision" "${M_VISION_MODE:-auto}"
    "--vision-resident-min-free-gib" "${M_VISION_MIN_FREE_GIB:-2.5}"
    "--image-max-pixels" "${M_IMAGE_MAX_PIXELS:-1048576}"
    "--default-temperature" "${M_DEFAULT_TEMPERATURE:-1.0}"
    "--default-top-p" "${M_DEFAULT_TOP_P:-0.95}"
    "--default-top-k" "${M_DEFAULT_TOP_K:-20}"
    "--default-repetition-penalty" "${M_DEFAULT_REPETITION_PENALTY:-1.0}"
    "--default-max-tokens" "${M_DEFAULT_MAX_TOKENS:-16384}"
    "--default-thinking" "${M_DEFAULT_THINKING:-1}"
    "--default-reasoning-effort" "${M_DEFAULT_REASONING_EFFORT:-high}"
  )
  if [ "${M_MOE_CPU_SPLIT:-0}" -gt 0 ] 2>/dev/null; then
    SERVER_CMD+=("--moe-cpu-split" "$M_MOE_CPU_SPLIT")
  fi
  if [ "${M_MOE_PINNED_ARENA:-0}" = "1" ]; then
    SERVER_CMD+=("--moe-pinned-arena")
  fi
  if [ "${M_EMBED_STREAM:-0}" = "1" ]; then
    SERVER_CMD+=("--embed-stream")
  fi
  if [ "${M_DRAFT_MODE:-none}" = "dflash2" ]; then
    SERVER_CMD+=("--draft-model-dir" "$M_DRAFT_MODEL_DIR")
  fi
  if [ -n "${M_NUM_DRAFT_TOKENS:-}" ]; then
    SERVER_CMD+=("--num-draft-tokens" "$M_NUM_DRAFT_TOKENS")
  fi
  if [ "${M_DYNAMIC_DRAFT:-0}" = "1" ]; then
    SERVER_CMD+=("--dynamic-draft")
  fi
  if [ "${M_RECURRENT_STATE_FP32:-0}" = "1" ]; then
    SERVER_CMD+=("--recurrent-state-fp32")
  fi
  if [ -n "$DISK_CACHE_DIR" ]; then
    SERVER_CMD+=("--disk-cache-dir" "$DISK_CACHE_DIR" "--disk-cache-size" "$DISK_CACHE_SIZE_GIB")
  fi
  if [ "$VISION_URLS" = "1" ]; then
    SERVER_CMD+=("--vision-allow-urls")
  fi
  if [ -n "$SERVER_ARGS_EXTRA" ]; then
    local extra_arr=()
    if ! eval "extra_arr=( $SERVER_ARGS_EXTRA )" 2>/dev/null; then
      die "SERVER_ARGS_EXTRA cannot be parsed into shell words (unbalanced quotes?)" 2
    fi
    if [ "${#extra_arr[@]}" -gt 0 ]; then
      SERVER_CMD+=("${extra_arr[@]}")
    fi
  fi
}

# ---- read-only probe ------------------------------------------------------------------------------------
probe_local() {
  local out=$1 level=${2:-full} root=${PROBE_ROOT:-}
  {
    kv() { printf '%s=%s\n' "$1" "$2"; }

    # GPU telemetry via nvidia-smi
    local smi g_name g_cc g_tot g_free g_used g_pw g_tc g_ut g_drv apps
    if smi=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
      --query-gpu=name,compute_cap,memory.total,memory.free,memory.used,power.draw,temperature.gpu,utilization.gpu,driver_version \
      --format=csv,noheader,nounits 2>&1); then
      IFS=, read -r g_name g_cc g_tot g_free g_used g_pw g_tc g_ut g_drv <<<"$(printf '%s\n' "$smi" | head -1)"
      kv gpu_ok 1
      kv gpu_name "$(trim "$g_name")"
      kv gpu_cc "$(trim "$g_cc")"
      kv gpu_mem_total_mib "$(trim "$g_tot")"
      kv gpu_mem_free_mib "$(trim "$g_free")"
      kv gpu_mem_used_mib "$(trim "$g_used")"
      kv gpu_power_w "$(trim "$g_pw")"
      kv gpu_temp_c "$(trim "$g_tc")"
      kv gpu_util "$(trim "$g_ut")"
      kv gpu_driver "$(trim "${g_drv:-}")"
      apps=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' 'NF >= 1 { gsub(/[[:space:]]/, "", $1); if ($1 ~ /^[0-9]+$/) printf "%s ", $1 }' || true)
      kv gpu_compute_pids "$(trim "$apps")"
    else
      kv gpu_ok 0
      kv gpu_err "$(printf '%s' "$smi" | head -c 200 | tr '\n' ' ')"
    fi

    # Host memory
    awk '/^MemAvailable:/ { a = $2 } /^MemTotal:/ { t = $2 }
         END { printf "mem_avail_gib=%.1f\nmem_total_gib=%.1f\n", a / 1048576, t / 1048576 }' \
      "$root/proc/meminfo" 2>/dev/null || true

    # Existing server PID
    local pid='' alive=0
    if [ -r "$PID_FILE" ]; then
      pid=$(trim "$(head -n 1 "$PID_FILE" 2>/dev/null || true)")
      if pid_alive "$pid"; then
        alive=1
      fi
    fi
    kv server_pid "$pid"
    kv server_alive "$alive"

    if [ "$level" = full ]; then
      # Port check
      local busy
      busy=$( (ss -ltn 2>/dev/null || true) | awk -v p=":$API_PORT" \
        'NR > 1 { l = $4; if (substr(l, length(l) - length(p) + 1) == p) printf "%s ", l }' )
      kv port_busy "$(trim "$busy")"

      # Venv & Python packages check
      if [ -x "$PYTHON_BIN" ]; then
        kv venv_ok 1
        "$PYTHON_BIN" - <<'PY' 2>/dev/null || echo "py_probe_err=1"
import importlib, importlib.metadata
def ver(pkg):
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "missing"
print("exl3_ver=" + ver("exllamav3"))
print("torch_ver=" + ver("torch"))
print("aiohttp_ok=" + ("1" if importlib.util.find_spec("aiohttp") else "0"))
print("pil_ok=" + ("1" if importlib.util.find_spec("PIL") else "0"))
print("llguidance_ok=" + ("1" if importlib.util.find_spec("llguidance") else "0"))
try:
    from exllamav3.ext import exllamav3_ext as ext
    print("ext_ok=1")
    print("has_dflash2=" + ("1" if getattr(ext, "HAS_DFLASH2", False) else "0"))
except Exception as e:
    print("ext_ok=0")
    print("ext_err=" + str(e).replace("\n", " ")[:180])
PY
      else
        kv venv_ok 0
      fi

      # Model & draft directories
      local py_dir_cmd='
import os, sys
prefix, root = sys.argv[1], sys.argv[2]
if not os.path.isdir(root):
    print(f"{prefix}_files=-1\n{prefix}_bytes=-1\n{prefix}_cfg=0\n{prefix}_st=0")
else:
    n = b = st = 0
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != ".cache"]
        for f in files:
            p = os.path.join(d, f)
            try:
                b += os.path.getsize(p)
                n += 1
                if f.endswith(".safetensors"):
                    st += 1
            except OSError:
                pass
    cfg = 1 if os.path.isfile(os.path.join(root, "config.json")) else 0
    print(f"{prefix}_files={n}\n{prefix}_bytes={b}\n{prefix}_cfg={cfg}\n{prefix}_st={st}")
'
      local py_helper
      py_helper=$(command -v python3 2>/dev/null || printf '%s' "$PYTHON_BIN")
      if [ -x "$py_helper" ]; then
        "$py_helper" -c "$py_dir_cmd" model "$M_MODEL_DIR"
        if [ "${M_DRAFT_MODE:-none}" = "dflash2" ]; then
          "$py_helper" -c "$py_dir_cmd" draft "$M_DRAFT_MODEL_DIR"
        fi
      fi
    fi
  } >"$out"
}

pget() { awk -v k="$2" 'index($0, k "=") == 1 { print substr($0, length(k) + 2); exit }' "$1" 2>/dev/null || true; }

# ---- display formatted launch command -------------------------------------------------------------------
print_launch_cmd() {
  local i e
  printf '  env \\\n'
  for e in "${SERVER_ENV[@]}"; do
    printf '    %s \\\n' "$(q "$e")"
  done
  printf '    %s' "$(q "${SERVER_CMD[0]}")"
  for ((i = 1; i < ${#SERVER_CMD[@]}; i++)); do
    case ${SERVER_CMD[$i]} in
      --*) printf ' \\\n    %s' "$(q "${SERVER_CMD[$i]}")" ;;
      *)   printf ' %s' "$(q "${SERVER_CMD[$i]}")" ;;
    esac
  done
  printf '\n'
}

# ---- HTTP API helpers -----------------------------------------------------------------------------------
api_get() {
  curl -s -m 8 "http://${API_CONNECT_HOST}:${API_PORT}$1" 2>/dev/null || true
}

api_code() {
  local c
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}\n' "http://${API_CONNECT_HOST}:${API_PORT}$1" 2>/dev/null | tail -n 1 || true)
  printf '%s' "${c:-000}"
}

metric_val() {
  awk -v k="$1" '$1 == k { print $2; found = 1; exit } END { if (!found) print "unknown" }' "$2" 2>/dev/null || echo unknown
}

models_summary() {
  python3 -c '
import json, sys
try:
    for m in json.load(sys.stdin).get("data", []):
        print(
            m.get("id", "?"),
            m.get("max_model_len", "?"),
            m.get("vision_mode", "?"),
            m.get("draft_mode", "?"),
            m.get("cache_quant", "?"),
        )
except Exception:
    pass
'
}
