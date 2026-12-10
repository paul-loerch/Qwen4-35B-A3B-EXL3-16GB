#!/usr/bin/env bash
# tools/setup.sh -- zero-compiler Linux environment setup for Qwen4-35B-A3B EXL3 (16 GB NVIDIA GPUs).
#
# Tested on Omarchy / Arch Linux, Debian 12/13, and Ubuntu 22.04/24.04/26.04.
# Creates a standalone Python 3.12 virtualenv via uv and installs PyTorch 2.11.0+cu128
# plus the prebuilt ExLlamaV3 1.7.1 wheel (no nvcc required!).
#
# Usage:
#   tools/setup.sh [--venv DIR] [--download speed|headless|quality|512k|all] [--models-root DIR]
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

VENV_DIR="$REPO/.venv"
DOWNLOAD_TARGET=""
MODELS_ROOT="${HOME}/models"

EXL3_WHEEL_URL="https://github.com/turboderp-org/exllamav3/releases/download/v1.7.1/exllamav3-1.7.1+cu128.torch2.11.0-cp312-cp312-linux_x86_64.whl"

abs_path() {
  local p=$1
  case $p in
    "~") p=$HOME ;;
    "~/"*) p="$HOME/${p#~/}" ;;
  esac
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p"
  elif [[ $p = /* ]]; then
    printf '%s\n' "$p"
  else
    printf '%s/%s\n' "$(pwd)" "$p"
  fi
}

usage() {
  cat <<'EOF'
usage: tools/setup.sh [--venv DIR] [--download TARGET] [--models-root DIR]
  --venv DIR          path to create/update the Python 3.12 venv (default: <repo>/.venv)
  --download TARGET   optionally download pinned weights after setup (speed|headless|quality|512k|all)
  --models-root DIR   directory for downloaded model weights (default: ~/models)
EOF
}

while [ $# -gt 0 ]; do
  case $1 in
    --venv)
      [ $# -ge 2 ] || { echo "FAIL: --venv requires a directory path" >&2; exit 2; }
      VENV_DIR=$2; shift
      ;;
    --venv=*)        VENV_DIR=${1#*=} ;;
    --download)
      [ $# -ge 2 ] || { echo "FAIL: --download requires a target" >&2; exit 2; }
      DOWNLOAD_TARGET=$2; shift
      ;;
    --download=*)    DOWNLOAD_TARGET=${1#*=} ;;
    --models-root)
      [ $# -ge 2 ] || { echo "FAIL: --models-root requires a directory path" >&2; exit 2; }
      MODELS_ROOT=$2; shift
      ;;
    --models-root=*) MODELS_ROOT=${1#*=} ;;
    -h | --help)     usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

VENV_DIR=$(abs_path "$VENV_DIR")
MODELS_ROOT=$(abs_path "$MODELS_ROOT")
case "$VENV_DIR" in *[[:space:]]*) echo "FAIL: --venv path must not contain spaces: $VENV_DIR" >&2; exit 2 ;; esac
case "$MODELS_ROOT" in *[[:space:]]*) echo "FAIL: --models-root path must not contain spaces: $MODELS_ROOT" >&2; exit 2 ;; esac

missing_sys=()
command -v curl >/dev/null 2>&1 || missing_sys+=("curl")
command -v ss   >/dev/null 2>&1 || missing_sys+=("ss (iproute2)")
command -v gcc  >/dev/null 2>&1 || missing_sys+=("gcc (needed by Triton first-run JIT)")
if [ "${#missing_sys[@]}" -gt 0 ]; then
  echo "WARNING: missing system tool(s): ${missing_sys[*]}" >&2
  echo "  Debian / Ubuntu:  sudo apt update && sudo apt install -y curl iproute2 gcc" >&2
  echo "  Omarchy / Arch:   sudo pacman -S curl iproute2 base-devel" >&2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "FAIL: uv is not installed." >&2
  echo "  Debian / Ubuntu / any Linux:  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  echo "  Omarchy / Arch Linux:         sudo pacman -S uv" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)
  drv_major=${drv%%.*}
  if [[ $drv_major =~ ^[0-9]+$ ]] && [ "$drv_major" -lt 570 ]; then
    echo "WARNING: NVIDIA driver ${drv} detected (< 570). PyTorch 2.11+cu128 requires NVIDIA driver >= 570." >&2
    echo "  Debian 12 (Bookworm) ships 535.x in non-free; install >= 570 from NVIDIA's official CUDA repo:" >&2
    echo "  https://developer.nvidia.com/cuda-downloads" >&2
  fi
fi

echo "[setup] creating Python 3.12 venv at $VENV_DIR"
uv venv --python 3.12 "$VENV_DIR"

echo "[setup] installing PyTorch 2.11.0+cu128"
uv pip install --python "$VENV_DIR/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0 torchvision==0.26.0

echo "[setup] installing prebuilt ExLlamaV3 1.7.1 (cu128 / torch 2.11 / cp312) and runtime dependencies"
uv pip install --python "$VENV_DIR/bin/python" \
  "$EXL3_WHEEL_URL" \
  "aiohttp>=3.11" \
  "huggingface-hub>=2.0" \
  "hf-xet>=1.4" \
  "transformers>=5.0" \
  "tokenizers>=0.21" \
  "llguidance>=1.5" \
  "pillow>=11.0" \
  "pyyaml>=6.0" \
  "pydantic>=2.10" \
  "datasets>=3.0" \
  "tabulate>=0.9" \
  "zstandard>=0.23"

echo "[setup] verifying CUDA, ExLlamaV3 extension, and GPU compatibility"
"$VENV_DIR/bin/python" - <<'PY'
import importlib.metadata, sys, torch
from exllamav3.ext import exllamav3_ext as ext

print("  torch:     ", torch.__version__, "CUDA:", torch.version.cuda, "available:", torch.cuda.is_available())
print("  exllamav3: ", importlib.metadata.version("exllamav3"))
print("  DFlash2:   ", getattr(ext, "HAS_DFLASH2", False))
print("  sparse_hd: ", hasattr(ext, "sparse_head_argmax"))
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  GPU 0:      {name} (sm_{cc[0]}{cc[1]}, {vram:.2f} GiB)")
    if cc < (7, 5):
        print("  WARNING: compute capability < 7.5; NVIDIA Turing (sm_75+) or newer required", file=sys.stderr)
else:
    print("  WARNING: torch.cuda.is_available() is False", file=sys.stderr)
PY

if [ -n "$DOWNLOAD_TARGET" ]; then
  echo "[setup] downloading pinned weights ($DOWNLOAD_TARGET) -> $MODELS_ROOT"
  "$VENV_DIR/bin/python" "$REPO/tools/download.py" "$DOWNLOAD_TARGET" --models-root "$MODELS_ROOT"
fi

echo
echo "[setup] done. Next steps:"
echo "  1. cp $REPO/local.env.example $REPO/local.env"
echo "  2. Set VENV_DIR=$VENV_DIR and MODELS_ROOT=$MODELS_ROOT in $REPO/local.env"
echo "  3. $REPO/launch/up.sh --dry-run"
echo "  4. $REPO/launch/up.sh --wait"
