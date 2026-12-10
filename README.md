# Qwen4-35B-A3B EXL3 — 16 GB NVIDIA GPU Recipe

Local OpenAI-compatible serving recipe for **Qwen4-35B-A3B** (35B total / 3B active MoE, **native Vision**, **built-in MTP speculative decoding**, up to **524,288 context**, thinking + parallel tool calling + JSON Schema) on single **16 GB NVIDIA GPUs** (`RTX 4060 Ti 16GB`, `RTX 4080 / 4080 Super`, `RTX 5060 Ti 16GB`, `RTX 5070 Ti`, `RTX A4000`, `L4`, `T4`).

Works out of the box on **Arch / Omarchy**, **Debian 12/13**, and **Ubuntu 22.04/24.04/26.04** with zero CUDA compilation.

---

## Performance at a Glance (Real Hardware: RTX 4060 Ti 16GB)

Measured directly on a physical **NVIDIA GeForce RTX 4060 Ti 16GB** (`288 GB/s`, `sm_89`). Higher-bandwidth 16 GB cards (`RTX 4080` at `717 GB/s`, `RTX 5070 Ti` at `896 GB/s`, `RTX 5060 Ti 16GB` at `448 GB/s`) run even faster.

| Profile | Weights & Mode | Context | Speed (Avg / Code / Edit) | Prefill (`8k` / `32k` / `258k`) | Quality vs BF16 | Peak VRAM / Fit |
|---|---|---:|---:|---:|---|---|
| **`speed`** *(default)* | `2.65bpw` (100% GPU, MTP, Vision) | **131,072** | **`145.7`** / `149.1` / **`172.5 tok/s`** | `2,888` / `2,899` / — `tok/s` | ~94.3% Top-1 (~98% tool calling) | `13.93 GiB` — **Desktop-safe**, 16 GB RAM OK |
| **`headless`** | `2.65bpw` (100% GPU, MTP, Vision) | **262,144** | **`147.9`** / `152.0` / **`176.7 tok/s`** | `2,893` / `2,898` / **`2,754 tok/s`** | ~94.3% Top-1 | `15.14 GiB` — Clean / headless 16 GB (`83.6 tok/s` @ 258k!) |
| **`quality`** | `3.17bpw` (MoE split, MTP, Vision) | **262,144** | **`90.1`** / `85.4` / **`109.4 tok/s`** | `2,473` / `2,540` / **`2,536 tok/s`** | **95.3%+ Top-1** (~`0.025` KLD) | `13.98 GiB` — **Desktop-safe**, ≥24 GB RAM |
| **`512k`** | `2.65bpw` (MoE split, MTP, Vision) | **524,288** | **`110.4`** / `113.9` / **`145.8 tok/s`** | `2,456` / `2,624` / **`2,531 tok/s`** | ~94.3% Top-1 (`524k` verified) | `14.76 GiB` — Half-million context, ≥24 GB RAM |

* **Verified API:** **60/60 live OpenAI HTTP API checks passed** across all 4 profiles on physical RTX 4060 Ti 16GB (`/health`, `/metrics`, SSE streaming, thinking + `reasoning_effort`, parallel tool calls with schema coercion, `json_schema` structured outputs, Vision, and `95.9%` multi-turn prefix cache hits).

---

## Inference Engine & Weights

* **Inference Engine:** [ExLlamaV3 v1.7.1](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.1) (`exllamav3 1.7.1+cu128.torch2.11.0`) + [PyTorch 2.11.0+cu128](https://pytorch.org/)
* **Base Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
* **EXL3 Quantized Weights (by turboderp):**
  * [turboderp/Qwen4-35B-A3B-exl3 @ `2.65bpw_h4_ng8`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/2.65bpw_h4_ng8) (`speed`, `headless`, `512k`)
  * [turboderp/Qwen4-35B-A3B-exl3 @ `3.17bpw_h4_ng8`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/3.17bpw_h4_ng8) (`quality`)

---

## Quick Start

### 1. Prerequisites
* **GPU:** Any 16 GB NVIDIA GPU (`sm_75`+ — RTX 4060 Ti 16GB, RTX 4080/S, RTX 5060 Ti 16GB, RTX 5070 Ti, RTX A4000, L4, T4).
* **NVIDIA Driver:** `>= 570` (required for CUDA 12.8 / PyTorch 2.11 wheels).
* **System RAM:** `16 GB` minimum (`speed` / `headless`); `>= 24–32 GB` recommended for `quality` and `512k`.
* **Storage:** `~33 GiB` on NVMe SSD for `speed`/`headless`/`512k` (`+15 GiB` if also adding `quality` — `tools/download.py` automatically hardlinks the shared `19.37 GiB` n-gram table).

### 2. Install Engine (`uv` + Python 3.12 + ExLlamaV3 v1.7.1)
```bash
./tools/setup.sh --venv ~/venv-qwen4-16gb
```

### 3. Download Weights
```bash
# Default 16 GB desktop speed profile (2.65bpw, ~32 GiB)
~/venv-qwen4-16gb/bin/python tools/download.py speed --models-root ~/models

# Optional: also pull 3.17bpw quality profile (auto-hardlinks 19.37 GiB n-gram -> only +15 GiB!)
~/venv-qwen4-16gb/bin/python tools/download.py quality --models-root ~/models
```

### 4. Configure & Launch
```bash
cp local.env.example local.env
# Edit local.env: set VENV_DIR and MODELS_ROOT (absolute paths)

# Read-only preflight check (verifies GPU, driver, VRAM, weights, and exact command)
./launch/up.sh --dry-run

# Start server and wait until /health and /v1/models are ready
./launch/up.sh --wait

# Or switch profiles anytime:
./launch/up.sh --profile quality --wait
./launch/up.sh --profile headless --wait
./launch/up.sh --profile 512k --wait
```

### 5. Monitor & Stop
```bash
./launch/status.sh         # GPU telemetry, /health, /v1/models, token & draft stats
./launch/down.sh           # Graceful stop (refuses while requests are active)
./launch/down.sh --verify  # Confirm GPU memory is completely released
```

---

## API Usage

OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`:
* `POST /v1/chat/completions` (streaming SSE & non-streaming, native `<think>` + `reasoning_effort`, parallel tool calls with schema coercion, `response_format: json_schema`, and base64 Vision images)
* `POST /v1/completions`
* `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus)
