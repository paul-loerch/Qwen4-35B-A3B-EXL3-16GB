#!/usr/bin/env python3
"""
High-performance OpenAI-compatible serving layer for ExLlamaV3 v1.7.1 models
(Qwen4-35B-A3B, Qwen3.8-27B, Gemma-4-12B, LFM3-VL-2B) on single NVIDIA GPUs
(8 GB, 16 GB, and 24 GB classes; sm_75 Turing through sm_120 Blackwell).

Built on ExLlamaV3 >= 1.7.1 AsyncGenerator with:
  - Full native 262,144-token context via Hadamard-quantized KV cache (sm_86 & sm_89)
  - Multi-tier KV caching (GPU paged KV + pinned CPU RAM + optional NVMe disk tier)
  - Stacked lossless speculative decoding:
      * MTP (in-checkpoint 4-bit head) or DFlash2 (EXL3 draft model)
      * Dynamic sparse draft LM head (sparse_draft_head) for Qwen3.8's 248k vocab
      * Hybrid suffix-automaton drafting (hybrid_draft_tokens) for code/edit bursts
      * Optional online confidence-calibrated dynamic draft length
  - Native 6-bpw EXL3 Vision Tower (resident VRAM or zero-VRAM pinned fallback)
  - Full Qwen3.8 thinking control (enable_thinking, reasoning_effort, preserve_thinking)
  - Parallel Qwen3.8 XML tool calling with JSON-schema type coercion
  - Structured outputs (response_format json_object / json_schema) via LLGuidanceFilter
  - Prometheus /metrics + rich /health telemetry compatible with launch/{up,status,down}.sh
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import importlib.metadata
import io
import json
import math
import os
import re
import signal
import sys
import time
import traceback
import urllib.request
import uuid
from typing import Any

from aiohttp import web

IMAGE_PLACEHOLDERS = (
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<|vision_start|><|image|><|vision_end|>",
    "<|image|>",
    "<image_soft_token>",
)
IMAGE_TRIPLE = IMAGE_PLACEHOLDERS[0]
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
GEMMA4_TOOL_OPEN = "<|tool_call>"
GEMMA4_TOOL_CLOSE = "<tool_call|>"
THINK_CLOSE = "</think>"
GEMMA4_THINK_OPEN = "<|channel>thought\n"
GEMMA4_THINK_CLOSE = "<channel|>"


def _rate(n: int | float, t: float | None) -> float | None:
    if n and t and t > 1e-6:
        return round(float(n) / float(t), 1)
    return None


def _parse_kv_bits(spec: str | None) -> tuple[int, int] | None:
    if not spec or spec.strip().lower() in ("none", "fp16", "off"):
        return None
    parts = [int(p.strip()) for p in spec.split(",") if p.strip()]
    if len(parts) == 1:
        k_bits = v_bits = parts[0]
    elif len(parts) == 2:
        k_bits, v_bits = parts[0], parts[1]
    else:
        raise ValueError(f"Invalid --cache_quant '{spec}'; use e.g. '4', '5,4', '6,4', '8,4', or 'none'")
    if not (2 <= k_bits <= 8 and 2 <= v_bits <= 8):
        raise ValueError(f"KV bitwidths must be in 2..8, got ({k_bits}, {v_bits})")
    return k_bits, v_bits


def _parse_split(spec: str | None) -> list[float] | None:
    if not spec or spec.strip().lower() in ("auto", "none", ""):
        return None
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def _clamp_max_tokens(prompt_tokens: int, requested: int | None, context_length: int, default_max: int) -> int:
    remaining = context_length - prompt_tokens - 1
    if remaining < 1:
        raise ValueError(
            f"Prompt length ({prompt_tokens} tokens) exceeds or fills context window ({context_length} tokens)."
        )
    want = default_max if requested is None else int(requested)
    if want < 1:
        raise ValueError(f"max_tokens must be >= 1 (got {want})")
    return min(want, remaining)


def _normalize_reasoning_effort(
    effort: Any,
    enable_thinking: bool,
    supports_high: bool = False,
) -> tuple[bool, str | None]:
    if effort is None:
        return enable_thinking, None
    val = str(effort).strip().lower()
    if val in ("none", "off", "false", "0"):
        return False, None
    if val in ("minimal", "low"):
        return True, "low"
    if val == "medium":
        return True, ("high" if supports_high else "medium")
    if val == "high":
        return True, ("high" if supports_high else "xhigh")
    if val in ("xhigh", "max"):
        return True, "xhigh"
    return enable_thinking, None


def _build_tool_schemas(tools: list[dict] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        fn = (t or {}).get("function") or {}
        name = fn.get("name")
        props = ((fn.get("parameters") or {}).get("properties")) or {}
        if name and isinstance(props, dict):
            schemas[name] = {k: v.get("type") for k, v in props.items() if isinstance(v, dict)}
    return schemas


def _coerce_value(value: str, jtype: str) -> Any:
    v = value.strip()
    if not v:
        return value
    try:
        if jtype == "integer":
            return int(v)
        if jtype == "number":
            try:
                return int(v)
            except ValueError:
                return float(v)
        if jtype == "boolean":
            if v.lower() == "true":
                return True
            if v.lower() == "false":
                return False
        if jtype == "array":
            parsed = json.loads(v)
            if isinstance(parsed, list):
                return parsed
        if jtype == "object":
            parsed = json.loads(v)
            if isinstance(parsed, dict):
                return parsed
    except (ValueError, json.JSONDecodeError):
        pass
    return value


def _coerce_tool_args(args: dict[str, str], fn_schema: dict[str, Any] | None) -> dict[str, Any]:
    if not fn_schema:
        return args
    out: dict[str, Any] = {}
    for k, v in args.items():
        t = fn_schema.get(k)
        types = t if isinstance(t, list) else [t]
        coerced: Any = v
        for tt in types:
            if isinstance(tt, str) and tt in ("integer", "number", "boolean", "array", "object"):
                cv = _coerce_value(v, tt)
                if not isinstance(cv, str):
                    coerced = cv
                    break
        out[k] = coerced
    return out


def _parse_gemma4_args(raw: str) -> dict[str, Any]:
    """Convert Gemma-4 call argument object `{k:<|"|>v<|"|>,n:3,b:true}` into a Python dict."""
    s = raw.strip()
    if not s or s == "{}":
        return {}
    # Encode Gemma-4 `<|"|>...<|"|>` string literals into valid JSON strings first
    tokens: list[str] = []
    i = 0
    n = len(s)
    delim = '<|"|>'
    dlen = len(delim)
    while i < n:
        if s.startswith(delim, i):
            end = s.find(delim, i + dlen)
            if end < 0:
                tokens.append(json.dumps(s[i + dlen:]))
                i = n
            else:
                tokens.append(json.dumps(s[i + dlen:end]))
                i = end + dlen
        else:
            # Scan unquoted span until next delimiter, quoting bare object keys (`{k:` or `,k:`)
            j = s.find(delim, i)
            seg = s[i:] if j < 0 else s[i:j]
            seg = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*:)', r'\1"\2"\3', seg)
            tokens.append(seg)
            i = n if j < 0 else j
    js = "".join(tokens)
    try:
        parsed = json.loads(js)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def parse_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    tool_open: str = TOOL_CALL_OPEN,
    tool_close: str = TOOL_CALL_CLOSE,
) -> tuple[str, list[dict]]:
    """Parse one or more Qwen/LFM3 XML `<tool_call>` or Gemma-4 `<|tool_call>call:...<tool_call|>` blocks."""
    calls: list[dict] = []
    out_parts: list[str] = []
    pos = 0
    is_gemma4 = tool_open == GEMMA4_TOOL_OPEN
    while True:
        start = text.find(tool_open, pos)
        if start < 0:
            out_parts.append(text[pos:])
            break
        out_parts.append(text[pos:start])
        end = text.find(tool_close, start + len(tool_open))
        if end < 0:
            block = text[start + len(tool_open):]
            pos = len(text)
        else:
            block = text[start + len(tool_open):end]
            pos = end + len(tool_close)
        if is_gemma4:
            gm = re.match(r"\s*call:([A-Za-z0-9_.-]+)\s*(\{.*\})\s*$", block, flags=re.S)
            if not gm:
                continue
            name = gm.group(1).strip()
            raw_args = _parse_gemma4_args(gm.group(2))
            str_args = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in raw_args.items()}
            typed_args = _coerce_tool_args(str_args, (tool_schemas or {}).get(name))
            # Preserve already-typed non-string values when schema didn't specify a type
            for k, v in raw_args.items():
                if not isinstance(v, str) and isinstance(typed_args.get(k), str):
                    typed_args[k] = v
        else:
            fm = re.search(r"<function=([^>]+)>", block)
            if not fm:
                continue
            name = fm.group(1).strip()
            args: dict[str, str] = {}
            for pm in re.finditer(
                r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>",
                block[fm.end():],
                flags=re.S,
            ):
                args[pm.group(1).strip()] = pm.group(2)
            typed_args = _coerce_tool_args(args, (tool_schemas or {}).get(name))
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(typed_args, ensure_ascii=False)},
            }
        )
    cleaned = "".join(out_parts).strip()
    return cleaned, calls


def split_reasoning(
    text: str,
    thinking_opened: bool,
    think_open: str = "<think>",
    think_close: str = THINK_CLOSE,
    prompt_opens_think: bool = True,
) -> tuple[str, str]:
    """Split reasoning (`<think>...</think>` or Gemma-4 `<|channel>thought\\n...<channel|>`) from content."""
    if not thinking_opened:
        return "", text.lstrip("\n")
    if not prompt_opens_think:
        # Gemma-4 emits `<|channel>thought\n...<channel|>` at the start of its turn
        stripped = text.lstrip("\n")
        if stripped.startswith(think_open):
            body = stripped[len(think_open):]
            close = body.find(think_close)
            if close >= 0:
                return body[:close].strip(), body[close + len(think_close):].lstrip("\n")
            return body.strip(), ""
        # Fallback if `<|channel>thought` appeared without newline
        alt_open = think_open.rstrip("\n")
        if stripped.startswith(alt_open):
            body = stripped[len(alt_open):].lstrip("\n")
            close = body.find(think_close)
            if close >= 0:
                return body[:close].strip(), body[close + len(think_close):].lstrip("\n")
            return body.strip(), ""
        return "", text.lstrip("\n")
    close = text.find(think_close)
    if close >= 0:
        reasoning = text[:close].lstrip().removeprefix(think_open).strip()
        content = text[close + len(think_close):].lstrip("\n")
        return reasoning, content
    return text.lstrip().removeprefix(think_open).strip(), ""


def tool_choice_directive(tool_choice: Any, tools: list[dict] | None) -> tuple[list[dict] | None, str | None]:
    if not tools or tool_choice in (None, "auto"):
        return tools, None
    if tool_choice == "none":
        return None, None
    if tool_choice == "required":
        return tools, "You MUST call at least one of the provided functions in your reply."
    if isinstance(tool_choice, dict):
        fn = (tool_choice.get("function") or {}).get("name")
        if fn:
            return tools, f"You MUST call the function `{fn}` in your reply."
    return tools, None


def normalize_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for raw in messages:
        m = dict(raw)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict((c or {}).get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                fn["arguments"] = args
                calls.append({"function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def extract_images(messages: list[dict]) -> tuple[list[dict], list[str]]:
    urls: list[str] = []
    out: list[dict] = []
    for raw in messages:
        m = dict(raw)
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else (iu or part.get("image"))
                    if url:
                        urls.append(url)
                        parts.append({"type": "image"})
                        continue
                parts.append(part)
            m["content"] = parts
        out.append(m)
    return out, urls


def decode_image(url: str, max_pixels: int, allow_urls: bool) -> Any:
    from PIL import Image

    url = (url or "").strip()
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        raw = base64.b64decode(b64)
    elif url.startswith(("http://", "https://")):
        if not allow_urls:
            raise ValueError("Remote image URLs are disabled (set VISION_URLS=1 to enable).")
        req = urllib.request.Request(url, headers={"User-Agent": "exl3-openai-server/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read(48 * 1024 * 1024 + 1)
        if len(raw) > 48 * 1024 * 1024:
            raise ValueError("Image payload exceeds 48 MiB limit.")
    else:
        raise ValueError("image_url must be a data: URL (or http(s) URL when VISION_URLS=1).")

    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / float(w * h))
        img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.LANCZOS)
    return img


class StreamSplitter:
    """Incremental parser splitting reasoning (`<think>..</think>` or Gemma-4 `<|channel>thought..`) vs content & tools."""

    def __init__(
        self,
        thinking_opened: bool,
        has_tools: bool,
        think_open: str = "<think>",
        think_close: str = THINK_CLOSE,
        prompt_opens_think: bool = True,
        tool_open: str = TOOL_CALL_OPEN,
    ):
        self.think_open = think_open
        self.think_close = think_close
        self.tool_open = tool_open
        self.in_think = thinking_opened and prompt_opens_think
        self.expect_think_open = thinking_opened and (not prompt_opens_think)
        self.has_tools = has_tools
        self.in_tool = False
        self.buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        self.buf += chunk
        r_out: list[str] = []
        c_out: list[str] = []

        while self.buf:
            if self.expect_think_open:
                alt_open = self.think_open.rstrip("\n")
                if self.buf.startswith(self.think_open):
                    self.buf = self.buf[len(self.think_open):]
                    self.expect_think_open = False
                    self.in_think = True
                    continue
                if self.buf.startswith(alt_open) and len(self.buf) > len(alt_open):
                    self.buf = self.buf[len(alt_open):].lstrip("\n")
                    self.expect_think_open = False
                    self.in_think = True
                    continue
                if self.think_open.startswith(self.buf) or alt_open.startswith(self.buf):
                    break
                self.expect_think_open = False
                continue
            if self.in_think:
                idx = self.buf.find(self.think_close)
                if idx >= 0:
                    if idx > 0:
                        r_out.append(self.buf[:idx])
                    self.buf = self.buf[idx + len(self.think_close):]
                    self.in_think = False
                    self.buf = self.buf.lstrip("\n")
                    continue
                if len(self.buf) > len(self.think_close):
                    emit = len(self.buf) - len(self.think_close)
                    r_out.append(self.buf[:emit])
                    self.buf = self.buf[emit:]
                break
            if self.in_tool:
                break
            if self.has_tools:
                tidx = self.buf.find(self.tool_open)
                if tidx >= 0:
                    if tidx > 0:
                        c_out.append(self.buf[:tidx])
                    self.buf = self.buf[tidx:]
                    self.in_tool = True
                    break
                if len(self.buf) > len(self.tool_open):
                    emit = len(self.buf) - len(self.tool_open)
                    c_out.append(self.buf[:emit])
                    self.buf = self.buf[emit:]
                break
            c_out.append(self.buf)
            self.buf = ""
        return "".join(r_out), "".join(c_out)

    def flush(self) -> tuple[str, str, str]:
        """Returns (remaining_reasoning, remaining_content, raw_tool_xml)."""
        if self.in_think:
            rem = self.buf
            self.buf = ""
            return rem, "", ""
        if self.in_tool:
            raw = self.buf
            self.buf = ""
            return "", "", raw
        rem = self.buf
        self.buf = ""
        return "", rem, ""


class ServerRuntime:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.started_at = time.time()
        self.generator = None
        self.tokenizer = None
        self.config = None
        self.vision_model = None
        self.vision_mode = "off"
        self.draft_mode = args.draft_mode
        self.context_length = args.cache_size
        self.think_close_token_id: int | None = None
        self.template_has_reasoning_effort = False
        self.template_supports_high = False
        self.template_has_enable_thinking = True
        self.template_has_preserve_thinking = True
        self.is_gemma4_template = False
        self.think_open = "<think>"
        self.think_close = THINK_CLOSE
        self.prompt_opens_think = True
        self.tool_open = TOOL_CALL_OPEN
        self.tool_close = TOOL_CALL_CLOSE
        self.vision_lock = asyncio.Lock()
        self.recovery_lock = asyncio.Lock()

        # Telemetry
        self.requests_running = 0
        self.requests_waiting = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.completion_tokens_total = 0
        self.draft_accepted_total = 0
        self.draft_rejected_total = 0
        self.last_request: dict[str, Any] | None = None

    def load(self) -> None:
        import torch
        from exllamav3 import AsyncGenerator, Cache, Config, Model, Tokenizer
        from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
        from exllamav3.ext import exllamav3_ext as ext

        a = self.args
        exl3_ver = importlib.metadata.version("exllamav3")
        gpu_name = torch.cuda.get_device_name(0)
        cc_maj, cc_min = torch.cuda.get_device_capability(0)
        if (cc_maj, cc_min) < (8, 0):
            # Turing sm_75 has 64 KiB max shared memory; wrap Triton attention candidates so
            # NoFittingConfig (e.g. head_dim=512 short-prefill 2<=q<=16 on Gemma-4) cleanly falls
            # through to the next smem-compatible backend instead of aborting the request.
            try:
                from exllamav3.modules.attention_fn import dispatch as _attn_disp
                from exllamav3.modules.attention_fn.smem import NoFittingConfig as _NoFittingConfig
                try:
                    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
                except Exception:
                    _TritonOutOfResources = _NoFittingConfig

                def _guard_smem(fn):
                    if getattr(fn, "_exl3_smem_guarded", False):
                        return fn
                    _fname = getattr(fn, "__name__", "triton_attn")
                    _skip_bighead = _fname in ("fn_triton_paged_attn", "fn_triton_paged_attn_longq")

                    def _wrapped(args):
                        if _skip_bighead and getattr(args, "dim", 0) >= 512:
                            return None
                        try:
                            return fn(args)
                        except (_NoFittingConfig, _TritonOutOfResources):
                            return None

                    _wrapped.__name__ = _fname
                    _wrapped._exl3_smem_guarded = True
                    return _wrapped

                for _list_name in ("attn_fns", "_fns_per_query"):
                    _lst = getattr(_attn_disp, _list_name, None)
                    if isinstance(_lst, list):
                        _lst[:] = [_guard_smem(f) for f in _lst]
            except Exception as _ge:
                print(f"[exl3-server] note: sm_75 attention smem guard skipped: {_ge}", flush=True)
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        free_b, _ = torch.cuda.mem_get_info(0)
        print(
            f"[exl3-server] ExLlamaV3 {exl3_ver} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
            f"GPU: {gpu_name} (sm_{cc_maj}{cc_min}, {total_gib:.2f} GiB total, {free_b / 1024**3:.2f} GiB free)",
            flush=True,
        )
        print(
            f"[exl3-server] kernels: EXL3_INT8_PREFILL={os.environ.get('EXL3_INT8_PREFILL', '1')} "
            f"EXL3_FP32_GEMV={os.environ.get('EXL3_FP32_GEMV', '1')} "
            f"EXL3_INT8_GEMV={os.environ.get('EXL3_INT8_GEMV', '2')} "
            f"EXL3_HGEMM_F16ACC={os.environ.get('EXL3_HGEMM_F16ACC', 'auto')} "
            f"EXL3_QC_STAGING={os.environ.get('EXL3_QC_STAGING', '1')} "
            f"EXL3_QC_STAGING_PAGES={os.environ.get('EXL3_QC_STAGING_PAGES', '256')} "
            f"EXL3_SDPA_PREFILL={os.environ.get('EXL3_SDPA_PREFILL', '0')} "
            f"EXL3_FA75={os.environ.get('EXL3_FA75', '0')} "
            f"EXL3_QC_PF_TWO_PASS_MIN_Q={os.environ.get('EXL3_QC_PF_TWO_PASS_MIN_Q', 'default')} "
            f"HAS_DFLASH2={getattr(ext, 'HAS_DFLASH2', False)}",
            flush=True,
        )

        config = Config.from_directory(a.model_dir)
        if a.moe_cpu_split > 0:
            config.infer_params.moe_cpu_split = a.moe_cpu_split
        if a.moe_pinned_arena:
            config.infer_params.moe_cpu_pinned_arena = True
        if a.embed_stream:
            config.infer_params.embed_stream_from_disk = True
        model = Model.from_config(config)

        # Draft model selection
        draft_model = None
        draft_config = None
        use_mtp = a.draft_mode == "mtp"
        if use_mtp:
            draft_config = config
            draft_model = Model.from_config(draft_config, component="mtp")
        elif a.draft_mode == "dflash2":
            if not a.draft_model_dir:
                raise ValueError("--draft_mode dflash2 requires --draft_model_dir")
            draft_config = Config.from_directory(a.draft_model_dir)
            draft_model = Model.from_config(draft_config, component="text")
        elif a.draft_mode != "none":
            raise ValueError(f"Unknown --draft_mode '{a.draft_mode}' (use mtp, dflash2, none)")

        # Compute max_history for GDN rollback conv ring (recurrent state itself is fixed 2-row per slot!)
        max_history = max(
            draft_model.caps.get("default_draft_size", 4) if draft_model else 0,
            a.num_draft_tokens or 0,
            a.hybrid_draft_tokens or 0,
            4 if (a.ngram_match_min and not a.num_draft_tokens) else 0,
        )

        kv_bits = _parse_kv_bits(a.cache_quant)
        rec_dtype = torch.float if a.recurrent_state_fp32 else torch.half
        if kv_bits is not None:
            k_bits, v_bits = kv_bits
            cache = Cache(
                model,
                max_num_tokens=a.cache_size,
                layer_type=CacheLayer_quant,
                k_bits=k_bits,
                v_bits=v_bits,
                max_history=max_history,
                max_batch_size=a.autosplit_max_batch_size,
                recurrent_dtype=rec_dtype,
            )
            draft_cache = (
                Cache(
                    draft_model,
                    max_num_tokens=a.cache_size,
                    layer_type=CacheLayer_quant,
                    k_bits=k_bits,
                    v_bits=v_bits,
                    max_history=max_history,
                    max_batch_size=a.autosplit_max_batch_size,
                    recurrent_dtype=rec_dtype,
                )
                if draft_model
                else None
            )
            kv_desc = f"quant({k_bits}k,{v_bits}v)"
        else:
            cache = Cache(
                model,
                max_num_tokens=a.cache_size,
                layer_type=CacheLayer_fp16,
                max_history=max_history,
                max_batch_size=a.autosplit_max_batch_size,
                recurrent_dtype=rec_dtype,
            )
            draft_cache = (
                Cache(
                    draft_model,
                    max_num_tokens=a.cache_size,
                    layer_type=CacheLayer_fp16,
                    max_history=max_history,
                    max_batch_size=a.autosplit_max_batch_size,
                    recurrent_dtype=rec_dtype,
                )
                if draft_model
                else None
            )
            kv_desc = "fp16"

        # Load draft model first unless it declares load_with_target (which loads inside model.load).
        # Cache objects register themselves on model/draft_model during __init__ and are allocated
        # automatically during .load() — never call .alloc() manually.
        split = _parse_split(a.gpu_split)
        moe_split = int(getattr(config.infer_params, "moe_cpu_split", 0) or 0)
        moe_offload = int(getattr(config.infer_params, "moe_cpu_offload", 0) or 0)
        single_gpu_direct = (
            split is None
            and torch.cuda.device_count() == 1
            and moe_split == 0
            and moe_offload == 0
        )

        t0 = time.time()
        if single_gpu_direct:
            target_dev = torch.device("cuda:0")
            print(f"[exl3-server] loading target model ({a.model_dir})...", flush=True)
            model.load(device=target_dev, progressbar=False)
            if draft_model is not None:
                print(f"[exl3-server] loading draft model ({a.draft_mode})...", flush=True)
                draft_model.load(device=model.output_device, progressbar=False)
        else:
            common_load_kwargs: dict[str, Any] = {
                "use_per_device": split,
                "reserve_per_device": None if split is not None else [0.25],
                "autosplit_no_forward": True,
                "progressbar": False,
                "max_chunk_size": a.chunk_size,
                "max_batch_size": a.autosplit_max_batch_size,
            }
            print(f"[exl3-server] loading target model ({a.model_dir})...", flush=True)
            model.load(draft_model=draft_model, **common_load_kwargs)
            if draft_model is not None and not draft_model.caps.get("load_with_target"):
                print(f"[exl3-server] loading draft model ({a.draft_mode})...", flush=True)
                if split is None and torch.cuda.device_count() == 1:
                    draft_model.load(device=model.output_device, progressbar=False)
                else:
                    draft_model.load(**common_load_kwargs)

        tokenizer = Tokenizer.from_config(config)
        # Inspect chat template once to match model-specific template kwargs (Qwen4 / Qwen3.8 / Gemma-4 / LFM3)
        ct_text = ""
        ct_file = os.path.join(a.model_dir, "chat_template.jinja")
        if os.path.isfile(ct_file):
            with open(ct_file, "r", encoding="utf-8", errors="ignore") as f:
                ct_text = f.read()
        else:
            tc_file = os.path.join(a.model_dir, "tokenizer_config.json")
            if os.path.isfile(tc_file):
                try:
                    with open(tc_file, "r", encoding="utf-8", errors="ignore") as f:
                        ct_text = str(json.load(f).get("chat_template") or "")
                except Exception:
                    ct_text = ""
        self.template_has_reasoning_effort = "reasoning_effort" in ct_text
        self.template_supports_high = ("'high'" in ct_text) or ('"high"' in ct_text)
        self.template_has_enable_thinking = ("enable_thinking" in ct_text) or (not ct_text)
        self.template_has_preserve_thinking = "preserve_thinking" in ct_text
        self.is_gemma4_template = "<|channel>thought" in ct_text
        if self.is_gemma4_template:
            self.think_open = GEMMA4_THINK_OPEN
            self.think_close = GEMMA4_THINK_CLOSE
            self.prompt_opens_think = False
            self.tool_open = GEMMA4_TOOL_OPEN
            self.tool_close = GEMMA4_TOOL_CLOSE
        else:
            self.think_open = "<think>"
            self.think_close = THINK_CLOSE
            self.prompt_opens_think = True
            self.tool_open = TOOL_CALL_OPEN
            self.tool_close = TOOL_CALL_CLOSE

        print(
            f"[exl3-server] target+kv loaded in {time.time() - t0:.1f}s | "
            f"GPU KV cache size: {a.cache_size:,} tokens ({kv_desc}, recurrent={'fp32' if a.recurrent_state_fp32 else 'fp16'}) | "
            f"VRAM alloc={torch.cuda.memory_allocated(0)/1024**3:.2f} GiB "
            f"reserved={torch.cuda.memory_reserved(0)/1024**3:.2f} GiB",
            flush=True,
        )

        # Vision tower
        has_vision = bool(getattr(config, "vision", None) or getattr(config, "vision_config", None))
        if not has_vision:
            try:
                with open(os.path.join(a.model_dir, "config.json"), "r", encoding="utf-8") as f:
                    has_vision = "vision_config" in json.load(f)
            except Exception:
                has_vision = False
        if a.vision != "off" and has_vision:
            free_after_kv_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
            want_pinned = (
                (a.vision == "pinned")
                or (os.environ.get("EXL3_VISION_PINNED", "0") == "1")
                or (a.vision == "auto" and free_after_kv_gib < a.vision_resident_min_free_gib)
            )
            if want_pinned:
                config.infer_params.vision_pinned = True
                if a.vision == "auto" and os.environ.get("EXL3_VISION_PINNED", "0") != "1":
                    print(
                        f"[exl3-server] free VRAM after KV is {free_after_kv_gib:.2f} GiB "
                        f"(< {a.vision_resident_min_free_gib:.2f} GiB); selecting vision_pinned=True "
                        f"to preserve prefill headroom",
                        flush=True,
                    )
            try:
                vm = Model.from_config(config, component="vision")
                vm.load(device=model.output_device, progressbar=False)
                self.vision_model = vm
                self.vision_mode = "pinned" if config.infer_params.vision_pinned else "resident"
                print(
                    f"[exl3-server] vision tower loaded ({self.vision_mode}) | "
                    f"VRAM alloc={torch.cuda.memory_allocated(0)/1024**3:.2f} GiB "
                    f"reserved={torch.cuda.memory_reserved(0)/1024**3:.2f} GiB",
                    flush=True,
                )
            except Exception as e:
                if a.vision == "auto" and not config.infer_params.vision_pinned:
                    print(f"[exl3-server] vision resident load failed ({e}); retrying with vision_pinned=True", flush=True)
                    torch.cuda.empty_cache()
                    config.infer_params.vision_pinned = True
                    vm = Model.from_config(config, component="vision")
                    vm.load(device=model.output_device, progressbar=False)
                    self.vision_model = vm
                    self.vision_mode = "pinned"
                    print("[exl3-server] vision tower loaded (pinned fallback)", flush=True)
                else:
                    raise
        else:
            self.vision_mode = "off"
            print("[exl3-server] vision tower disabled", flush=True)

        # Resolve thinking close token ID (`</think>` or Gemma-4 `<channel|>`) for triggered LLGuidanceFilter
        enc_tc = tokenizer.encode(self.think_close, encode_special_tokens=True)
        if enc_tc.numel() == 1:
            self.think_close_token_id = int(enc_tc[0, 0].item())

        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.cache = cache
        self.draft_model = draft_model
        self.draft_cache = draft_cache

        if not a.no_warmup:
            print("[exl3-server] warming up kernels and CUDA graphs...", flush=True)
            warm_q = max(1, max_history) + 1
            model.warmup(
                cache=cache,
                max_chunk_size=a.chunk_size,
                max_batch_size=a.max_batch_size,
                max_q_len=warm_q,
                long_context=False,
                progressbar=False,
            )
            torch.cuda.empty_cache()

    def start_async_generator(self) -> None:
        from exllamav3 import AsyncGenerator

        a = self.args
        # ExLlamaV3 v1.7.1 workaround: rolling_checkpoint=True with DFlash2 + LLGuidanceFilter
        # can desync when a mid-block stash boundary fires inside a grammar-constrained span.
        # Disabling rolling_checkpoint under DFlash2 preserves full prefill/turn recurrent
        # prefix caching while guaranteeing exact grammar-constrained output.
        use_rolling_ckpt = self.draft_mode != "dflash2"
        gen_kwargs: dict[str, Any] = {
            "model": self.model,
            "cache": self.cache,
            "tokenizer": self.tokenizer,
            "max_batch_size": a.max_batch_size,
            "max_chunk_size": a.chunk_size,
            "draft_model": self.draft_model,
            "draft_cache": self.draft_cache,
            "num_draft_tokens": a.num_draft_tokens,
            "cpu_cache_size": int(a.cpu_cache_size * (1024**3)),
            "disk_cache_dir": a.disk_cache_dir or None,
            "disk_cache_size": int(a.disk_cache_size * (1024**3)),
            "recurrent_cache_size": int(a.recurrent_cache_size * (1024**3)),
            "recurrent_checkpoint_interval_pp": 2048,
            "rolling_checkpoint": use_rolling_ckpt,
            "ngram_match_min": a.ngram_match_min,
            "ngram_corpus": a.ngram_corpus or None,
            "hybrid_draft_tokens": a.hybrid_draft_tokens,
            "dynamic_draft_tokens": a.dynamic_draft,
            "draft_confidence": a.draft_confidence,
            "draft_max_rows": a.draft_max_rows,
            "sparse_draft_head": a.sparse_draft_head,
        }
        self.generator = AsyncGenerator(**gen_kwargs)
        # Release transient PyTorch slabs from Generator/sparse-head init back to the CUDA
        # driver so raw cudaGraphInstantiate / bc_attn allocations retain full headroom.
        import torch
        torch.cuda.empty_cache()
        free_after_gen_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
        print(
            f"[exl3-server] generator ready | draft={self.draft_mode} "
            f"num_draft={a.num_draft_tokens or 'auto'} sparse_head={a.sparse_draft_head} "
            f"hybrid={a.hybrid_draft_tokens} dynamic_draft={a.dynamic_draft} "
            f"rolling_ckpt={use_rolling_ckpt} rc_pp=2048 cpu_cache={a.cpu_cache_size}GiB "
            f"max_batch={a.max_batch_size} driver_free={free_after_gen_gib:.2f}GiB",
            flush=True,
        )

    def _release_cuda_cache(self, collect_gc: bool = False) -> None:
        if collect_gc:
            gc.collect()
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass

    async def _recover_generator_if_dead(self) -> None:
        if self.generator is None or getattr(self.generator, "error", None) is None:
            return
        async with self.recovery_lock:
            if self.generator is None or getattr(self.generator, "error", None) is None:
                return
            fatal_err = self.generator.error
            print(
                f"[exl3-server] recovering AsyncGenerator after fatal loop error: "
                f"{type(fatal_err).__name__}: {fatal_err}",
                flush=True,
            )
            old_gen = self.generator
            self.generator = None
            try:
                await old_gen.close()
            except Exception as close_err:
                print(f"[exl3-server] warning: old generator close failed: {close_err}", flush=True)
            del old_gen, fatal_err
            self._release_cuda_cache(collect_gc=True)
            self.start_async_generator()

    async def warmup_generator(self) -> None:
        """Warm speculative drafter CUDA graphs and seed sparse_draft_head before opening HTTP."""
        if self.args.no_warmup or self.generator is None or self.tokenizer is None:
            return
        from exllamav3 import AsyncJob
        from exllamav3.generator.sampler.presets import ComboSampler
        import torch

        t0 = time.time()
        prompt_ids = self.tokenizer.hf_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        "Write a short Python function `def add(a: int, b: int) -> int:` "
                        "and a 1-line JSON summary."
                    ),
                }
            ],
            add_generation_prompt=True,
            **({"enable_thinking": False} if self.template_has_enable_thinking else {}),
        )
        job = AsyncJob(
            self.generator,
            input_ids=prompt_ids,
            max_new_tokens=48,
            sampler=ComboSampler(temperature=0.0),
            stop_conditions=list(self.config.eos_token_id_list),
            encode_special_tokens=True,
            decode_special_tokens=False,
        )
        async for _ in job:
            pass
        torch.cuda.empty_cache()
        print(
            f"[exl3-server] speculative warmup done in {time.time() - t0:.2f}s "
            f"(driver_free={torch.cuda.mem_get_info(0)[0] / (1024**3):.2f}GiB)",
            flush=True,
        )

    def _build_filters(self, response_format: dict | None, thinking_opened: bool) -> list[Any] | None:
        if not response_format or not isinstance(response_format, dict):
            return None
        rf_type = response_format.get("type")
        if rf_type not in ("json_object", "json_schema"):
            return None
        from exllamav3 import LLGuidanceFilter

        if rf_type == "json_object":
            schema: Any = {"type": "object"}
        else:
            js = response_format.get("json_schema") or {}
            schema = js.get("schema") if isinstance(js, dict) else None
            if not schema:
                raise ValueError("response_format.json_schema.schema is required")

        trigger = self.think_close_token_id if thinking_opened else None
        return [
            LLGuidanceFilter(
                self.tokenizer,
                trigger_token=trigger,
                eos_after_completed=True,
                json_schema=schema,
            )
        ]

    def _build_sampler(self, body: dict[str, Any]) -> Any:
        from exllamav3.generator.sampler.presets import ComboSampler

        def _opt(key: str, default: Any, cast: Any) -> Any:
            val = body.get(key)
            return cast(default) if val is None else cast(val)

        a = self.args
        temp = _opt("temperature", a.default_temperature, float)
        top_p = _opt("top_p", a.default_top_p, float)
        top_k = _opt("top_k", a.default_top_k, int)
        min_p = _opt("min_p", a.default_min_p, float)
        rep_p = _opt("repetition_penalty", a.default_repetition_penalty, float)
        pres_p = _opt("presence_penalty", a.default_presence_penalty, float)
        freq_p = _opt("frequency_penalty", 0.0, float)
        return ComboSampler(
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            rep_p=rep_p,
            pres_p=pres_p,
            freq_p=freq_p,
        )

    async def handle_health(self, request: web.Request) -> web.Response:
        import torch

        gen_err = getattr(self.generator, "error", None) if self.generator is not None else None
        payload: dict[str, Any] = {
            "status": "error" if gen_err is not None else "ok",
            "model": self.args.served_model_name,
            "context_length": self.context_length,
            "vision": self.vision_mode,
            "draft_mode": self.draft_mode,
            "cache_quant": self.args.cache_quant,
            "uptime_s": round(time.time() - self.started_at, 1),
            "requests_running": self.requests_running,
            "requests_waiting": self.requests_waiting,
            "prompt_tokens_total": self.prompt_tokens_total,
            "cached_tokens_total": self.cached_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "draft_accepted_total": self.draft_accepted_total,
            "draft_rejected_total": self.draft_rejected_total,
            "vram_allocated_gib": round(torch.cuda.memory_allocated(0) / (1024**3), 3),
            "vram_reserved_gib": round(torch.cuda.memory_reserved(0) / (1024**3), 3),
            "last_request": self.last_request,
        }
        if gen_err is not None:
            payload["generator_error"] = f"{type(gen_err).__name__}: {gen_err}"
            return web.json_response(payload, status=503)
        return web.json_response(payload)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        import torch

        alloc = torch.cuda.memory_allocated(0)
        resv = torch.cuda.memory_reserved(0)
        lines = [
            "# HELP exl3_num_requests_running Number of currently executing requests",
            "# TYPE exl3_num_requests_running gauge",
            f"exl3_num_requests_running {self.requests_running}",
            "# HELP exl3_num_requests_waiting Number of waiting requests",
            "# TYPE exl3_num_requests_waiting gauge",
            f"exl3_num_requests_waiting {self.requests_waiting}",
            "# HELP exl3_kv_cache_tokens Configured GPU KV cache capacity in tokens",
            "# TYPE exl3_kv_cache_tokens gauge",
            f"exl3_kv_cache_tokens {self.context_length}",
            "# HELP exl3_vram_allocated_bytes Active CUDA memory allocated",
            "# TYPE exl3_vram_allocated_bytes gauge",
            f"exl3_vram_allocated_bytes {alloc}",
            "# HELP exl3_vram_reserved_bytes CUDA caching allocator reserved memory",
            "# TYPE exl3_vram_reserved_bytes gauge",
            f"exl3_vram_reserved_bytes {resv}",
            "# HELP exl3_prompt_tokens_total Cumulative prompt tokens processed",
            "# TYPE exl3_prompt_tokens_total counter",
            f"exl3_prompt_tokens_total {self.prompt_tokens_total}",
            "# HELP exl3_completion_tokens_total Cumulative completion tokens generated",
            "# TYPE exl3_completion_tokens_total counter",
            f"exl3_completion_tokens_total {self.completion_tokens_total}",
            "# HELP exl3_draft_accepted_total Cumulative accepted speculative draft tokens",
            "# TYPE exl3_draft_accepted_total counter",
            f"exl3_draft_accepted_total {self.draft_accepted_total}",
            "# HELP exl3_draft_rejected_total Cumulative rejected speculative draft tokens",
            "# TYPE exl3_draft_rejected_total counter",
            f"exl3_draft_rejected_total {self.draft_rejected_total}",
            "",
        ]
        return web.Response(text="\n".join(lines), content_type="text/plain")

    async def handle_models(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.args.served_model_name,
                        "object": "model",
                        "created": int(self.started_at),
                        "owned_by": "local",
                        "max_model_len": self.context_length,
                        "vision": self.vision_mode != "off",
                        "vision_mode": self.vision_mode,
                        "draft_mode": self.draft_mode,
                        "cache_quant": self.args.cache_quant,
                    }
                ],
            }
        )

    def _record_stats(self, rid: str, streaming: bool, prompt_toks: int, out_toks: int, eos: dict, wall: float) -> None:
        cached = min(int(eos.get("cached_tokens") or 0), prompt_toks)
        gen = int(eos.get("new_tokens") or 0) or out_toks
        prefill_tps = _rate(prompt_toks - cached, eos.get("time_prefill"))
        decode_tps = _rate(gen, eos.get("time_generate"))
        acc = int(eos.get("accepted_draft_tokens") or 0)
        rej = int(eos.get("rejected_draft_tokens") or 0)

        self.prompt_tokens_total += prompt_toks
        self.cached_tokens_total += cached
        self.completion_tokens_total += gen
        self.draft_accepted_total += acc
        self.draft_rejected_total += rej

        drafted = acc + rej
        self.last_request = {
            "id": rid,
            "streaming": streaming,
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached,
            "completion_tokens": gen,
            "prefill_tok_s": prefill_tps,
            "decode_tok_s": decode_tps,
            "wall_s": round(wall, 3),
            "draft_accepted": acc,
            "draft_rejected": rej,
            "draft_accept_rate": round(acc / drafted, 3) if drafted else None,
        }
        parts = [
            f"prompt={prompt_toks}" + (f"({cached} cached)" if cached else ""),
            f"out={gen}",
            f"prefill={prefill_tps or '-'} tok/s",
            f"decode={decode_tps or '-'} tok/s",
            f"wall={wall:.2f}s",
        ]
        if drafted:
            parts.append(f"draft={acc}/{drafted} ({100.0 * acc / drafted:.1f}%)")
        print(f"[exl3-server] stats {rid}: " + " | ".join(parts), flush=True)

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        from exllamav3 import AsyncJob

        await self._recover_generator_if_dead()

        try:
            body = await request.json()
        except Exception as e:
            return web.json_response({"error": {"message": f"Invalid JSON: {e}"}}, status=400)

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.json_response({"error": {"message": "`messages` must be a non-empty list"}}, status=400)

        streaming = bool(body.get("stream", False))
        include_usage = bool(((body.get("stream_options") or {}).get("include_usage", False)))
        ct_kwargs = body.get("chat_template_kwargs") or {}
        has_explicit_thinking = ("enable_thinking" in ct_kwargs) or ("enable_thinking" in body)
        raw_enable = ct_kwargs.get("enable_thinking", body.get("enable_thinking"))
        enable_thinking = bool(self.args.default_thinking if raw_enable is None else raw_enable)
        raw_preserve = ct_kwargs.get("preserve_thinking", body.get("preserve_thinking"))
        preserve_thinking = True if raw_preserve is None else bool(raw_preserve)
        if not self.template_has_enable_thinking:
            # Models without a thinking chat template (e.g. LFM3-VL-2B) never emit `<think>`
            # tags; force thinking_opened=False so content is never misrouted to reasoning_content.
            enable_thinking = False
            reasoning_effort = None
        elif has_explicit_thinking and not enable_thinking:
            reasoning_effort = None
        else:
            explicit_effort = ct_kwargs.get("reasoning_effort", body.get("reasoning_effort"))
            raw_effort = (
                explicit_effort
                if explicit_effort is not None
                else (self.args.default_reasoning_effort if enable_thinking else None)
            )
            enable_thinking, reasoning_effort = _normalize_reasoning_effort(
                raw_effort,
                enable_thinking,
                supports_high=self.template_supports_high,
            )

        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        tool_schemas = _build_tool_schemas(tools)
        tools, directive = tool_choice_directive(tool_choice, tools)

        norm_msgs = normalize_messages(messages)
        if directive:
            if norm_msgs and norm_msgs[0].get("role") == "system":
                first = dict(norm_msgs[0])
                c = first.get("content") or ""
                if isinstance(c, list):
                    first["content"] = list(c) + [{"type": "text", "text": "\n\n" + directive}]
                else:
                    first["content"] = str(c).rstrip() + "\n\n" + directive
                norm_msgs[0] = first
            else:
                norm_msgs = [{"role": "system", "content": directive}] + norm_msgs

        norm_msgs, image_urls = extract_images(norm_msgs)
        embeddings = None
        template_kwargs: dict[str, Any] = {}
        if self.template_has_enable_thinking:
            template_kwargs["enable_thinking"] = enable_thinking
        if self.template_has_preserve_thinking:
            template_kwargs["preserve_thinking"] = preserve_thinking
        if tools:
            template_kwargs["tools"] = tools
        if enable_thinking and reasoning_effort and self.template_has_reasoning_effort:
            template_kwargs["reasoning_effort"] = reasoning_effort

        try:
            if image_urls:
                if self.vision_model is None:
                    raise ValueError("Vision is disabled on this server; restart with VISION=auto or VISION=pinned.")
                images = [
                    decode_image(u, self.args.image_max_pixels, self.args.vision_allow_urls)
                    for u in image_urls
                ]
                async with self.vision_lock:
                    embeddings = await asyncio.to_thread(
                        lambda: [
                            self.vision_model.get_image_embeddings(tokenizer=self.tokenizer, image=img)
                            for img in images
                        ]
                    )
                rendered = self.tokenizer.hf_render_chat_template(
                    norm_msgs,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
                placeholder = next((tok for tok in IMAGE_PLACEHOLDERS if tok in rendered), IMAGE_TRIPLE)
                n_slots = rendered.count(placeholder)
                if n_slots != len(embeddings):
                    raise ValueError(f"Template rendered {n_slots} image placeholder(s) for {len(embeddings)} image(s)")
                for emb in embeddings:
                    rendered = rendered.replace(placeholder, emb.text_alias, 1)
                input_ids = self.tokenizer.encode(
                    rendered,
                    encode_special_tokens=True,
                    embeddings=embeddings,
                )
            else:
                input_ids = self.tokenizer.hf_chat_template(
                    norm_msgs,
                    add_generation_prompt=True,
                    **template_kwargs,
                )

            prompt_toks = int(input_ids.shape[-1])
            req_max = body.get("max_completion_tokens", body.get("max_tokens"))
            max_new = _clamp_max_tokens(prompt_toks, req_max, self.context_length, self.args.default_max_tokens)
            filters = self._build_filters(body.get("response_format"), enable_thinking)
            sampler = self._build_sampler(body)
        except ValueError as e:
            return web.json_response({"error": {"message": str(e)}}, status=400)
        except Exception as e:
            err_msg = f"Request preparation failed: {e}"
            print(f"[exl3-server] {err_msg}\n{traceback.format_exc()}", flush=True)
            self._release_cuda_cache(collect_gc=True)
            return web.json_response({"error": {"message": err_msg}}, status=500)

        stop_extra = body.get("stop")
        if isinstance(stop_extra, str):
            stop_extra = [stop_extra]
        stop_conditions: list[Any] = list(self.config.eos_token_id_list)
        if not self.is_gemma4_template and "<|im_end|>" not in stop_conditions:
            stop_conditions.append("<|im_end|>")
        if stop_extra:
            stop_conditions.extend(stop_extra)

        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        t0 = time.time()
        seed = body.get("seed")
        if seed is not None:
            seed = int(seed)

        self.requests_running += 1
        job = AsyncJob(
            self.generator,
            input_ids=input_ids,
            max_new_tokens=max_new,
            stop_conditions=stop_conditions,
            sampler=sampler,
            seed=seed,
            embeddings=embeddings,
            filters=filters,
        )

        if streaming:
            resp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
            prepared = False

            async def ensure_prepared() -> None:
                nonlocal prepared
                if not prepared:
                    await resp.prepare(request)
                    prepared = True

            splitter = StreamSplitter(
                thinking_opened=enable_thinking,
                has_tools=bool(tools),
                think_open=self.think_open,
                think_close=self.think_close,
                prompt_opens_think=self.prompt_opens_think,
                tool_open=self.tool_open,
            )
            eos_info: dict[str, Any] = {}
            out_toks = 0
            failed = False
            err_resp: web.Response | None = None
            try:
                async for result in job:
                    if result.get("stage") == "streaming":
                        chunk_txt = result.get("text", "")
                        if chunk_txt:
                            r_delta, c_delta = splitter.feed(chunk_txt)
                            delta: dict[str, Any] = {}
                            if r_delta:
                                delta["reasoning_content"] = r_delta
                            if c_delta:
                                delta["content"] = c_delta
                            if delta:
                                await ensure_prepared()
                                payload = {
                                    "id": rid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": self.args.served_model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                                await resp.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
                    if result.get("eos"):
                        eos_info = result
                        out_toks = int(result.get("new_tokens") or out_toks)
                        break

                rem_r, rem_c, raw_tool = splitter.flush()
                tool_calls: list[dict] = []
                if raw_tool:
                    extra_c, tool_calls = parse_tool_calls(raw_tool, tool_schemas, self.tool_open, self.tool_close)
                    if extra_c:
                        rem_c += extra_c
                if rem_r or rem_c:
                    await ensure_prepared()
                    delta = {}
                    if rem_r:
                        delta["reasoning_content"] = rem_r
                    if rem_c:
                        delta["content"] = rem_c
                    payload = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.args.served_model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())

                if tool_calls:
                    await ensure_prepared()
                    tc_deltas = [
                        {
                            "index": i,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                        for i, tc in enumerate(tool_calls)
                    ]
                    payload = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.args.served_model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())

                await ensure_prepared()
                finish = "tool_calls" if tool_calls else (
                    "length" if eos_info.get("eos_reason") == "max_new_tokens" else "stop"
                )
                final_chunk = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.args.served_model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                }
                await resp.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode())

                cached = min(int(eos_info.get("cached_tokens") or 0), prompt_toks)
                if include_usage:
                    usage_chunk = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.args.served_model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": out_toks,
                            "total_tokens": prompt_toks + out_toks,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    }
                    await resp.write(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode())
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                self._record_stats(rid, True, prompt_toks, out_toks, eos_info, time.time() - t0)
            except (ConnectionResetError, asyncio.CancelledError):
                await job.cancel()
            except Exception as e:
                failed = True
                err_type = type(e).__name__
                err_msg = str(e)
                print(
                    f"[exl3-server] stream {rid} failed: {err_type}: {err_msg}\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
                await job.cancel()
                if not prepared:
                    err_resp = web.json_response(
                        {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}},
                        status=500,
                    )
                else:
                    try:
                        err_payload = {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}}
                        await resp.write(f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode())
                        await resp.write(b"data: [DONE]\n\n")
                        await resp.write_eof()
                    except Exception:
                        pass
            finally:
                self.requests_running = max(0, self.requests_running - 1)
                if self.requests_running == 0:
                    if getattr(self.generator, "error", None) is not None:
                        await self._recover_generator_if_dead()
                    else:
                        self._release_cuda_cache(collect_gc=failed)
            return err_resp if err_resp is not None else resp

        # Non-streaming path
        full_text_parts: list[str] = []
        eos_info = {}
        failed = False
        err_resp = None
        try:
            async for result in job:
                if result.get("stage") == "streaming":
                    txt = result.get("text", "")
                    if txt:
                        full_text_parts.append(txt)
                if result.get("eos"):
                    eos_info = result
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            await job.cancel()
            raise
        except Exception as e:
            failed = True
            err_type = type(e).__name__
            err_msg = str(e)
            print(
                f"[exl3-server] request {rid} failed: {err_type}: {err_msg}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
            await job.cancel()
            err_resp = web.json_response(
                {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}},
                status=500,
            )
        finally:
            self.requests_running = max(0, self.requests_running - 1)
            if self.requests_running == 0:
                if getattr(self.generator, "error", None) is not None:
                    await self._recover_generator_if_dead()
                else:
                    self._release_cuda_cache(collect_gc=failed)
        if err_resp is not None:
            return err_resp

        raw_text = "".join(full_text_parts)
        reasoning, visible = split_reasoning(
            raw_text,
            enable_thinking,
            think_open=self.think_open,
            think_close=self.think_close,
            prompt_opens_think=self.prompt_opens_think,
        )
        tool_calls = []
        if tools and self.tool_open in visible:
            visible, tool_calls = parse_tool_calls(visible, tool_schemas, self.tool_open, self.tool_close)

        out_toks = int(eos_info.get("new_tokens") or 0)
        cached = min(int(eos_info.get("cached_tokens") or 0), prompt_toks)
        self._record_stats(rid, False, prompt_toks, out_toks, eos_info, time.time() - t0)

        msg: dict[str, Any] = {"role": "assistant", "content": visible if visible or not tool_calls else None}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls

        finish = "tool_calls" if tool_calls else (
            "length" if eos_info.get("eos_reason") == "max_new_tokens" else "stop"
        )
        return web.json_response(
            {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": self.args.served_model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": out_toks,
                    "total_tokens": prompt_toks + out_toks,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )

    async def handle_completions(self, request: web.Request) -> web.StreamResponse:
        from exllamav3 import AsyncJob

        await self._recover_generator_if_dead()

        try:
            body = await request.json()
        except Exception as e:
            return web.json_response({"error": {"message": f"Invalid JSON: {e}"}}, status=400)

        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            return web.json_response({"error": {"message": "`prompt` must be a string"}}, status=400)

        streaming = bool(body.get("stream", False))
        input_ids = self.tokenizer.encode(prompt, add_bos=True, encode_special_tokens=True)
        prompt_toks = int(input_ids.shape[-1])
        try:
            max_new = _clamp_max_tokens(prompt_toks, body.get("max_tokens"), self.context_length, self.args.default_max_tokens)
            sampler = self._build_sampler(body)
        except ValueError as e:
            return web.json_response({"error": {"message": str(e)}}, status=400)

        stop_conditions: list[Any] = list(self.config.eos_token_id_list)
        stop_extra = body.get("stop")
        if isinstance(stop_extra, str):
            stop_conditions.append(stop_extra)
        elif isinstance(stop_extra, list):
            stop_conditions.extend(stop_extra)

        rid = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        t0 = time.time()
        seed = int(body["seed"]) if body.get("seed") is not None else None

        self.requests_running += 1
        job = AsyncJob(
            self.generator,
            input_ids=input_ids,
            max_new_tokens=max_new,
            stop_conditions=stop_conditions,
            sampler=sampler,
            seed=seed,
        )

        if streaming:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            prepared = False

            async def ensure_prepared() -> None:
                nonlocal prepared
                if not prepared:
                    await resp.prepare(request)
                    prepared = True

            eos_info: dict[str, Any] = {}
            failed = False
            err_resp: web.Response | None = None
            try:
                async for result in job:
                    if result.get("stage") == "streaming":
                        txt = result.get("text", "")
                        if txt:
                            await ensure_prepared()
                            chunk = {
                                "id": rid,
                                "object": "text_completion",
                                "created": created,
                                "model": self.args.served_model_name,
                                "choices": [{"text": txt, "index": 0, "finish_reason": None}],
                            }
                            await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                    if result.get("eos"):
                        eos_info = result
                        break
                await ensure_prepared()
                finish = "length" if eos_info.get("eos_reason") == "max_new_tokens" else "stop"
                final_chunk = {
                    "id": rid,
                    "object": "text_completion",
                    "created": created,
                    "model": self.args.served_model_name,
                    "choices": [{"text": "", "index": 0, "finish_reason": finish}],
                }
                await resp.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode())
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                self._record_stats(rid, True, prompt_toks, int(eos_info.get("new_tokens") or 0), eos_info, time.time() - t0)
            except (ConnectionResetError, asyncio.CancelledError):
                await job.cancel()
            except Exception as e:
                failed = True
                err_type = type(e).__name__
                err_msg = str(e)
                print(
                    f"[exl3-server] completion stream {rid} failed: {err_type}: {err_msg}\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
                await job.cancel()
                if not prepared:
                    err_resp = web.json_response(
                        {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}},
                        status=500,
                    )
                else:
                    try:
                        err_payload = {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}}
                        await resp.write(f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode())
                        await resp.write(b"data: [DONE]\n\n")
                        await resp.write_eof()
                    except Exception:
                        pass
            finally:
                self.requests_running = max(0, self.requests_running - 1)
                if self.requests_running == 0:
                    if getattr(self.generator, "error", None) is not None:
                        await self._recover_generator_if_dead()
                    else:
                        self._release_cuda_cache(collect_gc=failed)
            return err_resp if err_resp is not None else resp

        parts: list[str] = []
        eos_info = {}
        failed = False
        err_resp = None
        try:
            async for result in job:
                if result.get("stage") == "streaming" and result.get("text"):
                    parts.append(result["text"])
                if result.get("eos"):
                    eos_info = result
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            await job.cancel()
            raise
        except Exception as e:
            failed = True
            err_type = type(e).__name__
            err_msg = str(e)
            print(
                f"[exl3-server] completion {rid} failed: {err_type}: {err_msg}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
            await job.cancel()
            err_resp = web.json_response(
                {"error": {"message": f"Generation failed: {err_msg}", "type": err_type}},
                status=500,
            )
        finally:
            self.requests_running = max(0, self.requests_running - 1)
            if self.requests_running == 0:
                if getattr(self.generator, "error", None) is not None:
                    await self._recover_generator_if_dead()
                else:
                    self._release_cuda_cache(collect_gc=failed)
        if err_resp is not None:
            return err_resp

        out_toks = int(eos_info.get("new_tokens") or 0)
        cached = min(int(eos_info.get("cached_tokens") or 0), prompt_toks)
        self._record_stats(rid, False, prompt_toks, out_toks, eos_info, time.time() - t0)
        finish = "length" if eos_info.get("eos_reason") == "max_new_tokens" else "stop"
        return web.json_response(
            {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": self.args.served_model_name,
                "choices": [{"text": "".join(parts), "index": 0, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": out_toks,
                    "total_tokens": prompt_toks + out_toks,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3.8-27B EXL3 OpenAI-compatible Server")
    p.add_argument("--model-dir", "--model_dir", dest="model_dir", required=True)
    p.add_argument("--served-model-name", dest="served_model_name", default="qwen3.8-27b-exl3")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    # Memory / KV cache
    p.add_argument("--gpu-split", "--gpu_split", dest="gpu_split", default="auto")
    p.add_argument("--cache-size", "--cache_size", dest="cache_size", type=int, default=262144)
    p.add_argument("--cache-quant", "--cache_quant", dest="cache_quant", default="4")
    p.add_argument("--chunk-size", "--chunk_size", dest="chunk_size", type=int, default=4096)
    p.add_argument("--recurrent-state-fp32", dest="recurrent_state_fp32", action="store_true")
    p.add_argument("--cpu-cache-size", dest="cpu_cache_size", type=float, default=8.0)
    p.add_argument("--disk-cache-dir", dest="disk_cache_dir", default="")
    p.add_argument("--disk-cache-size", dest="disk_cache_size", type=float, default=50.0)
    p.add_argument("--recurrent-cache-size", dest="recurrent_cache_size", type=float, default=4.0)
    p.add_argument("--max-batch-size", dest="max_batch_size", type=int, default=4)
    p.add_argument("--autosplit-max-batch-size", dest="autosplit_max_batch_size", type=int, default=1)
    p.add_argument("--moe-cpu-split", dest="moe_cpu_split", type=int, default=0)
    p.add_argument("--moe-pinned-arena", dest="moe_pinned_arena", action="store_true")
    p.add_argument("--embed-stream", dest="embed_stream", action="store_true")

    # Speculative decoding
    p.add_argument("--draft-mode", dest="draft_mode", choices=("mtp", "dflash2", "none"), default="mtp")
    p.add_argument("--draft-model-dir", dest="draft_model_dir", default="")
    p.add_argument("--num-draft-tokens", dest="num_draft_tokens", type=int, default=None)
    p.add_argument("--sparse-draft-head", dest="sparse_draft_head", type=int, default=32768)
    p.add_argument("--hybrid-draft-tokens", dest="hybrid_draft_tokens", type=int, default=16)
    p.add_argument("--dynamic-draft", dest="dynamic_draft", action="store_true")
    p.add_argument("--draft-confidence", dest="draft_confidence", type=float, default=0.4)
    p.add_argument("--draft-max-rows", dest="draft_max_rows", type=int, default=16)
    p.add_argument("--ngram-match-min", dest="ngram_match_min", type=int, default=0)
    p.add_argument("--ngram-corpus", dest="ngram_corpus", default="")

    # Vision
    p.add_argument("--vision", choices=("auto", "resident", "pinned", "off"), default="auto")
    p.add_argument("--vision-resident-min-free-gib", dest="vision_resident_min_free_gib", type=float, default=1.8)
    p.add_argument("--image-max-pixels", dest="image_max_pixels", type=int, default=1048576)
    p.add_argument("--vision-allow-urls", dest="vision_allow_urls", action="store_true")

    # Defaults (aligning with Qwen3.8-27B generation_config.json)
    p.add_argument("--default-temperature", dest="default_temperature", type=float, default=1.0)
    p.add_argument("--default-top-p", dest="default_top_p", type=float, default=0.95)
    p.add_argument("--default-top-k", dest="default_top_k", type=int, default=20)
    p.add_argument("--default-min-p", dest="default_min_p", type=float, default=0.0)
    p.add_argument("--default-repetition-penalty", dest="default_repetition_penalty", type=float, default=1.0)
    p.add_argument("--default-presence-penalty", dest="default_presence_penalty", type=float, default=0.0)
    p.add_argument("--default-max-tokens", dest="default_max_tokens", type=int, default=16384)
    p.add_argument("--default-thinking", dest="default_thinking", type=int, default=1)
    p.add_argument("--default-reasoning-effort", dest="default_reasoning_effort", default="xhigh")
    p.add_argument("--no-warmup", dest="no_warmup", action="store_true")
    return p.parse_args(argv)


async def run_server(runtime: ServerRuntime) -> None:
    runtime.start_async_generator()
    await runtime.warmup_generator()
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.router.add_get("/health", runtime.handle_health)
    app.router.add_get("/metrics", runtime.handle_metrics)
    app.router.add_get("/v1/models", runtime.handle_models)
    app.router.add_post("/v1/chat/completions", runtime.handle_chat_completions)
    app.router.add_post("/v1/completions", runtime.handle_completions)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, runtime.args.host, runtime.args.port)
    await site.start()
    print(
        f"[exl3-server] Starting OpenAI server on http://{runtime.args.host}:{runtime.args.port}",
        flush=True,
    )
    print("[exl3-server] Application startup complete", flush=True)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    await stop_event.wait()
    print("[exl3-server] Shutting down cleanly...", flush=True)
    try:
        await asyncio.wait_for(runner.cleanup(), timeout=5.0)
    except asyncio.TimeoutError:
        print("[exl3-server] HTTP runner cleanup timed out; continuing shutdown", flush=True)
    if runtime.generator is not None:
        try:
            await asyncio.wait_for(runtime.generator.close(), timeout=5.0)
        except asyncio.TimeoutError:
            print("[exl3-server] AsyncGenerator close timed out; exiting", flush=True)
    print("[exl3-server] Shutdown complete.", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runtime = ServerRuntime(args)
    runtime.load()
    asyncio.run(run_server(runtime))
    # Explicit fast exit after clean runner + generator shutdown so lingering background
    # threads cannot stall SIGTERM handling.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
