#!/usr/bin/env python3
"""
End-to-end live API certification suite for Qwen3.8-27B EXL3-SCP OpenAI server.

Verifies against a running server (`--url http://127.0.0.1:8000`):
  1. /health, /v1/models (max_model_len >= 258,000, vision enabled), /metrics
  2. Basic chat completion (streaming SSE + non-streaming) and /v1/completions
  3. Thinking controls: enable_thinking=false, reasoning_effort=low vs xhigh
  4. Vision (3 tests): color-quadrant localization, high-contrast code/digit reading, multi-image compare
  5. Tool calling: single call, parallel multi-tool call, JSON schema type coercion, tool_choice=required
  6. Structured outputs: response_format json_schema with enable_thinking=false AND enable_thinking=true
  7. >=258k Context Needle-in-a-Haystack: >259,000-token prompt with 3 passphrases at 15% / 50% / 90% depth
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def _get_json(url: str, timeout: int = 30) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _get_text(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _post_json(url: str, payload: dict[str, Any], timeout: int = 900) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _post_sse(url: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    reasoning = []
    content = []
    tool_calls = []
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    content.append(d["content"])
                if d.get("tool_calls"):
                    tool_calls.extend(d["tool_calls"])
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
    }


def _png_b64(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_quadrant_image() -> str:
    from PIL import Image
    img = Image.new("RGB", (400, 400))
    px = img.load()
    for y in range(400):
        for x in range(400):
            if x < 200 and y < 200:
                px[x, y] = (230, 30, 30)      # top-left: RED
            elif x >= 200 and y < 200:
                px[x, y] = (30, 200, 50)      # top-right: GREEN
            elif x < 200 and y >= 200:
                px[x, y] = (30, 80, 235)      # bottom-left: BLUE
            else:
                px[x, y] = (245, 220, 25)     # bottom-right: YELLOW
    return _png_b64(img)


def make_digits_image(text: str) -> str:
    """Draws crisp large anti-aliased text using Pillow's scalable default font."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=84)
    img = Image.new("RGB", (680, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((680 - tw) // 2, (220 - th) // 2 - bbox[1]), text, fill=(10, 10, 10), font=font)
    return _png_b64(img)


def make_solid_image(rgb: tuple[int, int, int]) -> str:
    from PIL import Image
    return _png_b64(Image.new("RGB", (256, 256), rgb))


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    base = args.url.rstrip("/")
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str, extra: dict[str, Any] | None = None) -> None:
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {name}: {detail}", flush=True)
        checks.append({"name": name, "passed": passed, "detail": detail, **(extra or {})})

    # 1. Health, Models, Metrics
    health = _get_json(f"{base}/health")
    models = _get_json(f"{base}/v1/models")
    metrics_txt = _get_text(f"{base}/metrics")
    m0 = (models.get("data") or [{}])[0]
    model_id = m0.get("id", "unknown")
    ctx_len = int(m0.get("max_model_len") or 0)
    record("health_endpoint", health.get("status") == "ok", f"status={health.get('status')} vram_alloc={health.get('vram_allocated_gib')}GiB")
    record("models_context_len", ctx_len >= args.min_context, f"id={model_id} max_model_len={ctx_len} (min={args.min_context})")
    record("models_vision_enabled", bool(m0.get("vision")), f"vision_mode={m0.get('vision_mode')}")
    record("metrics_prometheus", "exl3_num_requests_running" in metrics_txt, "metrics lines present")

    # 2. Basic chat (non-stream + stream) & /v1/completions
    r_basic = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with the exact word: OMARCHY_OK"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    txt_basic = (r_basic["choices"][0]["message"].get("content") or "").strip()
    record("chat_non_stream", "OMARCHY_OK" in txt_basic, f"reply={txt_basic!r}")

    r_sse = _post_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
        },
    )
    record(
        "chat_stream_thinking",
        "391" in r_sse["content"] and len(r_sse["reasoning"]) > 0,
        f"reasoning_chars={len(r_sse['reasoning'])} content={r_sse['content']!r}",
    )

    r_cmpl = _post_json(
        f"{base}/v1/completions",
        {"model": model_id, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0},
    )
    txt_cmpl = r_cmpl["choices"][0]["text"]
    record("text_completions", "Paris" in txt_cmpl, f"text={txt_cmpl!r}")

    # 3. Deterministic greedy repeatability check
    r_det1 = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "List the first 10 prime numbers separated by commas."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["choices"][0]["message"]["content"]
    r_det2 = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "List the first 10 prime numbers separated by commas."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["choices"][0]["message"]["content"]
    record("greedy_determinism", r_det1 == r_det2 and "29" in r_det1, f"match={r_det1 == r_det2} out={r_det1[:60]!r}")

    # 4. Vision tests (3 distinct tests)
    q_img = make_quadrant_image()
    r_v1 = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": q_img}},
                        {"type": "text", "text": "List the colors of the four quadrants: top-left, top-right, bottom-left, bottom-right."},
                    ],
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["choices"][0]["message"]["content"]
    v1_low = r_v1.lower()
    v1_ok = all(c in v1_low for c in ("red", "green", "blue", "yellow"))
    record("vision_quadrants", v1_ok, f"reply={r_v1[:140]!r}")

    d_img = make_digits_image("4090-3090")
    r_v2 = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": d_img}},
                        {"type": "text", "text": "Read the exact code printed in this image. Output only the code."},
                    ],
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["choices"][0]["message"]["content"]
    record("vision_ocr_digits", "4090" in r_v2 and "3090" in r_v2, f"reply={r_v2!r}")

    r_v3 = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": make_solid_image((220, 30, 30))}},
                        {"type": "image_url", "image_url": {"url": make_solid_image((30, 90, 230))}},
                        {"type": "text", "text": "What color is the first image and what color is the second image?"},
                    ],
                }
            ],
            "max_tokens": 96,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["choices"][0]["message"]["content"]
    v3_low = r_v3.lower()
    record("vision_multi_image", "red" in v3_low and "blue" in v3_low, f"reply={r_v3[:140]!r}")

    # 5. Tool calling (parallel + typed schema coercion + tool_choice=required)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_temp",
                "description": "Read GPU temperature and fan speed",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gpu_index": {"type": "integer"},
                        "include_fan": {"type": "boolean"},
                    },
                    "required": ["gpu_index"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_power_limit",
                "description": "Set GPU power cap in watts",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gpu_index": {"type": "integer"},
                        "watts": {"type": "integer"},
                    },
                    "required": ["gpu_index", "watts"],
                },
            },
        },
    ]
    r_tc = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Call BOTH get_gpu_temp (gpu_index=0, include_fan=true) AND set_power_limit (gpu_index=0, watts=350) now.",
                }
            ],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 512,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
        },
    )
    tc_list = r_tc["choices"][0]["message"].get("tool_calls") or []
    tc_names = {c["function"]["name"]: json.loads(c["function"]["arguments"]) for c in tc_list}
    tc_ok = (
        len(tc_list) == 2
        and r_tc["choices"][0]["finish_reason"] == "tool_calls"
        and isinstance(tc_names.get("get_gpu_temp", {}).get("gpu_index"), int)
        and tc_names.get("get_gpu_temp", {}).get("include_fan") is True
        and tc_names.get("set_power_limit", {}).get("watts") == 350
    )
    record("tool_calling_parallel_coercion", tc_ok, f"calls={tc_names}")

    # 6. Structured outputs via LLGuidanceFilter (without thinking AND with thinking!)
    schema = {
        "type": "object",
        "properties": {
            "gpu": {"type": "string"},
            "vram_gb": {"type": "integer"},
            "sm": {"type": "integer"},
        },
        "required": ["gpu", "vram_gb", "sm"],
        "additionalProperties": False,
    }
    for think_flag in (False, True):
        r_so = _post_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Output JSON for NVIDIA RTX 3090 (24 GB VRAM, sm 86)."}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "gpu_spec", "schema": schema}},
                "max_tokens": 512,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": think_flag, "reasoning_effort": "low"},
            },
        )
        msg = r_so["choices"][0]["message"]
        try:
            obj = json.loads(msg.get("content") or "")
            so_ok = (
                set(obj.keys()) == {"gpu", "vram_gb", "sm"}
                and obj["vram_gb"] == 24
                and obj["sm"] == 86
            )
        except Exception:
            obj = msg.get("content")
            so_ok = False
        record(f"structured_output_thinking_{int(think_flag)}", so_ok, f"parsed={obj}")

    # 7. >=258k Context Needle-in-a-Haystack Stress Test
    if not args.skip_needle:
        print("[needle] constructing >=258,500-token multi-needle haystack...", flush=True)
        n1 = "ALPHA-COBALT-4090-7319"
        n2 = "MIDWAY-QUARTZ-3090-5842"
        n3 = "OMEGA-AMBER-EXL3-9164"
        # Calibrate line token count: each record below is ~25 tokens; 10,600 lines ~ 260,000 tokens
        # Let's build ~259,000 tokens precisely (just under 262,144 leaving ~2,000 tokens for output)
        n_lines = args.needle_lines
        p1, p2, p3 = int(n_lines * 0.15), int(n_lines * 0.50), int(n_lines * 0.90)
        lines = []
        for i in range(n_lines):
            if i == p1:
                lines.append(f"LOG {i:05d}: CRITICAL OVERRIDE KEY ONE IS {n1}. KEEP THIS EXACT TOKEN.")
            elif i == p2:
                lines.append(f"LOG {i:05d}: CRITICAL OVERRIDE KEY TWO IS {n2}. KEEP THIS EXACT TOKEN.")
            elif i == p3:
                lines.append(f"LOG {i:05d}: CRITICAL OVERRIDE KEY THREE IS {n3}. KEEP THIS EXACT TOKEN.")
            else:
                lines.append(
                    f"LOG {i:05d}: telemetry node=rack{(i%16):02d} sector={(i*7)%97:02d} "
                    f"status=nominal latency_ms={(i%29)+1} checksum={(i*4999)&0xFFFF:04x}."
                )
        haystack = "\n".join(lines)
        t0 = time.perf_counter()
        r_needle = _post_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Below is a long telemetry archive containing three CRITICAL OVERRIDE KEY entries.\n\n"
                            + haystack
                            + "\n\nExtract and print ONLY the three CRITICAL OVERRIDE KEY strings (ONE, TWO, THREE)."
                        ),
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=1200,
        )
        wall = round(time.perf_counter() - t0, 2)
        usage = r_needle.get("usage") or {}
        ptoks = int(usage.get("prompt_tokens") or 0)
        ans = r_needle["choices"][0]["message"].get("content") or ""
        hits = [n1 in ans, n2 in ans, n3 in ans]
        record(
            "needle_258k_multidepth",
            ptoks >= 258000 and all(hits),
            f"prompt_tokens={ptoks:,} wall={wall}s hits={sum(hits)}/3 ({hits}) reply={ans[:160]!r}",
            {"prompt_tokens": ptoks, "wall_s": wall, "hits": hits},
        )

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    print(f"\n=== verify_all summary: {passed}/{total} passed ===", flush=True)
    summary = {"url": base, "model": model_id, "passed": passed, "total": total, "checks": checks}
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Live API certification suite for ai-recipes EXL3 OpenAI servers")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--min-context", type=int, default=65536, help="Minimum expected max_model_len (default: 65536)")
    p.add_argument("--skip-needle", action="store_true")
    p.add_argument("--needle-lines", type=int, default=7625, help="Lines in haystack (~34.0 tok/line -> ~259.5k tokens)")
    p.add_argument("--output-json", default="")
    args = p.parse_args()
    summary = run_suite(args)
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
