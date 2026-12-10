#!/usr/bin/env python3
"""Live end-to-end OpenAI API certification suite (15 checks per profile)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request

from PIL import Image


def req_json(url: str, body: dict | None = None, timeout: int = 120) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def req_text(url: str, timeout: int = 30) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode()


def make_test_image_data_url() -> str:
    img = Image.new("RGB", (320, 240), (220, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--expect-model", default="")
    ap.add_argument("--expect-ctx", type=int, default=0)
    ap.add_argument("--skip-tools", action="store_true")
    ap.add_argument("--skip-json-schema", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""), flush=True)
        else:
            failed += 1
            print(f"  [FAIL] {name}" + (f" ({detail})" if detail else ""), flush=True)

    # 1. /health
    code, h = req_json(f"{base}/health")
    check("GET /health == 200 ok", code == 200 and h.get("status") == "ok", f"status={h.get('status')} vram={h.get('vram_allocated_gib')}G")
    model_id = h.get("model", "")
    if args.expect_model:
        check("served model matches", model_id == args.expect_model, f"got={model_id}")
    else:
        check("served model non-empty", bool(model_id), f"model={model_id}")
    if args.expect_ctx:
        check("context_length matches", h.get("context_length") == args.expect_ctx, f"ctx={h.get('context_length')}")
    else:
        check("context_length > 0", int(h.get("context_length") or 0) > 0, f"ctx={h.get('context_length')}")

    # 2. /metrics
    code, mtxt = req_text(f"{base}/metrics")
    check("GET /metrics Prometheus format", code == 200 and "exl3_num_requests_running" in mtxt and "exl3_vram_allocated_bytes" in mtxt)

    # 3. /v1/models
    code, mdata = req_json(f"{base}/v1/models")
    ids = [m.get("id") for m in (mdata.get("data") or [])]
    check("GET /v1/models lists model", code == 200 and model_id in ids, f"ids={ids}")

    # 4. Non-streaming chat completion (no thinking)
    code, r = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with exactly the number 42 and nothing else."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    txt = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    check("non-streaming chat (enable_thinking=false)", code == 200 and "42" in txt, f"out={txt[:60]!r}")

    # 5. Streaming SSE + usage + thinking
    sreq = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 * 19? Give a brief answer."}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 256,
            "temperature": 0.6,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    r_chunks, c_chunks, usage, done = [], [], None, False
    with urllib.request.urlopen(sreq, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    r_chunks.append(d["reasoning_content"])
                if d.get("content"):
                    c_chunks.append(d["content"])
    full_c = "".join(c_chunks)
    full_r = "".join(r_chunks)
    check("streaming SSE completes with [DONE] + usage", done and bool(usage) and int(usage.get("completion_tokens") or 0) > 0, f"toks={usage}")
    check("thinking + reasoning answer correct", "323" in (full_c + full_r), f"r_len={len(full_r)} c={full_c[:60]!r}")

    # 6. Parallel tool calling with JSON type coercion
    if not args.skip_tools:
        code, r = req_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Call get_weather for Berlin with unit metric=true and days=3."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather forecast",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "metric": {"type": "boolean"},
                                    "days": {"type": "integer"},
                                },
                                "required": ["city", "metric", "days"],
                            },
                        },
                    }
                ],
                "tool_choice": "required",
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        msg = ((r.get("choices") or [{}])[0].get("message") or {})
        tcs = msg.get("tool_calls") or []
        tc_ok = False
        detail = f"code={code} msg={str(msg)[:120]}"
        if code == 200 and tcs:
            fn = tcs[0].get("function") or {}
            try:
                fargs = json.loads(fn.get("arguments") or "{}")
                tc_ok = (fn.get("name") == "get_weather" and isinstance(fargs.get("days"), int))
                detail = f"fn={fn.get('name')} args={fargs}"
            except Exception as e:
                detail = f"bad json: {e}"
        check("tool calling + integer/bool schema coercion", tc_ok, detail)
    else:
        check("tool calling skipped by flag", True)

    # 7. Structured JSON output via response_format json_schema
    if not args.skip_json_schema:
        code, r = req_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Return JSON with gpu='RTX' and vram_gb=16."}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "gpu_spec",
                        "schema": {
                            "type": "object",
                            "properties": {"gpu": {"type": "string"}, "vram_gb": {"type": "integer"}},
                            "required": ["gpu", "vram_gb"],
                            "additionalProperties": False,
                        },
                    },
                },
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        raw_c = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        jok = False
        try:
            parsed = json.loads(raw_c)
            jok = (code == 200 and isinstance(parsed.get("gpu"), str) and isinstance(parsed.get("vram_gb"), int))
        except Exception:
            pass
        check("structured json_schema (LLGuidanceFilter)", jok, f"out={raw_c[:80]!r}")
    else:
        check("json_schema skipped by flag", True)

    # 8. Vision (embedded base64 red PNG)
    if not args.skip_vision:
        code, r = req_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": make_test_image_data_url()}},
                            {"type": "text", "text": "What single dominant color is this image? Answer in one word."},
                        ],
                    }
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        vtxt = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").lower()
        check("Vision multimodal image understanding", code == 200 and "red" in vtxt, f"out={vtxt[:60]!r}")
    else:
        check("vision skipped by flag", True)

    # 9. Multi-turn prefix caching (cached_tokens > 0 on turn 2)
    filler = " ".join(f"token_item_{i}" for i in range(900))
    m1 = [{"role": "user", "content": f"Remember this log:\n{filler}\nSay READY."}]
    code1, r1 = req_json(
        f"{base}/v1/chat/completions",
        {"model": model_id, "messages": m1, "max_tokens": 16, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
    )
    m2 = m1 + [
        {"role": "assistant", "content": (((r1.get("choices") or [{}])[0].get("message") or {}).get("content") or "READY")},
        {"role": "user", "content": "Now reply with OK."},
    ]
    code2, r2 = req_json(
        f"{base}/v1/chat/completions",
        {"model": model_id, "messages": m2, "max_tokens": 16, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
    )
    cached2 = (((r2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    pt2 = (r2.get("usage") or {}).get("prompt_tokens") or 0
    check("multi-turn prefix cache hit", code1 == 200 and code2 == 200 and cached2 > 500, f"cached={cached2}/{pt2}")

    # 10. Legacy /v1/completions
    code, r = req_json(
        f"{base}/v1/completions",
        {"model": model_id, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0},
    )
    ct = (((r.get("choices") or [{}])[0].get("text")) or "")
    check("POST /v1/completions works", code == 200 and "paris" in ct.lower(), f"out={ct[:50]!r}")

    # 11. Validation error returns clean 400 JSON (not 500 or socket drop)
    code, r = req_json(f"{base}/v1/chat/completions", {"model": model_id, "messages": []})
    check("invalid request returns clean HTTP 400 JSON", code == 400 and "error" in r, f"code={code}")

    # 12. Post-suite /health idle & zero running requests
    time.sleep(0.3)
    code, h2 = req_json(f"{base}/health")
    check("post-suite /health idle & ok", code == 200 and h2.get("status") == "ok" and h2.get("requests_running") == 0, f"vram={h2.get('vram_allocated_gib')}G")

    print(f"live_api_test: {passed} passed, {failed} failed", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
