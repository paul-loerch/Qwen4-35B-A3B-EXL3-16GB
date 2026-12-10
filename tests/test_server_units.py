#!/usr/bin/env python3
"""Offline unit tests for server/openai_server.py parsing, streaming, vision, and schema helpers."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CORE))

from server.openai_server import (  # noqa: E402
    GEMMA4_THINK_CLOSE,
    GEMMA4_THINK_OPEN,
    GEMMA4_TOOL_CLOSE,
    GEMMA4_TOOL_OPEN,
    ServerRuntime,
    StreamSplitter,
    _build_tool_schemas,
    _clamp_max_tokens,
    _normalize_reasoning_effort,
    _parse_kv_bits,
    decode_image,
    extract_images,
    normalize_messages,
    parse_args,
    parse_tool_calls,
    split_reasoning,
    tool_choice_directive,
)


def test_parse_kv_bits() -> None:
    assert _parse_kv_bits("4") == (4, 4)
    assert _parse_kv_bits("6,4") == (6, 4)
    assert _parse_kv_bits("none") is None
    assert _parse_kv_bits("fp16") is None
    for bad in ("1", "9", "4,4,4"):
        try:
            _parse_kv_bits(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass


def test_parallel_tool_calls_and_coercion() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_fan",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gpu": {"type": "integer"},
                        "pct": {"type": "number"},
                        "manual": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "meta": {"type": "object"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_temp",
                "parameters": {
                    "type": "object",
                    "properties": {"gpu": {"type": "integer"}},
                },
            },
        },
    ]
    schemas = _build_tool_schemas(tools)
    raw = (
        "Checking both now.\n"
        "<tool_call>\n<function=set_fan>\n"
        "<parameter=gpu>\n0\n</parameter>\n"
        "<parameter=pct>\n72.5\n</parameter>\n"
        "<parameter=manual>\ntrue\n</parameter>\n"
        "<parameter=tags>\n[\"quiet\", \"oc\"]\n</parameter>\n"
        "<parameter=meta>\n{\"profile\": 1}\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_temp>\n"
        "<parameter=gpu>\n0\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    cleaned, calls = parse_tool_calls(raw, schemas)
    assert cleaned == "Checking both now."
    assert len(calls) == 2
    a0 = json.loads(calls[0]["function"]["arguments"])
    a1 = json.loads(calls[1]["function"]["arguments"])
    assert a0 == {"gpu": 0, "pct": 72.5, "manual": True, "tags": ["quiet", "oc"], "meta": {"profile": 1}}
    assert a1 == {"gpu": 0}


def test_stream_splitter_mid_tag_chunks() -> None:
    sp = StreamSplitter(thinking_opened=True, has_tools=True)
    # Split </think> and <tool_call> across 1-2 character chunk boundaries
    stream = "Step 1: plan.</th" + "ink>\n\nHello <to" + "ol_call>\n<function=ping></function>\n</tool_call>"
    r_acc, c_acc = [], []
    for i in range(0, len(stream), 2):
        r, c = sp.feed(stream[i : i + 2])
        r_acc.append(r)
        c_acc.append(c)
    rr, rc, raw_tool = sp.flush()
    r_acc.append(rr)
    c_acc.append(rc)
    assert "".join(r_acc) == "Step 1: plan."
    assert "".join(c_acc).strip() == "Hello"
    _, calls = parse_tool_calls(raw_tool)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "ping"


def test_reasoning_and_clamp() -> None:
    assert split_reasoning("think body</think>\n\nFinal answer", True) == ("think body", "Final answer")
    assert split_reasoning("No think", False) == ("", "No think")
    assert _normalize_reasoning_effort(None, False) == (False, None)
    assert _normalize_reasoning_effort("none", True) == (False, None)
    assert _normalize_reasoning_effort("low", True) == (True, "low")
    assert _normalize_reasoning_effort("high", True) == (True, "xhigh")
    assert _clamp_max_tokens(260000, 16384, 262144, 16384) == 2143


def test_images_and_messages() -> None:
    from PIL import Image
    img = Image.new("RGBA", (2000, 1500), (10, 20, 30, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    dec = decode_image(url, max_pixels=500_000, allow_urls=False)
    assert dec.mode == "RGB"
    assert dec.size[0] * dec.size[1] <= 505_000

    msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}]},
    ]
    norm = normalize_messages(msgs)
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    clean_msgs, urls = extract_images(norm)
    assert len(urls) == 1
    assert clean_msgs[0]["content"][0] == {"type": "image"}

    t, d = tool_choice_directive("required", [{"type": "function", "function": {"name": "f"}}])
    assert t and d and "MUST" in d


def test_gemma4_thinking_and_tool_calls() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "metric": {"type": "boolean"},
                        "days": {"type": "integer"},
                    },
                },
            },
        }
    ]
    schemas = _build_tool_schemas(tools)
    raw_think = '<|channel>thought\n17 * 19 = 323<channel|>\n323'
    r, c = split_reasoning(
        raw_think, True, think_open=GEMMA4_THINK_OPEN, think_close=GEMMA4_THINK_CLOSE, prompt_opens_think=False
    )
    assert r == "17 * 19 = 323" and c == "323"

    sp = StreamSplitter(
        thinking_opened=True,
        has_tools=True,
        think_open=GEMMA4_THINK_OPEN,
        think_close=GEMMA4_THINK_CLOSE,
        prompt_opens_think=False,
        tool_open=GEMMA4_TOOL_OPEN,
    )
    stream = '<|channel>thought\nChecking Berlin.<channel|>\n<|tool_call>call:get_weather{city:<|"|>Berlin<|"|>,days:3,metric:true}<tool_call|>'
    r_acc, c_acc = [], []
    for i in range(0, len(stream), 3):
        rd, cd = sp.feed(stream[i : i + 3])
        r_acc.append(rd)
        c_acc.append(cd)
    rr, rc, raw_tool = sp.flush()
    assert "".join(r_acc) + rr == "Checking Berlin."
    assert ("".join(c_acc) + rc).strip() == ""
    _, calls = parse_tool_calls(raw_tool, schemas, GEMMA4_TOOL_OPEN, GEMMA4_TOOL_CLOSE)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Berlin", "days": 3, "metric": True}


def test_null_sampler_fields_and_non_thinking_model() -> None:
    args = parse_args([
        "--model-dir", "/tmp/dummy",
        "--default-temperature", "0.1",
        "--default-top-p", "1.0",
        "--default-top-k", "50",
        "--default-repetition-penalty", "1.1",
    ])
    rt = ServerRuntime(args)
    # Explicit JSON null values must fall back cleanly to configured defaults (not TypeError)
    sampler = rt._build_sampler({
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "repetition_penalty": None,
        "presence_penalty": None,
        "frequency_penalty": None,
    })
    assert sampler is not None
    # Non-thinking stream (e.g. LFM3-VL-2B with thinking_opened=False) routes all output to content
    sp = StreamSplitter(thinking_opened=False, has_tools=False)
    r1, c1 = sp.feed("Hello ")
    r2, c2 = sp.feed("world!")
    rr, rc, raw_tool = sp.flush()
    assert (r1 + r2 + rr) == ""
    assert (c1 + c2 + rc) == "Hello world!"
    assert raw_tool == ""


def main() -> int:
    tests = [
        test_parse_kv_bits,
        test_parallel_tool_calls_and_coercion,
        test_stream_splitter_mid_tag_chunks,
        test_reasoning_and_clamp,
        test_images_and_messages,
        test_gemma4_thinking_and_tool_calls,
        test_null_sampler_fields_and_non_thinking_model,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"test_server_units: {len(tests)} passed, 0 failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
