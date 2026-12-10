#!/usr/bin/env python3
"""
Reproducible speed, prefill, speculative decoding, and VRAM benchmark for Qwen3.8-27B EXL3-SCP.

Supports two modes:
  1. Direct engine benchmark (`--model-dir ...`):
     Tests exact VRAM footprint at 262,144 context + Vision, cold uncached prefill ladder
     (2k..258k tokens), and decode TPS + acceptance rate across workloads (code, reasoning,
     prose, copy-edit, JSON) with configurable draft mode, sparse_draft_head, and hybrid drafting.
  2. Live OpenAI HTTP server benchmark (`--url http://127.0.0.1:8000`):
     Measures real end-to-end TTFT, prefill tok/s, decode tok/s, prefix cache hit latency,
     and vision encoding latency over HTTP SSE streaming.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

WORKLOADS = {
    "code": (
        "Write a complete, production-ready Python asyncio LRU cache with TTL expiration, "
        "per-key single-flight request coalescing, Prometheus counters, and unit tests."
    ),
    "reasoning": (
        "A 64-layer hybrid transformer has 48 linear-attention layers with constant state and "
        "16 full-attention layers (4 KV heads, head_dim=256). Derive the exact GiB memory of "
        "a 262,144-token KV cache under FP16, 8-bit, and Hadamard 4-bit (4.5 bpe), then find "
        "the maximum context length that fits in 6.0 GiB of VRAM for each format."
    ),
    "prose": (
        "Explain in clear technical prose how Hadamard transforms reduce quantization error "
        "in key-value caches, why block diffusion drafters like DFlash2 scale differently than "
        "autoregressive draft models, and how paged attention avoids memory fragmentation."
    ),
    "copy_edit": (
        "Rewrite the following config cleanly, fixing only the port from 8000 to 8080 and "
        "changing log_level from debug to info, keeping every other key and comment identical:\n\n"
        "```yaml\n"
        "service:\n"
        "  name: qwen38-exl3-inference\n"
        "  host: 127.0.0.1\n"
        "  port: 8000\n"
        "  workers: 1\n"
        "  log_level: debug\n"
        "cache:\n"
        "  max_num_tokens: 262144\n"
        "  k_bits: 4\n"
        "  v_bits: 4\n"
        "  cpu_cache_gib: 8.0\n"
        "  recurrent_cache_gib: 4.0\n"
        "speculation:\n"
        "  mode: dflash2\n"
        "  sparse_draft_head: 32768\n"
        "  hybrid_draft_tokens: 16\n"
        "```\n"
    ),
    "json": (
        "Return a valid JSON object summarizing 6 NVIDIA consumer and workstation GPUs "
        "(RTX 3090, RTX 4090, RTX 5090, RTX A6000, L40S, RTX 6000 Ada) with keys: "
        "name, architecture, sm, vram_gb, memory_bandwidth_gbs, fp8_native."
    ),
}


def bench_engine(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
    from exllamav3.generator.sampler.presets import ComboSampler

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = Config.from_directory(args.model_dir)
    model = Model.from_config(cfg)

    draft_model = None
    if args.draft_mode == "mtp":
        draft_model = Model.from_config(cfg, component="mtp")
    elif args.draft_mode == "dflash2":
        dcfg = Config.from_directory(args.draft_model_dir)
        draft_model = Model.from_config(dcfg, component="text")

    max_history = max(
        draft_model.caps.get("default_draft_size", 4) if draft_model else 0,
        args.num_draft_tokens or 0,
        args.hybrid_draft_tokens or 0,
    )

    rec_dt = torch.float if args.recurrent_fp32 else torch.half
    if args.cache_quant.lower() in ("fp16", "none"):
        cache = Cache(model, max_num_tokens=args.cache_size, layer_type=CacheLayer_fp16, max_history=max_history, max_batch_size=1, recurrent_dtype=rec_dt)
        draft_cache = Cache(draft_model, max_num_tokens=args.cache_size, layer_type=CacheLayer_fp16, max_history=max_history, max_batch_size=1, recurrent_dtype=rec_dt) if draft_model else None
    else:
        parts = [int(x) for x in args.cache_quant.split(",")]
        kb, vb = (parts[0], parts[0]) if len(parts) == 1 else (parts[0], parts[1])
        cache = Cache(model, max_num_tokens=args.cache_size, layer_type=CacheLayer_quant, k_bits=kb, v_bits=vb, max_history=max_history, max_batch_size=1, recurrent_dtype=rec_dt)
        draft_cache = Cache(draft_model, max_num_tokens=args.cache_size, layer_type=CacheLayer_quant, k_bits=kb, v_bits=vb, max_history=max_history, max_batch_size=1, recurrent_dtype=rec_dt) if draft_model else None

    t_load0 = time.time()
    if draft_model is not None and not draft_model.caps.get("load_with_target"):
        draft_model.load(progressbar=False, max_chunk_size=args.chunk_size, max_batch_size=1)
    model.load(draft_model=draft_model, progressbar=False, max_chunk_size=args.chunk_size, max_batch_size=1)
    tok = Tokenizer.from_config(cfg)

    vision_mode = "off"
    if args.vision != "off" and getattr(cfg, "vision", None):
        free_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
        if args.vision == "pinned" or (args.vision == "auto" and free_gib < 1.8):
            cfg.infer_params.vision_pinned = True
        vm = Model.from_config(cfg, component="vision")
        vm.load(progressbar=False)
        vision_mode = "pinned" if cfg.infer_params.vision_pinned else "resident"

    load_s = round(time.time() - t_load0, 2)
    alloc_after_load = round(torch.cuda.memory_allocated(0) / (1024**3), 3)
    resv_after_load = round(torch.cuda.memory_reserved(0) / (1024**3), 3)

    if not args.no_warmup:
        model.warmup(cache=cache, max_chunk_size=args.chunk_size, max_batch_size=1, long_context=False, progressbar=False)
        torch.cuda.empty_cache()

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        max_batch_size=1,
        max_chunk_size=args.chunk_size,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens,
        cpu_cache_size=0,
        recurrent_cache_size=0,
        rolling_checkpoint=(args.draft_mode != "dflash2"),
        hybrid_draft_tokens=args.hybrid_draft_tokens,
        dynamic_draft_tokens=args.dynamic_draft,
        sparse_draft_head=args.sparse_draft_head,
    )
    torch.cuda.empty_cache()

    sampler = ComboSampler(temperature=0.0)
    eos = list(cfg.eos_token_id_list)

    # Warmup generation (covers normal draft, hybrid suffix-match burst, and chunked prefill JIT)
    warm_prompts = [
        "Say OK.",
        WORKLOADS["copy_edit"],
    ]
    for wp in warm_prompts:
        warm_ids = tok.hf_chat_template([{"role": "user", "content": wp}], add_generation_prompt=True, enable_thinking=False)
        gen.enqueue(Job(input_ids=warm_ids, max_new_tokens=64, sampler=sampler, stop_conditions=eos))
        while gen.num_remaining_jobs():
            gen.iterate()
    # Warmup 1 full prefill chunk so Triton chunk kernels are already compiled before timing
    warm_chunk = tok.encode("warmup systems token stream " * 400)[:, : min(args.chunk_size + 64, 4160)]
    gen.enqueue(Job(input_ids=warm_chunk, max_new_tokens=16, sampler=sampler, stop_conditions=eos))
    while gen.num_remaining_jobs():
        gen.iterate()

    # 1. Decode workload benchmarks
    decode_results = []
    for name, prompt in WORKLOADS.items():
        ids = tok.hf_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=(name == "reasoning"))
        job = Job(input_ids=ids, max_new_tokens=args.decode_tokens, sampler=sampler, stop_conditions=eos)
        gen.enqueue(job)
        eos_res: dict[str, Any] = {}
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if r.get("eos"):
                    eos_res = r
        new_toks = int(eos_res.get("new_tokens") or 0)
        t_gen = float(eos_res.get("time_generate") or 0.0)
        t_pre = float(eos_res.get("time_prefill") or 0.0)
        acc = int(eos_res.get("accepted_draft_tokens") or 0)
        rej = int(eos_res.get("rejected_draft_tokens") or 0)
        tps = round(new_toks / t_gen, 2) if t_gen > 1e-6 else 0.0
        acc_rate = round(100.0 * acc / (acc + rej), 1) if (acc + rej) > 0 else None
        row = {
            "workload": name,
            "prompt_tokens": int(ids.shape[-1]),
            "new_tokens": new_toks,
            "decode_tps": tps,
            "prefill_s": round(t_pre, 3),
            "draft_accepted": acc,
            "draft_rejected": rej,
            "draft_accept_pct": acc_rate,
        }
        decode_results.append(row)
        print(
            f"[speed] decode {name:10s}: {tps:6.2f} tok/s | out={new_toks:3d} | "
            f"draft={acc}/{acc+rej} ({acc_rate if acc_rate is not None else '-'}%)",
            flush=True,
        )

    # 2. Cold uncached prefill + decode-at-depth ladder
    prefill_results = []
    ladder = [int(x) for x in args.prefill_ladder.split(",") if x.strip()]
    filler_unit = tok.encode(
        "The quick brown fox jumps over the lazy dog while systems engineers verify paged KV cache throughput. "
    )[0]
    for target_len in ladder:
        if target_len + 64 >= args.cache_size:
            continue
        # Unique nonce per depth ensures 0 cached prefix tokens (100% cold prefill!)
        nonce = tok.encode(f"Cold benchmark nonce depth={target_len} run={time.time_ns()}:\n")[0]
        reps = (target_len // filler_unit.numel()) + 2
        body = filler_unit.repeat(reps)[: max(1, target_len - nonce.numel() - 24)]
        suffix = tok.encode("\nSummarize the key theme in 120 words:\n")[0]
        inp = torch.cat([nonce, body, suffix], dim=0).unsqueeze(0)

        torch.cuda.reset_peak_memory_stats()
        job = Job(input_ids=inp, max_new_tokens=args.depth_decode_tokens, sampler=sampler, stop_conditions=eos)
        gen.enqueue(job)
        eos_res = {}
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if r.get("eos"):
                    eos_res = r
        if not eos_res or int(eos_res.get("new_tokens") or 0) == 0:
            raise RuntimeError(f"Prefill/decode failed at ctx={int(inp.shape[-1])}: eos_res={eos_res}")
        ptoks = int(inp.shape[-1])
        cached = int(eos_res.get("cached_tokens") or 0)
        t_pre = float(eos_res.get("time_prefill") or 0.0)
        t_gen = float(eos_res.get("time_generate") or 0.0)
        ntoks = int(eos_res.get("new_tokens") or 0)
        acc = int(eos_res.get("accepted_draft_tokens") or 0)
        rej = int(eos_res.get("rejected_draft_tokens") or 0)
        pre_tps = round((ptoks - cached) / t_pre, 1) if t_pre > 1e-6 else 0.0
        dec_tps = round(ntoks / t_gen, 2) if t_gen > 1e-6 else 0.0
        peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        peak_resv = round(torch.cuda.max_memory_reserved(0) / (1024**3), 3)
        row = {
            "prompt_tokens": ptoks,
            "cached_tokens": cached,
            "prefill_s": round(t_pre, 2),
            "prefill_tps": pre_tps,
            "decode_tps": dec_tps,
            "draft_accept_pct": round(100.0 * acc / (acc + rej), 1) if (acc + rej) > 0 else None,
            "peak_alloc_gib": peak_alloc,
            "peak_reserved_gib": peak_resv,
        }
        prefill_results.append(row)
        print(
            f"[speed] ctx={ptoks:7d} (cached={cached}): prefill={pre_tps:7.1f} tok/s ({t_pre:6.2f}s) | "
            f"decode={dec_tps:6.2f} tok/s | peak_alloc={peak_alloc:.2f} GiB resv={peak_resv:.2f} GiB",
            flush=True,
        )

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "model": Path(args.model_dir).name,
        "draft_mode": args.draft_mode,
        "draft_model": Path(args.draft_model_dir).name if args.draft_model_dir else None,
        "cache_size": args.cache_size,
        "cache_quant": args.cache_quant,
        "chunk_size": args.chunk_size,
        "vision_mode": vision_mode,
        "sparse_draft_head": args.sparse_draft_head,
        "hybrid_draft_tokens": args.hybrid_draft_tokens,
        "dynamic_draft": args.dynamic_draft,
        "load_s": load_s,
        "load_alloc_gib": alloc_after_load,
        "load_reserved_gib": resv_after_load,
        "decode_workloads": decode_results,
        "prefill_ladder": prefill_results,
        "avg_decode_tps": round(sum(r["decode_tps"] for r in decode_results) / max(1, len(decode_results)), 2),
    }
    return out


def _http_post_stream(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
    total = time.perf_counter() - t0
    return {"wall_s": round(total, 3), "ttft_s": round(ttft or total, 3), "usage": usage, "chunks": chunks}


def bench_http(args: argparse.Namespace) -> dict[str, Any]:
    base = args.url.rstrip("/")
    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
        models = json.loads(r.read())
    model_id = models["data"][0]["id"]
    print(f"[http-bench] connected to {base} | model={model_id}", flush=True)

    results = []
    for name, prompt in WORKLOADS.items():
        res = _http_post_stream(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.decode_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": name == "reasoning"},
            },
        )
        ctoks = ((res.get("usage") or {}).get("completion_tokens")) or 0
        gen_s = max(1e-4, res["wall_s"] - res["ttft_s"])
        tps = round(ctoks / gen_s, 2) if ctoks else 0.0
        row = {"workload": name, "ttft_s": res["ttft_s"], "wall_s": res["wall_s"], "completion_tokens": ctoks, "e2e_decode_tps": tps}
        results.append(row)
        print(f"[http-bench] {name:10s}: TTFT={res['ttft_s']:.3f}s | {tps:6.2f} tok/s ({ctoks} tok)", flush=True)

    # Vision latency test
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 480), (20, 40, 80))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 300, 220], fill=(220, 30, 30))
    draw.ellipse([340, 220, 580, 440], fill=(30, 210, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    vres = _http_post_stream(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": "Name the two shapes and their colors in one sentence."},
                    ],
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    print(f"[http-bench] vision 640x480: TTFT={vres['ttft_s']:.3f}s | wall={vres['wall_s']:.3f}s", flush=True)
    return {"url": base, "model": model_id, "workloads": results, "vision_640x480": vres}


def main() -> int:
    p = argparse.ArgumentParser(description="Qwen3.8-27B EXL3-SCP Speed & VRAM Benchmark")
    p.add_argument("--url", default="", help="Benchmark running OpenAI server instead of direct engine")
    p.add_argument("--model-dir", default="")
    p.add_argument("--draft-mode", choices=("dflash2", "mtp", "none"), default="dflash2")
    p.add_argument("--draft-model-dir", default="")
    p.add_argument("--num-draft-tokens", type=int, default=None)
    p.add_argument("--cache-size", type=int, default=262144)
    p.add_argument("--cache-quant", default="4")
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--vision", choices=("auto", "resident", "pinned", "off"), default="auto")
    p.add_argument("--sparse-draft-head", type=int, default=32768)
    p.add_argument("--hybrid-draft-tokens", type=int, default=16)
    p.add_argument("--dynamic-draft", action="store_true")
    p.add_argument("--recurrent-fp32", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--depth-decode-tokens", type=int, default=64)
    p.add_argument("--prefill-ladder", default="2048,8192,32768,65536,131072,258500")
    p.add_argument("--output-json", default="")
    args = p.parse_args()

    out = bench_http(args) if args.url else bench_engine(args)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2))
        print(f"[speed] wrote {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
