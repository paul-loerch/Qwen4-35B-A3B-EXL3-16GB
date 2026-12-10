#!/usr/bin/env python3
"""
Reproducible quality benchmark for ExLlamaV3 models (perplexity, KLD, top-1).

Measures exact full-248,320-vocab KL Divergence (KLD), Top-1 agreement, Top-5 agreement,
and Perplexity (PPL) using ExLlamaV3's Triton measures (`compute_kl_div`, `compute_target_log_probs`)
through real paged KV caches (chunked prefill + teacher-forced single-token decode steps).

Supported modes:
  --mode kv-ablation      Compare KV cache bitwidths (fp16 ref vs 8,4 / 6,4 / 5,4 / 4,4 / 4,3 / 3,3)
                          and recurrent state dtype (fp32 vs fp16) on a single checkpoint.
  --mode kernel-ablation  Verify KLD / Top-1 drift of EXL3_INT8_PREFILL=1 and EXL3_INT8_GEMV={0,1,2}.
  --mode model-compare    Direct logit comparison of SCP 4.00bpw vs SCP 5.00bpw reference.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch


def load_eval_text(text_file: str | None) -> tuple[str, str]:
    """
    Loads a non-repetitive evaluation text corpus.
    Priority: explicit --text-file > local ExLlamaV3 eval texts / WikiText-2 > repo source files.
    Never repeats identical short blocks (repeated text causes degenerate attention loops).
    """
    if text_file:
        p = Path(text_file)
        if not p.is_file():
            raise FileNotFoundError(f"--text-file not found: {text_file}")
        return p.read_text(encoding="utf-8", errors="replace"), f"file:{p.name}"

    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x for x in ds["text"] if x and x.strip())
        if len(text) > 50_000:
            return text, "wikitext-2-raw-v1:test"
    except Exception:
        pass

    # Fallback: concatenate real repository Python, Markdown, and Shell files (zero synthetic repetition)
    repo = Path(__file__).resolve().parent.parent
    parts = []
    for ext in ("*.py", "*.md", "*.sh"):
        for fp in sorted(repo.rglob(ext)):
            if ".git" in fp.parts or ".venv" in fp.parts:
                continue
            parts.append(f"\n# FILE: {fp.relative_to(repo)}\n" + fp.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts), "repo-code-and-docs"


def _parse_kv(spec: str) -> tuple[int, int] | None:
    if spec.lower() in ("fp16", "none"):
        return None
    parts = [int(x) for x in spec.split(",")]
    return (parts[0], parts[0]) if len(parts) == 1 else (parts[0], parts[1])


@torch.inference_mode()
def collect_logits_single(
    model_dir: str,
    cache_quant: str,
    recurrent_fp32: bool,
    prefill_tokens: int,
    decode_tokens: int,
    chunk_size: int,
    cache_size: int,
    text_file: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, float, str]:
    """
    Loads model + real paged Cache, prefills `prefill_tokens` of non-repetitive text, then runs
    `decode_tokens` teacher-forced decode steps (q_len=1) reading back from the real KV cache.
    """
    from exllamav3 import Cache, Config, Model, Tokenizer
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = Config.from_directory(model_dir)
    tok = Tokenizer.from_config(cfg)
    model = Model.from_config(cfg)
    vocab_size = int(getattr(tok, "actual_vocab_size", cfg.vocab_size))

    kv = _parse_kv(cache_quant)
    rec_dt = torch.float if recurrent_fp32 else torch.half
    if kv is None:
        cache = Cache(
            model,
            max_num_tokens=cache_size,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
            recurrent_dtype=rec_dt,
        )
    else:
        cache = Cache(
            model,
            max_num_tokens=cache_size,
            layer_type=CacheLayer_quant,
            k_bits=kv[0],
            v_bits=kv[1],
            max_batch_size=1,
            recurrent_dtype=rec_dt,
        )

    model.load(progressbar=False, max_chunk_size=chunk_size, max_batch_size=1)

    corpus, corpus_src = load_eval_text(text_file)
    ids = tok.encode(corpus)
    need = prefill_tokens + decode_tokens + 1
    if ids.shape[-1] < need:
        raise ValueError(
            f"Corpus '{corpus_src}' has only {ids.shape[-1]} tokens, need {need}. Pass a longer --text-file."
        )
    ids = ids[:, :need].contiguous()

    # Chunked prefill into real paged KV cache + live GDN recurrent state
    is_recurrent = bool(model.caps.get("recurrent_states", False))
    recurrent = [cache.get_new_state()] if is_recurrent else None
    batch_shape = (1, cache_size)

    try:
        pos = 0
        while pos < prefill_tokens:
            end = min(pos + chunk_size, prefill_tokens)
            chunk = ids[:, pos:end]
            params = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": pos,
                "batch_shape": batch_shape,
                "recurrent_states": recurrent,
            }
            model.prefill(chunk, params)
            pos = end

        # Teacher-forced decode steps (q_len=1) — exercises real paged KV decode + GEMV kernels
        logits_list = []
        for step in range(decode_tokens):
            tok_in = ids[:, prefill_tokens + step : prefill_tokens + step + 1]
            params = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": prefill_tokens + step,
                "batch_shape": batch_shape,
                "recurrent_states": recurrent,
            }
            out = model.forward(tok_in, params)
            logits_list.append(out[0, 0, :vocab_size].to(dtype=torch.float16, device="cpu"))
    finally:
        if recurrent:
            for st in recurrent:
                st.free()

    logits = torch.stack(logits_list, dim=0)
    targets = ids[0, prefill_tokens + 1 : prefill_tokens + decode_tokens + 1].cpu()
    peak_gib = torch.cuda.max_memory_allocated(0) / (1024**3)

    model.unload()
    del model, cache, cfg, tok
    gc.collect()
    torch.cuda.empty_cache()
    return logits, targets, vocab_size, peak_gib, corpus_src


@torch.inference_mode()
def compare_logits(
    cand_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    target_ids: torch.Tensor,
    vocab_size: int,
) -> dict[str, float]:
    from exllamav3.util.measures import compute_kl_div, compute_target_log_probs

    device = torch.device("cuda:0")
    n = cand_logits.shape[0]
    batch = 64
    kl_vals = []
    lp_sum = 0.0
    ref_lp_sum = 0.0
    top1_ok = 0
    top5_ok = 0

    for i in range(0, n, batch):
        c = cand_logits[i : i + batch].to(device)
        r = ref_logits[i : i + batch].to(device)
        t = target_ids[i : i + batch].to(device)

        kl = compute_kl_div(c, r, vocab_size)
        kl_vals.append(kl.cpu())

        lp_sum += compute_target_log_probs(c, t, vocab_size).sum().item()
        ref_lp_sum += compute_target_log_probs(r, t, vocab_size).sum().item()

        ref_top1 = r.argmax(dim=-1)
        cand_top5 = c.topk(5, dim=-1).indices
        top1_ok += int((cand_top5[:, 0] == ref_top1).sum().item())
        top5_ok += int((cand_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item())

    all_kl = torch.cat(kl_vals, dim=0)
    mean_kl = float(all_kl.mean().item())
    p95_kl = float(torch.quantile(all_kl, 0.95).item())
    max_kl = float(all_kl.max().item())
    ppl = math.exp(-lp_sum / n)
    ref_ppl = math.exp(-ref_lp_sum / n)
    return {
        "kld_mean": round(mean_kl, 6),
        "kld_p95": round(p95_kl, 6),
        "kld_max": round(max_kl, 6),
        "top1_pct": round(100.0 * top1_ok / n, 2),
        "top5_pct": round(100.0 * top5_ok / n, 2),
        "ppl": round(ppl, 4),
        "ref_ppl": round(ref_ppl, 4),
        "delta_ppl": round(ppl - ref_ppl, 4),
    }


def run_worker_subprocess(
    script_path: str,
    model_dir: str,
    cache_quant: str,
    recurrent_fp32: bool,
    prefill_tokens: int,
    decode_tokens: int,
    chunk_size: int,
    cache_size: int,
    out_pt: str,
    env_overrides: dict[str, str],
    text_file: str = "",
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [
        sys.executable,
        script_path,
        "--worker-out", out_pt,
        "--model-dir", model_dir,
        "--cache-quant", cache_quant,
        "--prefill-tokens", str(prefill_tokens),
        "--decode-tokens", str(decode_tokens),
        "--chunk-size", str(chunk_size),
        "--cache-size", str(cache_size),
    ]
    if text_file:
        cmd.extend(["--text-file", text_file])
    if recurrent_fp32:
        cmd.append("--recurrent-fp32")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({cache_quant}, {env_overrides}):\n{proc.stderr[-1500:]}")
    meta = json.loads(proc.stdout.strip().splitlines()[-1])
    meta["wall_s"] = round(time.time() - t0, 2)
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description="Qwen3.8-27B EXL3-SCP KLD / Top-1 / PPL Quality Benchmark")
    p.add_argument("--worker-out", default="", help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=("kv-ablation", "kernel-ablation", "model-compare"), default="kv-ablation")
    p.add_argument("--model-dir", required=True, help="Reference (or primary) model directory")
    p.add_argument("--compare-model-dir", default="", help="Second model directory for --mode model-compare")
    p.add_argument("--text-file", default="", help="Optional UTF-8 evaluation text file (non-repetitive)")
    p.add_argument("--cache-quant", default="fp16", help=argparse.SUPPRESS)
    p.add_argument("--recurrent-fp32", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prefill-tokens", type=int, default=8192)
    p.add_argument("--decode-tokens", type=int, default=512)
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--cache-size", type=int, default=16384)
    p.add_argument("--kv-variants", default="8,4;6,4;5,4;4,4;4,3;3,3", help="Semicolon-separated KV bitwidths")
    p.add_argument("--output-json", default="")
    args = p.parse_args()

    # Subprocess worker mode (guarantees clean env vars for EXL3_* C++ flags)
    if args.worker_out:
        logits, targets, vocab_size, peak_gib, corpus_src = collect_logits_single(
            model_dir=args.model_dir,
            cache_quant=args.cache_quant,
            recurrent_fp32=args.recurrent_fp32,
            prefill_tokens=args.prefill_tokens,
            decode_tokens=args.decode_tokens,
            chunk_size=args.chunk_size,
            cache_size=args.cache_size,
            text_file=args.text_file or None,
        )
        torch.save({"logits": logits, "targets": targets, "vocab_size": vocab_size, "corpus": corpus_src}, args.worker_out)
        print(json.dumps({"vocab_size": vocab_size, "peak_vram_gib": round(peak_gib, 3), "corpus": corpus_src}))
        return 0

    script_path = str(Path(__file__).resolve())
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="exl3-qual-") as td:
        ref_pt = os.path.join(td, "ref.pt")
        ref_env = {
            "EXL3_INT8_PREFILL": "0",
            "EXL3_INT8_GEMV": "0",
            "EXL3_FP32_GEMV": "1",
            "EXL3_HGEMM_F16ACC": "0",
            "EXL3_QC_STAGING": "1",
        }
        print(
            f"[quality] running reference: {Path(args.model_dir).name} | fp16 KV | rec=fp32 | "
            f"prefill={args.prefill_tokens} decode={args.decode_tokens}",
            flush=True,
        )
        ref_meta = run_worker_subprocess(
            script_path, args.model_dir, "fp16", True,
            args.prefill_tokens, args.decode_tokens, args.chunk_size, args.cache_size,
            ref_pt, ref_env, args.text_file,
        )
        ref_data = torch.load(ref_pt, weights_only=True)
        ref_logits = ref_data["logits"]
        targets = ref_data["targets"]
        vocab_size = int(ref_data["vocab_size"])
        corpus_src = str(ref_meta.get("corpus", "unknown"))
        print(f"[quality] corpus={corpus_src} vocab={vocab_size}", flush=True)

        jobs: list[tuple[str, str, str, bool, dict[str, str]]] = []
        if args.mode == "kv-ablation":
            base_fast = {
                "EXL3_INT8_PREFILL": "1",
                "EXL3_INT8_GEMV": "2",
                "EXL3_FP32_GEMV": "1",
                "EXL3_HGEMM_F16ACC": "auto",
                "EXL3_QC_STAGING": "1",
            }
            jobs.append(("fp16 KV + rec=fp16 (fast kernels)", args.model_dir, "fp16", False, base_fast))
            for kv in [x.strip() for x in args.kv_variants.split(";") if x.strip()]:
                jobs.append((f"KV={kv} + rec=fp16", args.model_dir, kv, False, base_fast))
            jobs.append(("KV=4,4 + rec=fp32", args.model_dir, "4,4", True, base_fast))
        elif args.mode == "kernel-ablation":
            jobs = [
                ("fp16 KV | INT8_PREFILL=1, INT8_GEMV=0, F16ACC=0", args.model_dir, "fp16", True,
                 {"EXL3_INT8_PREFILL": "1", "EXL3_INT8_GEMV": "0", "EXL3_FP32_GEMV": "1", "EXL3_HGEMM_F16ACC": "0"}),
                ("fp16 KV | INT8_PREFILL=1, INT8_GEMV=2, F16ACC=auto", args.model_dir, "fp16", True,
                 {"EXL3_INT8_PREFILL": "1", "EXL3_INT8_GEMV": "2", "EXL3_FP32_GEMV": "1", "EXL3_HGEMM_F16ACC": "auto"}),
                ("fp16 KV | INT8_PREFILL=1, INT8_GEMV=1, F16ACC=auto", args.model_dir, "fp16", True,
                 {"EXL3_INT8_PREFILL": "1", "EXL3_INT8_GEMV": "1", "EXL3_FP32_GEMV": "1", "EXL3_HGEMM_F16ACC": "auto"}),
                ("fp16 KV | INT8_PREFILL=1, INT8_GEMV=2, FP32_GEMV=0", args.model_dir, "fp16", True,
                 {"EXL3_INT8_PREFILL": "1", "EXL3_INT8_GEMV": "2", "EXL3_FP32_GEMV": "0", "EXL3_HGEMM_F16ACC": "auto"}),
            ]
        elif args.mode == "model-compare":
            if not args.compare_model_dir:
                raise SystemExit("--compare-model-dir is required for --mode model-compare")
            fast_env = {
                "EXL3_INT8_PREFILL": "1",
                "EXL3_INT8_GEMV": "2",
                "EXL3_FP32_GEMV": "1",
                "EXL3_HGEMM_F16ACC": "auto",
                "EXL3_QC_STAGING": "1",
            }
            jobs = [
                (f"{Path(args.model_dir).name} (KV=4,4)", args.model_dir, "4,4", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=fp16)", args.compare_model_dir, "fp16", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=6,6)", args.compare_model_dir, "6,6", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=6,5)", args.compare_model_dir, "6,5", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=5,5)", args.compare_model_dir, "5,5", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=6,4)", args.compare_model_dir, "6,4", False, fast_env),
                (f"{Path(args.compare_model_dir).name} (KV=4,4)", args.compare_model_dir, "4,4", False, fast_env),
            ]

        for idx, (label, mdir, kv, rec32, env_ov) in enumerate(jobs):
            cand_pt = os.path.join(td, f"cand_{idx}.pt")
            print(f"[quality] ({idx + 1}/{len(jobs)}) {label}...", flush=True)
            meta = run_worker_subprocess(
                script_path, mdir, kv, rec32,
                args.prefill_tokens, args.decode_tokens, args.chunk_size, args.cache_size,
                cand_pt, env_ov, args.text_file,
            )
            cdata = torch.load(cand_pt, weights_only=True)
            metrics = compare_logits(cdata["logits"], ref_logits, targets, vocab_size)
            row = {
                "label": label,
                "model": Path(mdir).name,
                "cache_quant": kv,
                "recurrent_dtype": "fp32" if rec32 else "fp16",
                **metrics,
                "peak_vram_gib": meta["peak_vram_gib"],
            }
            results.append(row)
            print(
                f"          KLD={row['kld_mean']:.6f} (p95={row['kld_p95']:.6f}) | "
                f"Top-1={row['top1_pct']:.2f}% | Top-5={row['top5_pct']:.2f}% | "
                f"PPL={row['ppl']:.4f} (dPPL={row['delta_ppl']:+.4f})",
                flush=True,
            )

    print("\n=== Quality Benchmark Summary ===")
    print(f"| Configuration | Mean KLD | P95 KLD | Top-1 | Top-5 | PPL | dPPL |")
    print(f"|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['label']} | {r['kld_mean']:.6f} | {r['kld_p95']:.6f} | "
            f"{r['top1_pct']:.2f}% | {r['top5_pct']:.2f}% | {r['ppl']:.4f} | {r['delta_ppl']:+.4f} |"
        )

    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "reference": {
                        "model": Path(args.model_dir).name,
                        "cache_quant": "fp16",
                        "recurrent_dtype": "fp32",
                        "prefill_tokens": args.prefill_tokens,
                        "decode_tokens": args.decode_tokens,
                        "ref_ppl": results[0]["ref_ppl"] if results else None,
                    },
                    "results": results,
                },
                indent=2,
            )
        )
        print(f"[quality] wrote {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
