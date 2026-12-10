#!/usr/bin/env python3
"""
Resumable Hugging Face weight downloader for Qwen4-35B-A3B EXL3 (16 GB NVIDIA GPUs).
Automatically hardlinks the shared 19.37 GiB ngram_embedding.safetensors across branches
so downloading multiple profiles never downloads or stores the n-gram table twice.
"""

from __future__ import annotations

import argparse
import errno
import os
import shutil
import sys
import time
from pathlib import Path

MODELS = {
    "qwen4-2.65": {
        "repo_id": "turboderp/Qwen4-35B-A3B-exl3",
        "branch": "2.65bpw_h4_ng8",
        "default_dir": "Qwen4-35B-A3B-EXL3-2.65bpw",
        "shared_ngram": True,
        "ignore": ["*.md", "assets/*", "cal_trace*", "qbench*"],
    },
    "qwen4-3.17": {
        "repo_id": "turboderp/Qwen4-35B-A3B-exl3",
        "branch": "3.17bpw_h4_ng8",
        "default_dir": "Qwen4-35B-A3B-EXL3-3.17bpw",
        "shared_ngram": True,
        "ignore": ["*.md", "assets/*", "cal_trace*", "qbench*"],
    },
}

PROFILE_MAP = {
    "speed": ["qwen4-2.65"],
    "headless": ["qwen4-2.65"],
    "512k": ["qwen4-2.65"],
    "quality": ["qwen4-3.17"],
    "all": ["qwen4-2.65", "qwen4-3.17"],
}


def verify_dir(dest: Path) -> None:
    if not (dest / "config.json").is_file():
        raise RuntimeError(f"Missing config.json in {dest}")
    if not list(dest.glob("*.safetensors")):
        raise RuntimeError(f"No .safetensors shards found in {dest}")


def main() -> int:
    p = argparse.ArgumentParser(description="Download Qwen4-35B-A3B EXL3 weights for 16 GB NVIDIA GPUs")
    p.add_argument(
        "targets",
        nargs="+",
        choices=list(MODELS.keys()) + list(PROFILE_MAP.keys()),
        help="Profile(s) or model key(s): speed, headless, 512k, quality, all",
    )
    p.add_argument(
        "--models-root",
        default=os.path.join(os.path.expanduser("~"), "models"),
        help="Root directory for downloaded model folders (default: ~/models)",
    )
    p.add_argument("--verify-only", action="store_true", help="Verify existing files without downloading")
    args = p.parse_args()

    expanded: list[str] = []
    for t in args.targets:
        expanded.extend(PROFILE_MAP.get(t, [t]))
    seen: set[str] = set()
    ordered = [x for x in expanded if not (x in seen or seen.add(x))]

    if not args.verify_only:
        os.environ["HF_HUB_OFFLINE"] = "0"

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError:
        print("[download] ERROR: huggingface_hub not installed. Run ./tools/setup.sh first.", file=sys.stderr)
        return 1

    root = Path(args.models_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    existing_ngram: Path | None = None
    for candidate in root.glob("Qwen4-35B-A3B-EXL3-*/ngram_embedding.safetensors"):
        if candidate.is_file() and candidate.stat().st_size > 15 * 1024**3:
            existing_ngram = candidate
            break

    for key in ordered:
        spec = MODELS[key]
        dest = root / spec["default_dir"]
        dest.mkdir(parents=True, exist_ok=True)
        if not args.verify_only:
            ignore = list(spec["ignore"])
            ng_dst = dest / "ngram_embedding.safetensors"
            if spec["shared_ngram"] and existing_ngram is not None and not ng_dst.exists():
                ignore.append("ngram_embedding.safetensors")
                print(
                    f"[download] {key}: reusing existing ngram_embedding.safetensors from {existing_ngram.parent.name} (saves 19.37 GiB)",
                    flush=True,
                )
            t0 = time.time()
            print(f"[download] {key}: {spec['repo_id']} @ {spec['branch']} -> {dest}", flush=True)
            snapshot_download(
                repo_id=spec["repo_id"],
                revision=spec["branch"],
                local_dir=str(dest),
                ignore_patterns=ignore,
            )
            if spec["shared_ngram"]:
                if existing_ngram is not None and not ng_dst.exists():
                    try:
                        os.link(existing_ngram, ng_dst)
                        print(f"[download] {key}: hardlinked shared ngram_embedding.safetensors", flush=True)
                    except OSError as e:
                        if e.errno == errno.EXDEV:
                            shutil.copy2(existing_ngram, ng_dst)
                            print(f"[download] {key}: copied shared ngram_embedding.safetensors (cross-device)", flush=True)
                        else:
                            raise
                elif existing_ngram is None and ng_dst.is_file() and ng_dst.stat().st_size > 15 * 1024**3:
                    existing_ngram = ng_dst
            print(f"[download] {key}: finished in {time.time() - t0:.1f}s", flush=True)
        verify_dir(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
