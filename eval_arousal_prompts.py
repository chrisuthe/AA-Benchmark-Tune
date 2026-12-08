"""CLI: measure arousal prompt configs vs the baseline/probe-ceiling on DEAM.

Stage 1 extracts (or loads a cache of) per-window CLAP embeddings for each DEAM
clip. Stage 2 scores every prompt config against the cache via the production
similarity path. Run in the WSL venv, e.g.:

  python eval_arousal_prompts.py --data-dir ~/aa-data/deam --out out_arousal_prompts --workers 4
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np

PRESET_TO_N = {"fast": 1, "balanced": 3, "thorough": 8}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Arousal prompt-config eval on DEAM")
    parser.add_argument("--data-dir", required=True, help="DEAM root")
    parser.add_argument("--out", default="out_arousal_prompts")
    parser.add_argument("--cache", default=None, help="window cache .npz (default: <out>/deam_windows.npz)")
    parser.add_argument("--preset", default="balanced", choices=list(PRESET_TO_N))
    parser.add_argument("--deam-split", choices=["all", "excerpts", "fullsongs"], default="all")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--download-if-missing", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    cache_path = args.cache or os.path.join(args.out, "deam_windows.npz")
    preset_n = PRESET_TO_N[args.preset]

    if args.download_if_missing:
        from aa_benchmark.datasets.download import ensure_dataset

        ensure_dataset("deam", args.data_dir)

    from aa_benchmark.datasets.deam import load_deam
    from aa_benchmark.prompt_eval import AROUSAL_CONFIGS, evaluate_configs, write_prompt_report
    from aa_benchmark.window_cache import (
        flatten_windows,
        load_window_cache,
        save_window_cache,
        window_cache_key,
    )

    rows = load_deam(args.data_dir, split=args.deam_split)
    print(f"Loaded {len(rows)} DEAM rows")

    key = window_cache_key("msclap", preset_n, f"split={args.deam_split}")
    cached = load_window_cache(cache_path, key)
    if cached is not None:
        windows_by_clip, clip_ids, arousal = cached
        print(f"Loaded cached windows for {len(clip_ids)} clips from {cache_path}")
    else:
        from aa_benchmark.parallel import resolve_threads
        from aa_benchmark.window_cache import extract_windows

        cores = os.cpu_count() or 1
        workers = args.workers if args.workers is not None else cores
        threads = (
            args.threads_per_worker
            if args.threads_per_worker is not None
            else resolve_threads(workers, cores)
        )
        print(f"Extracting windows for {len(rows)} clips ({workers}x{threads})")
        per_clip = extract_windows([r.audio_path for r in rows], preset_n, workers, threads)
        kept = [(r, w) for r, w in zip(rows, per_clip) if w is not None]
        windows_by_clip = [w for _, w in kept]
        clip_ids = [r.clip_id for r, _ in kept]
        arousal = np.array([r.arousal for r, _ in kept], dtype=np.float32)
        embs, clip_index = flatten_windows(windows_by_clip)
        save_window_cache(cache_path, embs, clip_index, clip_ids, arousal, key)
        print(f"Extracted + cached windows for {len(clip_ids)} clips to {cache_path}")

    from music_assistant.providers.sonic_analysis.vendored_clap import CLAP

    text_model = CLAP(version="2023", use_cuda=False, text_enabled=True)
    results = evaluate_configs(text_model, windows_by_clip, arousal, AROUSAL_CONFIGS)
    write_prompt_report(results, args.out)

    print("\nconfig            spearman  pearson")
    for r in results:
        print(f"{r['name']:<17} {r['spearman']:.3f}    {r['pearson']:.3f}")
    print(f"(baseline ≈0.544 via `current`; probe ceiling 0.785). Report in {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
