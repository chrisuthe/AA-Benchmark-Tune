"""Cross-dataset arousal generalization: train on DEAM, test on PMEmo.

Trains the ridge probe on all of DEAM (pooled CLAP embeddings -> arousal) and
evaluates probe + zero-shot current/arousal_explicit on PMEmo. Rank metrics only
(DEAM 1-9 vs PMEmo [0,1]). Run in the WSL venv:

  python eval_arousal_probe_xval.py --deam-dir ~/aa-data/deam --pmemo-dir ~/aa-data/pmemo \\
      --out out_arousal_xval --workers 4
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np

PRESET_N = 3  # balanced
INDIST_PROBE = 0.785
INDIST_PROMPT = 0.616


def _deam_pooled(deam_dir, cache_path, workers, threads, limit):
    """Load-or-extract DEAM pooled embeddings + arousal. Reuses the probe cache."""
    from aa_benchmark.datasets.deam import load_deam
    from aa_benchmark.probe import cache_key, load_cache, save_cache

    key = cache_key("msclap", PRESET_N, "split=all")
    cached = load_cache(cache_path, key)
    rows = load_deam(deam_dir, split="all")
    if limit:
        rows = rows[:limit]
    if cached is not None and not limit:
        X, clip_ids, arousal = cached
        return X, clip_ids, arousal
    from aa_benchmark.embeddings import extract_paths

    embs = extract_paths([r.audio_path for r in rows], PRESET_N, workers, threads)
    kept = [(r, e) for r, e in zip(rows, embs) if e is not None]
    X = np.stack([e for _, e in kept]).astype(np.float32)
    clip_ids = [r.clip_id for r, _ in kept]
    arousal = np.array([r.arousal for r, _ in kept], dtype=np.float32)
    if not limit:
        save_cache(cache_path, X, clip_ids, arousal, key)
    return X, clip_ids, arousal


def _pmemo_windows(pmemo_dir, cache_path, workers, threads, limit):
    """Load-or-extract PMEmo per-window embeddings + arousal."""
    from aa_benchmark.datasets.pmemo import load_pmemo
    from aa_benchmark.window_cache import (
        extract_windows,
        flatten_windows,
        load_window_cache,
        save_window_cache,
        window_cache_key,
    )

    key = window_cache_key("msclap", PRESET_N, "pmemo")
    cached = load_window_cache(cache_path, key)
    rows = load_pmemo(pmemo_dir)
    if limit:
        rows = rows[:limit]
    if cached is not None and not limit:
        return cached  # (windows_by_clip, clip_ids, arousal)
    per_clip = extract_windows([r.audio_path for r in rows], PRESET_N, workers, threads)
    kept = [(r, w) for r, w in zip(rows, per_clip) if w is not None]
    windows_by_clip = [w for _, w in kept]
    clip_ids = [r.clip_id for r, _ in kept]
    arousal = np.array([r.arousal for r, _ in kept], dtype=np.float32)
    if not limit:
        embs, clip_index = flatten_windows(windows_by_clip)
        save_window_cache(cache_path, embs, clip_index, clip_ids, arousal, key)
    return windows_by_clip, clip_ids, arousal


def run_xval(deam_dir, pmemo_dir, out_dir, workers=4, threads=None, limit=None) -> dict:
    """Train on DEAM, test on PMEmo; return the results dict and write the report."""
    os.makedirs(out_dir, exist_ok=True)
    from aa_benchmark.metrics import pearson, spearman
    from aa_benchmark.parallel import resolve_threads
    from aa_benchmark.probe import fit_full, write_xval_report
    from aa_benchmark.prompt_eval import AROUSAL_CONFIGS, evaluate_configs

    cores = os.cpu_count() or 1
    threads = threads if threads is not None else resolve_threads(workers, cores)

    deam_X, deam_ids, deam_arousal = _deam_pooled(
        deam_dir, os.path.join(out_dir, "deam_emb.npz"), workers, threads, limit
    )
    pmemo_windows, pmemo_ids, pmemo_arousal = _pmemo_windows(
        pmemo_dir, os.path.join(out_dir, "pmemo_windows.npz"), workers, threads, limit
    )
    pmemo_X = np.stack([np.mean(w, axis=0) for w in pmemo_windows]).astype(np.float32)

    pipe, alpha = fit_full(deam_X, deam_ids, deam_arousal)
    probe_pred = pipe.predict(pmemo_X)
    truth = pmemo_arousal.tolist()
    probe_res = {
        "spearman": spearman(probe_pred.tolist(), truth),
        "pearson": pearson(probe_pred.tolist(), truth),
    }

    from music_assistant.providers.sonic_analysis.vendored_clap import CLAP

    text_model = CLAP(version="2023", use_cuda=False, text_enabled=True)
    zs = evaluate_configs(
        text_model, pmemo_windows, pmemo_arousal,
        {"current": AROUSAL_CONFIGS["current"], "arousal_explicit": AROUSAL_CONFIGS["arousal_explicit"]},
    )
    zs_by_name = {r["name"]: r for r in zs}

    results = {
        "n_pmemo": int(len(pmemo_ids)),
        "alpha": alpha,
        "indist_probe": INDIST_PROBE,
        "indist_prompt": INDIST_PROMPT,
        "probe": probe_res,
        "arousal_explicit": {
            "spearman": zs_by_name["arousal_explicit"]["spearman"],
            "pearson": zs_by_name["arousal_explicit"]["pearson"],
        },
        "current": {
            "spearman": zs_by_name["current"]["spearman"],
            "pearson": zs_by_name["current"]["pearson"],
        },
        "gap": float(INDIST_PROBE - probe_res["spearman"]),
    }
    write_xval_report(results, out_dir)
    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Arousal cross-dataset test (DEAM->PMEmo)")
    parser.add_argument("--deam-dir", required=True)
    parser.add_argument("--pmemo-dir", required=True)
    parser.add_argument("--out", default="out_arousal_xval")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    results = run_xval(
        args.deam_dir, args.pmemo_dir, args.out,
        workers=args.workers, threads=args.threads_per_worker, limit=args.limit,
    )
    p, ae, cur = results["probe"], results["arousal_explicit"], results["current"]
    print("\ncontender          spearman  pearson")
    print(f"probe (DEAM head)  {p['spearman']:.3f}    {p['pearson']:.3f}")
    print(f"arousal_explicit   {ae['spearman']:.3f}    {ae['pearson']:.3f}")
    print(f"current            {cur['spearman']:.3f}    {cur['pearson']:.3f}")
    print(f"(in-dist probe {results['indist_probe']:.3f}; gap {results['gap']:.3f}). Report in {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
