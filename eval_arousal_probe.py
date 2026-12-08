"""CLI: measure the arousal linear probe vs the zero-shot baseline on DEAM.

Stage 1 extracts (or loads a cache of) one mean-pooled CLAP embedding per DEAM
clip. Stage 2 runs grouped-CV ridge against the paired zero-shot arousal margin.
Run in the WSL venv, e.g.:

  python eval_arousal_probe.py --data-dir ~/aa-data/deam --out out_arousal_probe \\
      --cache out_arousal_probe/deam_emb.npz --workers 4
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
    parser = argparse.ArgumentParser(description="Arousal linear probe vs zero-shot (DEAM)")
    parser.add_argument("--data-dir", required=True, help="DEAM root")
    parser.add_argument("--out", default="out_arousal_probe")
    parser.add_argument("--cache", default=None, help="embedding cache .npz (default: <out>/deam_emb.npz)")
    parser.add_argument("--preset", default="balanced", choices=list(PRESET_TO_N))
    parser.add_argument("--deam-split", choices=["all", "excerpts", "fullsongs"], default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--download-if-missing", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    cache_path = args.cache or os.path.join(args.out, "deam_emb.npz")
    preset_n = PRESET_TO_N[args.preset]

    if args.download_if_missing:
        from aa_benchmark.datasets.download import ensure_dataset

        ensure_dataset("deam", args.data_dir)

    from aa_benchmark.datasets.deam import load_deam
    from aa_benchmark.probe import cache_key, load_cache, run_cv, save_cache, write_probe_report

    rows = load_deam(args.data_dir, split=args.deam_split)
    print(f"Loaded {len(rows)} DEAM rows")

    key = cache_key("msclap", preset_n, f"split={args.deam_split}")
    cached = load_cache(cache_path, key)

    cores = os.cpu_count() or 1
    workers = args.workers if args.workers is not None else cores

    # Imported after argparse so --help stays fast (these pull in CLAP/torch).
    from aa_benchmark.parallel import resolve_threads, score_paths

    threads = (
        args.threads_per_worker
        if args.threads_per_worker is not None
        else resolve_threads(workers, cores)
    )

    if cached is not None:
        X, clip_ids, arousal = cached
        id_to_row = {r.clip_id: r for r in rows}
        rows = [id_to_row[c] for c in clip_ids]  # realign rows to cache order
        print(f"Loaded {X.shape[0]} cached embeddings from {cache_path}")
    else:
        from aa_benchmark.embeddings import extract_paths

        print(f"Extracting embeddings for {len(rows)} clips ({workers}x{threads})")
        embs = extract_paths([r.audio_path for r in rows], preset_n, workers, threads)
        kept = [(r, e) for r, e in zip(rows, embs) if e is not None]
        rows = [r for r, _ in kept]
        X = np.stack([e for _, e in kept]).astype(np.float32)
        clip_ids = [r.clip_id for r in rows]
        arousal = np.array([r.arousal for r in rows], dtype=np.float32)
        save_cache(cache_path, X, clip_ids, arousal, key)
        print(f"Extracted + cached {X.shape[0]} embeddings to {cache_path}")

    # Paired zero-shot arousal margin on the same clips, via the production path.
    print(f"Scoring zero-shot arousal for {len(rows)} clips ({workers}x{threads})")
    scores = score_paths([r.audio_path for r in rows], preset_n, workers, threads, model="msclap")

    # Keep only clips with both an embedding and a zero-shot score (alignment).
    keep = [i for i, sc in enumerate(scores) if sc is not None]
    if len(keep) != len(rows):
        print(f"Dropping {len(rows) - len(keep)} clips with no zero-shot score")
    X = X[keep]
    arousal = arousal[keep]
    clip_ids = [clip_ids[i] for i in keep]
    zero_shot = np.array([scores[i]["arousal"] for i in keep], dtype=np.float32)

    results = run_cv(X, clip_ids, arousal, zero_shot, n_folds=args.folds)
    write_probe_report(results, args.out)
    p = results["probe"]
    print(
        f"\nProbe Spearman {p['spearman_mean']:.3f} ± {p['spearman_std']:.3f} "
        f"vs zero-shot {results['zero_shot']['spearman_mean']:.3f} "
        f"(baseline ref {results['baseline_ref']:.3f}). Report in {args.out}/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
