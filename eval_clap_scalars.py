"""CLI: score a dataset through the production CLAP path and report metrics."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from aa_benchmark.datasets.deam import load_deam
from aa_benchmark.datasets.jamendo import load_jamendo
from aa_benchmark.report import build_metrics, write_report

PRESET_TO_N = {"fast": 1, "balanced": 3, "thorough": 8}
DEAM_SCALARS = ("valence", "arousal")
BINARY_SCALARS = ("danceability", "instrumentalness", "acousticness")


def pair_scores(rows, dataset: str, scores: list[dict | None]):
    """Pair precomputed per-row scores (None = skipped) with labels for build_metrics.

    Returns (paired, skipped). DEAM rows yield continuous valence/arousal pairs;
    Jamendo rows yield binary pairs for whichever scalars the track is eligible for.
    """
    if dataset in ("deam", "pmemo"):
        paired: dict[str, dict] = {s: {"pred": [], "truth": []} for s in DEAM_SCALARS}
    else:
        paired = {s: {"pred": [], "label": []} for s in BINARY_SCALARS}
    skipped = 0
    for row, sc in zip(rows, scores):
        if sc is None:
            skipped += 1
            continue
        if dataset in ("deam", "pmemo"):
            for scalar in DEAM_SCALARS:
                paired[scalar]["pred"].append(sc[scalar])
                paired[scalar]["truth"].append(getattr(row, scalar))
        else:  # jamendo
            for scalar in BINARY_SCALARS:
                label = row.labels.get(scalar)
                if label is None:
                    continue
                paired[scalar]["pred"].append(sc[scalar])
                paired[scalar]["label"].append(label)
    return paired, skipped


def pair_dataset(rows, dataset: str, scorer, limit: int | None = None, preset_n: int = 3):
    """Score each row sequentially via `scorer`, then pair. Retained for tests/back-compat."""
    used = rows if limit is None else rows[:limit]
    scores: list[dict | None] = []
    for row in used:
        try:
            scores.append(scorer.score_clip(row.audio_path, preset_n))
        except Exception as exc:  # noqa: BLE001 — count and continue; log for post-run triage
            logging.warning("Skipped %s: %s", row.audio_path, exc)
            scores.append(None)
    return pair_scores(used, dataset, scores)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="CLAP scalar eval harness")
    parser.add_argument("--dataset", required=True, choices=["deam", "jamendo", "pmemo"])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="out")
    parser.add_argument("--preset", default="balanced", choices=list(PRESET_TO_N))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tsv", default=None, help="Jamendo master autotagging.tsv path")
    parser.add_argument(
        "--deam-split",
        choices=["all", "excerpts", "fullsongs"],
        default="all",
        help="DEAM subset: all (default, 1802 clips), excerpts (1744 45-second clips), fullsongs (58 full-length songs)",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="download the dataset into --data-dir if not already present",
    )
    parser.add_argument("--workers", type=int, default=None, help="parallel worker processes (default: CPU count)")
    parser.add_argument("--threads-per-worker", type=int, default=None, help="torch threads per worker (default: cores // workers)")
    parser.add_argument(
        "--model",
        choices=["msclap", "clap-laion"],
        default="msclap",
        help="scoring backbone: msclap (production CLAP, calibrated) or clap-laion (laion/larger-clap-music, cosine-margin)",
    )
    args = parser.parse_args(argv)

    if args.download_if_missing:
        from aa_benchmark.datasets.download import ensure_dataset  # lazy: avoids deps for --help

        ensure_dataset(args.dataset, args.data_dir)

    if args.dataset == "deam":
        rows = load_deam(args.data_dir, split=args.deam_split)
    elif args.dataset == "pmemo":
        from aa_benchmark.datasets.pmemo import load_pmemo  # lazy, like the others

        rows = load_pmemo(args.data_dir)
    else:
        tsv = args.tsv or os.path.join(
            args.data_dir, "mtg-jamendo-dataset", "data", "autotagging.tsv"
        )
        rows = load_jamendo(os.path.join(args.data_dir, "audio"), tsv)
    print(f"Loaded {len(rows)} {args.dataset} rows")

    from aa_benchmark.parallel import resolve_threads, score_paths  # lazy: avoids loading CLAP for --help

    used = rows if args.limit is None else rows[: args.limit]
    cores = os.cpu_count() or 1
    workers = args.workers if args.workers is not None else cores
    threads = (
        args.threads_per_worker
        if args.threads_per_worker is not None
        else resolve_threads(workers, cores)
    )
    print(f"Scoring {len(used)} clips with {workers} worker(s) x {threads} thread(s)")
    scores = score_paths(
        [r.audio_path for r in used],
        PRESET_TO_N[args.preset],
        workers,
        threads,
        model=args.model,
    )
    paired, skipped = pair_scores(used, args.dataset, scores)
    metrics = build_metrics(paired)
    write_report(metrics, paired, args.out)
    print(f"\nSkipped {skipped} clips (decode/window failures). Report in {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
