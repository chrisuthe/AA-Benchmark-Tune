"""CLI: build + cache production similarity vectors for the MTAT triplet clips.

Run in the WSL venv (MTAT downloaded at ~/aa-data/mtat):
  python eval_build_mtat_vectors.py --data-dir ~/aa-data/mtat --out out_mtat
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

import numpy as np

ANALYSIS_VERSION_KEY = "mtat-vectors-v1"


async def _build(data_dir: str, cache_path: str):
    from music_assistant.providers.sonic_similarity.vectors import assemble_vector

    from aa_benchmark.analysis_driver import analyze_clip, build_mock_mass, make_providers
    from aa_benchmark.datasets.mtat import load_clip_paths, load_mtat_triplets, triplet_clip_ids
    from aa_benchmark.mtat_vectors import load_vectors, merge_analysis, save_vectors

    cached = load_vectors(cache_path, ANALYSIS_VERSION_KEY)
    if cached is not None:
        print(f"Loaded {len(cached[0])} cached MTAT vectors from {cache_path}")
        return cached

    paths = load_clip_paths(data_dir)
    triplets = load_mtat_triplets(data_dir)
    clip_ids = triplet_clip_ids(triplets)
    print(f"{len(triplets)} triplets, {len(clip_ids)} unique clips to analyze")

    mass = build_mock_mass()
    providers = await make_providers(mass)

    kept_ids: list[str] = []
    vectors: list[list[float]] = []
    for i, clip_id in enumerate(clip_ids, 1):
        rel = paths.get(clip_id)
        if rel is None:
            continue
        audio_path = os.path.join(data_dir, "audio", rel)
        if not os.path.exists(audio_path):
            continue
        try:
            results = await analyze_clip(providers, mass, clip_id, audio_path)
            vec = assemble_vector(merge_analysis(results))
        except Exception as err:  # noqa: BLE001 — skip + log unanalyzable clips
            logging.warning("Skipped %s: %s", clip_id, err)
            vec = None
        if vec is not None:
            kept_ids.append(clip_id)
            vectors.append(vec)
        if i % 50 == 0:
            print(f"  {i}/{len(clip_ids)} ({len(kept_ids)} vectors)")

    arr = np.asarray(vectors, dtype=np.float32)
    save_vectors(cache_path, kept_ids, arr, ANALYSIS_VERSION_KEY)
    print(f"Cached {len(kept_ids)} MTAT vectors to {cache_path}")
    return kept_ids, arr


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Build cached MTAT similarity vectors")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="out_mtat")
    parser.add_argument("--download-if-missing", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    if args.download_if_missing:
        from aa_benchmark.datasets.download import ensure_dataset

        ensure_dataset("mtat", args.data_dir)

    cache_path = os.path.join(args.out, "mtat_vectors.npz")
    clip_ids, _vectors = asyncio.run(_build(args.data_dir, cache_path))
    print(f"\nDone: {len(clip_ids)} MTAT vectors in {cache_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
