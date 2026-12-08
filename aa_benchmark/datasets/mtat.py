"""Loader for MagnaTagATune similarity triplets and clip->mp3 paths.

comparisons_final.csv (tab-separated) holds odd-one-out votes: each clip's
*_numvotes is how often it was judged the most-dissimilar of the three, so the
clip with the most votes is the outlier and the other two are the similar pair.
"""

from __future__ import annotations

import os
from collections import namedtuple

import pandas as pd

MtatTriplet = namedtuple(
    "MtatTriplet", ["similar_a", "similar_b", "outlier", "agreement", "total_votes"]
)


def _read_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


def load_clip_paths(data_dir: str) -> dict[str, str]:
    """Return clip_id -> mp3_path from clip_info_final.csv."""
    df = _read_tsv(os.path.join(data_dir, "clip_info_final.csv"))
    return {str(r["clip_id"]): str(r["mp3_path"]) for _i, r in df.iterrows()}


def load_mtat_triplets(
    data_dir: str, min_votes: int = 3, min_agreement: float = 0.6
) -> list[MtatTriplet]:
    """Return clear-majority odd-one-out triplets (the outlier is well-agreed)."""
    df = _read_tsv(os.path.join(data_dir, "comparisons_final.csv"))
    out: list[MtatTriplet] = []
    for _i, r in df.iterrows():
        clips = [str(r["clip1_id"]), str(r["clip2_id"]), str(r["clip3_id"])]
        votes = [int(r["clip1_numvotes"]), int(r["clip2_numvotes"]), int(r["clip3_numvotes"])]
        total = sum(votes)
        if total < min_votes:
            continue
        outlier_idx = max(range(3), key=lambda i: votes[i])
        agreement = votes[outlier_idx] / total
        if agreement < min_agreement:
            continue
        similar = [clips[i] for i in range(3) if i != outlier_idx]
        out.append(
            MtatTriplet(
                similar_a=similar[0],
                similar_b=similar[1],
                outlier=clips[outlier_idx],
                agreement=float(agreement),
                total_votes=total,
            )
        )
    return out


def triplet_clip_ids(triplets: list[MtatTriplet]) -> list[str]:
    """Return the unique clip ids referenced by the triplets."""
    ids: set[str] = set()
    for t in triplets:
        ids.update((t.similar_a, t.similar_b, t.outlier))
    return sorted(ids)
