"""Loader for the PMEmo dataset (chart-pop chorus excerpts, continuous V/A).

Reads the static per-song valence/arousal annotations (already in [0,1]) and
pairs each musicId with its chorus mp3. Layout: <data_dir>/PMEmo2019/ with
annotations/static_annotations.csv and chorus/<musicId>.mp3.
"""

from __future__ import annotations

import os
from collections import namedtuple

import pandas as pd

PmemoRow = namedtuple("PmemoRow", ["clip_id", "audio_path", "valence", "arousal"])


def _resolve_root(data_dir: str) -> str:
    """Return the PMEmo2019 dir whether data_dir is its parent or itself."""
    nested = os.path.join(data_dir, "PMEmo2019")
    return nested if os.path.isdir(nested) else data_dir


def load_pmemo(data_dir: str) -> list[PmemoRow]:
    """Return PmemoRow entries for songs with both static annotations and audio."""
    root = _resolve_root(data_dir)
    csv_path = os.path.join(root, "annotations", "static_annotations.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"PMEmo static_annotations.csv not found at {csv_path!r}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    audio_dir = os.path.join(root, "chorus")
    rows: list[PmemoRow] = []
    for _i, r in df.iterrows():
        music_id = int(r["musicId"])
        audio_path = os.path.join(audio_dir, f"{music_id}.mp3")
        if not os.path.exists(audio_path):
            continue
        rows.append(
            PmemoRow(
                clip_id=str(music_id),
                audio_path=audio_path,
                valence=float(r["Valence(mean)"]),
                arousal=float(r["Arousal(mean)"]),
            )
        )
    return rows
