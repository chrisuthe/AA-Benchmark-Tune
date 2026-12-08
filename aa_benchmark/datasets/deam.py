"""Loader for the DEAM (MediaEval Emotion in Music) dataset.

Reads the static per-song averaged valence/arousal annotations and pairs each
song id with its MEMD_audio mp3. Column names in the real CSVs carry leading
spaces (e.g. ' valence_mean'); we strip them.
"""

from __future__ import annotations

import glob
import os
from collections import namedtuple

import pandas as pd

DeamRow = namedtuple("DeamRow", ["clip_id", "audio_path", "valence", "arousal"])


def load_deam(data_dir: str, split: str = "all") -> list[DeamRow]:
    """Return DeamRow entries for songs that have both annotations and audio.

    :param data_dir: DEAM root containing ``annotations/`` and ``MEMD_audio/``.
    :param split: Which subset to return.  ``"all"`` keeps every row (default).
        ``"excerpts"`` keeps only song_id <= 2000 (the 1744 forty-five-second clips).
        ``"fullsongs"`` keeps only song_id >= 2001 (the 58 full-length songs).
    """
    _VALID_SPLITS = {"all", "excerpts", "fullsongs"}
    if split not in _VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(_VALID_SPLITS)}")

    ann_dir = os.path.join(data_dir, "annotations")
    csv_paths = glob.glob(
        os.path.join(ann_dir, "**", "static_annotations_averaged_songs_*.csv"),
        recursive=True,
    )
    if not csv_paths:
        # Fixture / flat layout fallback.
        csv_paths = glob.glob(os.path.join(ann_dir, "**", "*.csv"), recursive=True)
    if not csv_paths:
        raise FileNotFoundError(
            f"No DEAM annotation CSVs under {ann_dir!r}; check the download."
        )

    audio_dir = os.path.join(data_dir, "MEMD_audio")
    rows: list[DeamRow] = []
    for csv_path in sorted(csv_paths):
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        for _i, r in df.iterrows():
            song_id = int(r["song_id"])
            if split == "excerpts" and song_id > 2000:
                continue
            if split == "fullsongs" and song_id < 2001:
                continue
            clip_id = str(song_id)
            audio_path = os.path.join(audio_dir, f"{clip_id}.mp3")
            if not os.path.exists(audio_path):
                continue
            rows.append(
                DeamRow(
                    clip_id=clip_id,
                    audio_path=audio_path,
                    valence=float(r["valence_mean"]),
                    arousal=float(r["arousal_mean"]),
                )
            )
    return rows
