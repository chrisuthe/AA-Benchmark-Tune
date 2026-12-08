"""Orchestrate MTAT clip analysis into cached production similarity vectors."""

from __future__ import annotations

import os

import numpy as np
from music_assistant.models.audio_analysis import AudioAnalysisData


def merge_analysis(results: dict[str, object | None]) -> AudioAnalysisData:
    """Merge providers so sonic_analysis wins conflicts (priority sonic_analysis,smart_fades).

    update() is latest-write-wins on non-None fields, so apply smart_fades first
    and sonic_analysis last.
    """
    merged = AudioAnalysisData()
    sf = results.get("smart_fades")
    sa = results.get("sonic_analysis")
    if sf is not None:
        merged.update(sf)
    if sa is not None:
        merged.update(sa)
    return merged


def save_vectors(path: str, clip_ids: list[str], vectors: np.ndarray, key: str) -> None:
    """Persist clip ids + (N,18) vectors + cache key, pickle-free."""
    np.savez(
        path,
        clip_ids=np.asarray(clip_ids),  # native unicode array
        vectors=np.asarray(vectors, dtype=np.float32),
        key=np.asarray(key),
    )


def load_vectors(path: str, key: str) -> tuple[list[str], np.ndarray] | None:
    """Load iff present and key matches; else None (no allow_pickle)."""
    if not os.path.exists(path):
        return None
    data = np.load(path)
    if str(data["key"]) != key:
        return None
    clip_ids = [str(c) for c in data["clip_ids"].tolist()]
    return clip_ids, data["vectors"].astype(np.float32)
