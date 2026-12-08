"""Faithful pooled-embedding extraction over the production CLAP path.

Mirrors ClapScorer's per-window inference, but mean-pools the audio embeddings
(get_audio_embeddings_from_tensor) instead of computing prompt similarities.
The windowing and embedding calls are the production ones — nothing here
reimplements the audio math.
"""

from __future__ import annotations

import librosa
import numpy as np

from music_assistant.providers.sonic_analysis import (
    CLAP_WINDOW_COUNTS,
    CLAP_WINDOW_SECONDS,
    compute_clap_target_starts,
)
from music_assistant.providers.sonic_analysis.vendored_clap import CLAP

from aa_benchmark.scoring import ScoringError


def mean_pool(vectors: list[np.ndarray]) -> np.ndarray:
    """Element-wise mean of a non-empty list of equal-length float vectors."""
    if not vectors:
        raise ValueError("mean_pool requires at least one vector")
    return np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32)


class ClapEmbedder:
    """Loads CLAP once and returns mean-pooled audio embeddings per clip."""

    def __init__(self) -> None:
        self._model = CLAP(version="2023", use_cuda=False, text_enabled=False)

    def embed_clip_windows(
        self, audio_path: str, preset_n: int = CLAP_WINDOW_COUNTS["balanced"]
    ) -> list[np.ndarray]:
        """Return the per-window CLAP audio embeddings (pre-pool).

        Raises ScoringError on decode failure or when no window is usable.
        """
        import torch  # noqa: PLC0415

        try:
            audio, sr = librosa.load(audio_path, sr=None, mono=True)
        except Exception as err:  # decode failure
            raise ScoringError(f"decode failed for {audio_path}: {err}") from err
        audio = np.asarray(audio, dtype=np.float32)

        duration_s = len(audio) / float(sr) if sr else 0.0
        starts = compute_clap_target_starts(duration_s, preset_n, sr)
        if not starts:
            raise ScoringError(f"no usable window for {audio_path} ({duration_s:.1f}s)")

        window_samples = CLAP_WINDOW_SECONDS * sr
        vectors: list[np.ndarray] = []
        for start in starts:
            window = audio[start : start + window_samples]
            if len(window) < window_samples:
                window = np.pad(window, (0, window_samples - len(window)))
            audio_embs = self._model.get_audio_embeddings_from_tensor(
                [torch.from_numpy(window)], sr
            )
            vec = audio_embs[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
            vectors.append(vec)
        if not vectors:
            raise ScoringError(f"no windows embedded for {audio_path}")
        return vectors

    def embed_clip(
        self, audio_path: str, preset_n: int = CLAP_WINDOW_COUNTS["balanced"]
    ) -> np.ndarray:
        """Return the clip's mean-pooled CLAP audio embedding."""
        return mean_pool(self.embed_clip_windows(audio_path, preset_n))


import logging
import multiprocessing as mp
import os

_EMBEDDER: "ClapEmbedder | None" = None


def _init_embed_worker(threads_per_worker: int) -> None:
    """Pool initializer: cap threads, then build the per-process embedder once."""
    global _EMBEDDER
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    import torch  # noqa: PLC0415

    torch.set_num_threads(threads_per_worker)
    _EMBEDDER = ClapEmbedder()


def _embed_one(task: "tuple[int, str, int]") -> "tuple[int, np.ndarray | None]":
    idx, path, preset_n = task
    assert _EMBEDDER is not None
    try:
        return idx, _EMBEDDER.embed_clip(path, preset_n)
    except Exception as exc:  # noqa: BLE001 — count and continue
        logging.warning("Skipped %s: %s", path, exc)
        return idx, None


def extract_paths(
    paths: list[str], preset_n: int, workers: int, threads_per_worker: int
) -> list[np.ndarray | None]:
    """Return per-path mean-pooled embedding | None, aligned to `paths`."""
    results: list[np.ndarray | None] = [None] * len(paths)
    if workers <= 1:
        embedder = ClapEmbedder()
        for i, p in enumerate(paths):
            try:
                results[i] = embedder.embed_clip(p, preset_n)
            except Exception as exc:  # noqa: BLE001
                logging.warning("Skipped %s: %s", p, exc)
                results[i] = None
        return results
    tasks = [(i, p, preset_n) for i, p in enumerate(paths)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=workers, initializer=_init_embed_worker, initargs=(threads_per_worker,)
    ) as pool:
        for idx, vec in pool.imap_unordered(_embed_one, tasks, chunksize=8):
            results[idx] = vec
    return results
