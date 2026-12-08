"""Per-window CLAP embedding cache for the arousal prompt-ensemble experiment.

Stores every clip's per-window audio embeddings flat (M, D) with a clip_index,
so any prompt config can be scored against the cache without re-running CLAP.
Pickle-free: ids/key are native unicode arrays and np.load runs without
allow_pickle, so a cache file cannot execute code on load.
"""

from __future__ import annotations

import os

import numpy as np


def window_cache_key(model: str, preset_n: int, provenance: str) -> str:
    """Identify the extraction settings a window cache was built under."""
    return f"{model}|preset={preset_n}|{provenance}"


def flatten_windows(windows_by_clip: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concat per-clip (W_i, D) blocks into embs (M, D) and clip_index (M,)."""
    embs = np.concatenate(
        [np.asarray(w, dtype=np.float32) for w in windows_by_clip], axis=0
    )
    clip_index = np.concatenate(
        [np.full(len(w), i, dtype=np.int64) for i, w in enumerate(windows_by_clip)]
    )
    return embs, clip_index


def save_window_cache(
    path: str,
    embs: np.ndarray,
    clip_index: np.ndarray,
    clip_ids: list[str],
    arousal: np.ndarray,
    key: str,
) -> None:
    """Persist the flat window matrix, its clip_index, ids, arousal, and key."""
    np.savez(
        path,
        embs=np.asarray(embs, dtype=np.float32),
        clip_index=np.asarray(clip_index, dtype=np.int64),
        clip_ids=np.asarray(clip_ids),  # native unicode array, pickle-free
        arousal=np.asarray(arousal, dtype=np.float32),
        key=np.asarray(key),
    )


def load_window_cache(
    path: str, key: str
) -> tuple[list[np.ndarray], list[str], np.ndarray] | None:
    """Load + regroup per clip iff the file exists and the key matches; else None."""
    if not os.path.exists(path):
        return None
    data = np.load(path)  # allow_pickle defaults to False
    if str(data["key"]) != key:
        return None
    embs = data["embs"].astype(np.float32)
    clip_index = data["clip_index"].astype(np.int64)
    clip_ids = [str(c) for c in data["clip_ids"].tolist()]
    arousal = data["arousal"].astype(np.float32)
    windows_by_clip = [embs[clip_index == i] for i in range(len(clip_ids))]
    return windows_by_clip, clip_ids, arousal


import logging
import multiprocessing as mp

import aa_benchmark.embeddings as _embeddings

_WIN_EMBEDDER = None


def _stack_or_none(windows: "list[np.ndarray] | None") -> "np.ndarray | None":
    return None if windows is None else np.stack(windows, axis=0).astype(np.float32)


def _init_win_worker(threads_per_worker: int) -> None:
    global _WIN_EMBEDDER
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    import torch  # noqa: PLC0415

    torch.set_num_threads(threads_per_worker)
    _WIN_EMBEDDER = _embeddings.ClapEmbedder()


def _extract_one(task: "tuple[int, str, int]") -> "tuple[int, np.ndarray | None]":
    idx, path, preset_n = task
    assert _WIN_EMBEDDER is not None
    try:
        return idx, _stack_or_none(_WIN_EMBEDDER.embed_clip_windows(path, preset_n))
    except Exception as exc:  # noqa: BLE001 — count and continue
        logging.warning("Skipped %s: %s", path, exc)
        return idx, None


def extract_windows(
    paths: list[str], preset_n: int, workers: int, threads_per_worker: int
) -> list[np.ndarray | None]:
    """Return per-path (W, D) window-embedding arrays | None, aligned to `paths`."""
    results: list[np.ndarray | None] = [None] * len(paths)
    if workers <= 1:
        embedder = _embeddings.ClapEmbedder()
        for i, p in enumerate(paths):
            try:
                results[i] = _stack_or_none(embedder.embed_clip_windows(p, preset_n))
            except Exception as exc:  # noqa: BLE001
                logging.warning("Skipped %s: %s", p, exc)
                results[i] = None
        return results
    tasks = [(i, p, preset_n) for i, p in enumerate(paths)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=workers, initializer=_init_win_worker, initargs=(threads_per_worker,)
    ) as pool:
        for idx, arr in pool.imap_unordered(_extract_one, tasks, chunksize=8):
            results[idx] = arr
    return results
