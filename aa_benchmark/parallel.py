"""Multi-process scoring across CPU cores; each worker holds one ClapScorer.

Faithfulness: a worker runs the identical ClapScorer.score_clip as the
sequential path — parallelism only changes which core scores a clip.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os

from aa_benchmark.scoring import ClapScorer
from aa_benchmark.scoring_clap_laion import ClapLaionScorer

_SCORER: ClapScorer | ClapLaionScorer | None = None

_SCORERS = {"msclap": ClapScorer, "clap-laion": ClapLaionScorer}


def build_scorer(model: str) -> type:
    """Return the scorer CLASS for a model name. Raises ValueError on unknown."""
    if model not in _SCORERS:
        raise ValueError(f"unknown model {model!r}; choices: {sorted(_SCORERS)}")
    return _SCORERS[model]


def resolve_threads(workers: int, cores: int) -> int:
    """Per-worker torch thread count so workers * threads stays near `cores`."""
    return max(1, cores // max(1, workers))


def _init_worker(threads_per_worker: int, model: str) -> None:
    """Pool initializer: cap threads, then build the per-process scorer once."""
    global _SCORER
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    import torch  # noqa: PLC0415

    torch.set_num_threads(threads_per_worker)
    _SCORER = build_scorer(model)()


def _score_one(task: tuple[int, str, int]) -> tuple[int, dict | None]:
    idx, path, preset_n = task
    assert _SCORER is not None
    try:
        return idx, _SCORER.score_clip(path, preset_n)
    except Exception as exc:  # noqa: BLE001 — count and continue
        logging.warning("Skipped %s: %s", path, exc)
        return idx, None


def score_paths(
    paths: list[str], preset_n: int, workers: int, threads_per_worker: int, model: str = "msclap"
) -> list[dict | None]:
    """Return per-path {scalar: float} | None, aligned to `paths`."""
    results: list[dict | None] = [None] * len(paths)
    if workers <= 1:
        scorer = build_scorer(model)()
        for i, p in enumerate(paths):
            try:
                results[i] = scorer.score_clip(p, preset_n)
            except Exception as exc:  # noqa: BLE001
                logging.warning("Skipped %s: %s", p, exc)
                results[i] = None
        return results
    tasks = [(i, p, preset_n) for i, p in enumerate(paths)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=workers, initializer=_init_worker, initargs=(threads_per_worker, model)
    ) as pool:
        for idx, sc in pool.imap_unordered(_score_one, tasks, chunksize=8):
            results[idx] = sc
    return results
