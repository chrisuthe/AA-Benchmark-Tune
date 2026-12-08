"""Arousal linear probe: embedding cache, grouped-CV ridge training, evaluation."""

from __future__ import annotations

import os

import numpy as np


def cache_key(model: str, preset_n: int, prompt_provenance: str) -> str:
    """Identify the extraction settings a cache was built under."""
    return f"{model}|preset={preset_n}|{prompt_provenance}"


def save_cache(
    path: str, X: np.ndarray, clip_ids: list[str], arousal: np.ndarray, key: str
) -> None:
    """Persist the embedding matrix, aligned clip ids, arousal, and the cache key.

    clip_ids/key are stored as native numpy unicode arrays (not object arrays),
    so the cache loads without allow_pickle — no pickle deserialization.
    """
    np.savez(
        path,
        X=np.asarray(X, dtype=np.float32),
        clip_ids=np.asarray(clip_ids),  # -> '<U' unicode array, pickle-free
        arousal=np.asarray(arousal, dtype=np.float32),
        key=np.asarray(key),
    )


def load_cache(path: str, key: str) -> tuple[np.ndarray, list[str], np.ndarray] | None:
    """Load a cache iff it exists and its stored key matches; else None.

    Loads without allow_pickle (all stored arrays are plain float/unicode), so a
    cache file cannot execute code on load.
    """
    if not os.path.exists(path):
        return None
    data = np.load(path)  # allow_pickle defaults to False
    if str(data["key"]) != key:
        return None
    X = data["X"].astype(np.float32)
    clip_ids = [str(c) for c in data["clip_ids"].tolist()]
    arousal = data["arousal"].astype(np.float32)
    return X, clip_ids, arousal


from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aa_benchmark import metrics


def group_kfold_splits(
    groups: list[str], n_folds: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) per fold via GroupKFold; no group spans both sides."""
    g = np.asarray(groups)
    x_dummy = np.zeros((len(groups), 1))
    gkf = GroupKFold(n_splits=n_folds)
    return [
        (np.asarray(tr), np.asarray(te)) for tr, te in gkf.split(x_dummy, groups=g)
    ]


def _make_pipe(alpha: float) -> Pipeline:
    return Pipeline(
        [("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))]
    )


def _select_alpha(
    X_tr: np.ndarray, y_tr: np.ndarray, g_tr: list[str], alphas: tuple[float, ...]
) -> float:
    """Pick alpha by inner grouped CV R^2 on the training fold only."""
    n_groups = len(set(g_tr))
    if n_groups < 3:  # too few groups to inner-split; use a sane default
        return 1.0
    inner = GroupKFold(n_splits=min(3, n_groups))
    best_alpha, best_score = alphas[0], -np.inf
    for a in alphas:
        score = cross_val_score(
            _make_pipe(a), X_tr, y_tr, groups=g_tr, cv=inner, scoring="r2"
        ).mean()
        if score > best_score:
            best_alpha, best_score = a, score
    return best_alpha


def _agg(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std())


def run_cv(
    X: np.ndarray,
    groups: list[str],
    y: np.ndarray,
    zero_shot: np.ndarray,
    *,
    n_folds: int = 5,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> dict:
    """Grouped-CV ridge probe vs the paired zero-shot arousal baseline.

    Returns per-fold and aggregate (mean, std across folds) Spearman/Pearson/R2
    for both the probe (out-of-fold predictions) and the zero-shot margin
    evaluated on the same held-out clips, plus overall metrics over all clips.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    zero_shot = np.asarray(zero_shot, dtype=np.float32)
    g = np.asarray(groups)

    oof = np.full(len(y), np.nan, dtype=np.float64)
    per_fold: list[dict] = []
    for fold, (tr, te) in enumerate(group_kfold_splits(list(groups), n_folds)):
        alpha = _select_alpha(X[tr], y[tr], list(g[tr]), alphas)
        pipe = _make_pipe(alpha).fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        oof[te] = pred
        per_fold.append(
            {
                "fold": fold,
                "alpha": float(alpha),
                "n_test": int(len(te)),
                "probe_spearman": metrics.spearman(pred.tolist(), y[te].tolist()),
                "probe_pearson": metrics.pearson(pred.tolist(), y[te].tolist()),
                "probe_r2": metrics.r2(pred.tolist(), y[te].tolist()),
                "zero_shot_spearman": metrics.spearman(zero_shot[te].tolist(), y[te].tolist()),
                "zero_shot_pearson": metrics.pearson(zero_shot[te].tolist(), y[te].tolist()),
                "zero_shot_r2": metrics.r2(zero_shot[te].tolist(), y[te].tolist()),
            }
        )

    def block(prefix: str, overall_pred: np.ndarray) -> dict:
        sp_m, sp_s = _agg([f[f"{prefix}_spearman"] for f in per_fold])
        pe_m, pe_s = _agg([f[f"{prefix}_pearson"] for f in per_fold])
        r2_m, r2_s = _agg([f[f"{prefix}_r2"] for f in per_fold])
        return {
            "spearman_mean": sp_m, "spearman_std": sp_s,
            "pearson_mean": pe_m, "pearson_std": pe_s,
            "r2_mean": r2_m, "r2_std": r2_s,
            "overall_spearman": metrics.spearman(overall_pred.tolist(), y.tolist()),
            "overall_pearson": metrics.pearson(overall_pred.tolist(), y.tolist()),
            "overall_r2": metrics.r2(overall_pred.tolist(), y.tolist()),
        }

    return {
        "n": int(len(y)),
        "d": int(X.shape[1]),
        "n_folds": n_folds,
        "baseline_ref": 0.546,
        "probe": block("probe", oof),
        "zero_shot": block("zero_shot", zero_shot),
        "per_fold": per_fold,
    }


import json


def write_probe_report(results: dict, out_dir: str) -> None:
    """Write results.json and a short human-readable summary.md to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    p, z = results["probe"], results["zero_shot"]
    lines = [
        "# Arousal Linear Probe — DEAM (in-distribution)",
        "",
        f"Clips: {results['n']}  |  embedding dim: {results['d']}  |  folds: {results['n_folds']}",
        "",
        "| metric | probe | zero-shot |",
        "|---|---|---|",
        f"| Spearman (mean±std) | {p['spearman_mean']:.3f} ± {p['spearman_std']:.3f} "
        f"| {z['spearman_mean']:.3f} ± {z['spearman_std']:.3f} |",
        f"| Pearson  (mean±std) | {p['pearson_mean']:.3f} ± {p['pearson_std']:.3f} "
        f"| {z['pearson_mean']:.3f} ± {z['pearson_std']:.3f} |",
        f"| R² (probe on-scale)  | {p['r2_mean']:.3f} ± {p['r2_std']:.3f} "
        f"| {z['r2_mean']:.3f} ± {z['r2_std']:.3f} (scale-dependent) |",
        "",
        f"Headline: probe Spearman **{p['spearman_mean']:.3f}** vs zero-shot baseline "
        f"**{results['baseline_ref']:.3f}**.",
        "",
        "Caveat: this is an **in-distribution** DEAM estimate (western pop/rock). "
        "It does not establish real-library generalization; a cross-dataset test is "
        "the next decision.",
        "",
    ]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))


def fit_full(
    X: np.ndarray,
    groups: list[str],
    y: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
) -> tuple["Pipeline", float]:
    """Select alpha by grouped CV over all data, fit on all data, return (pipe, alpha).

    Alpha grid floor raised to 1.0 (vs run_cv) for numerical stability and
    better cross-dataset transfer.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    alpha = _select_alpha(X, y, list(groups), alphas)
    pipe = _make_pipe(alpha).fit(X, y)
    return pipe, float(alpha)


def write_xval_report(results: dict, out_dir: str) -> None:
    """Write results.json and a summary.md for the DEAM->PMEmo cross-dataset test."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    p, ae, cur = results["probe"], results["arousal_explicit"], results["current"]
    lines = [
        "# Arousal Cross-Dataset Generalization — DEAM-trained, tested on PMEmo",
        "",
        f"PMEmo clips: {results['n_pmemo']}",
        "",
        "| contender | Spearman | Pearson |",
        "|---|---|---|",
        f"| probe (DEAM-trained head) | {p['spearman']:.3f} | {p['pearson']:.3f} |",
        f"| arousal_explicit (best prompt) | {ae['spearman']:.3f} | {ae['pearson']:.3f} |",
        f"| current (production prompt) | {cur['spearman']:.3f} | {cur['pearson']:.3f} |",
        "",
        f"DEAM in-distribution reference: probe **{results['indist_probe']:.3f}**, "
        f"arousal_explicit {results['indist_prompt']:.3f}.",
        "",
        f"Generalization gap (in-distribution probe − probe-on-PMEmo): "
        f"**{results['gap']:.3f}**.",
        "",
        "Reads: does the head still beat the prompts on PMEmo (transfer)? Does "
        "arousal_explicit still beat current on a distribution it was never selected "
        "against (real win vs DEAM-overfit)?",
        "",
    ]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
