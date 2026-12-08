"""Assemble per-scalar metrics and write JSON + console table + diagnostic PNGs."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

from aa_benchmark import metrics as M  # noqa: E402

SCALAR_KIND: dict[str, str] = {
    "valence": "continuous",
    "arousal": "continuous",
    "danceability": "binary",
    "instrumentalness": "binary",
    "acousticness": "binary",
}


def build_metrics(paired: dict[str, dict]) -> dict:
    """Compute per-scalar metrics from paired prediction/truth arrays."""
    out: dict[str, dict] = {}
    for scalar, kind in SCALAR_KIND.items():
        if scalar not in paired:
            continue
        data = paired[scalar]
        pred = data["pred"]
        if kind == "continuous":
            truth = data["truth"]
            if not pred:
                out[scalar] = {"kind": kind, "n": 0, "note": "no coverage"}
                continue
            out[scalar] = {
                "kind": kind,
                "n": len(pred),
                "spearman": M.spearman(pred, truth),
                "pearson": M.pearson(pred, truth),
                "mae": M.mae(pred, truth),
                "mae_note": "cross-scale (0-1 prediction vs dataset truth scale); not interpretable as absolute error — use spearman",
            }
        else:
            label = data["label"]
            if not pred:
                out[scalar] = {"kind": kind, "n": 0, "note": "no coverage"}
                continue
            out[scalar] = {
                "kind": kind,
                "n": len(pred),
                "positive_rate": float(sum(label) / len(label)),
                "auc": M.auc(pred, label),
                "pr_auc": M.pr_auc(pred, label),
                "accuracy": M.accuracy(pred, label),
            }
    return out


def _print_table(metrics: dict) -> None:
    print(f"\n{'scalar':<18}{'kind':<12}{'n':>6}  metrics")
    print("-" * 60)
    for scalar, m in metrics.items():
        if m["n"] == 0:
            print(f"{scalar:<18}{m['kind']:<12}{0:>6}  (no coverage)")
        elif m["kind"] == "continuous":
            print(f"{scalar:<18}{m['kind']:<12}{m['n']:>6}  spearman={m['spearman']:.3f} pearson={m['pearson']:.3f} mae={m['mae']:.3f}")
        else:
            print(f"{scalar:<18}{m['kind']:<12}{m['n']:>6}  auc={m['auc']:.3f} pr_auc={m['pr_auc']:.3f} (base={m['positive_rate']:.3f}) acc={m['accuracy']:.3f}")


def _plot_reliability(scalar: str, pred: list[float], label: list[int], out_dir: str) -> None:
    bins = M.reliability_bins(pred, label)
    if not bins:
        return
    centers = [c for c, _r, _n in bins]
    rates = [r for _c, r, _n in bins]
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray", label="ideal")
    ax.plot(centers, rates, "o-", label="observed")
    ax.set_xlabel("predicted score")
    ax.set_ylabel("observed positive rate")
    ax.set_title(f"Reliability: {scalar}")
    ax.legend()
    fig.savefig(os.path.join(out_dir, f"reliability_{scalar}.png"))
    plt.close(fig)


def _plot_hist(scalar: str, pred: list[float], out_dir: str) -> None:
    fig, ax = plt.subplots()
    ax.hist(pred, bins=20, range=(0.0, 1.0))
    ax.set_xlabel("predicted score")
    ax.set_ylabel("count")
    ax.set_title(f"Score distribution: {scalar}")
    fig.savefig(os.path.join(out_dir, f"hist_{scalar}.png"))
    plt.close(fig)


def write_report(metrics: dict, paired: dict[str, dict], out_dir: str) -> None:
    """Write metrics.json, print the console table, render reliability + histogram PNGs."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    _print_table(metrics)
    for scalar, m in metrics.items():
        if m["n"] == 0:
            continue
        data = paired[scalar]
        _plot_hist(scalar, data["pred"], out_dir)
        if m["kind"] == "binary":
            _plot_reliability(scalar, data["pred"], data["label"], out_dir)
