"""Arousal prompt configurations, centroid building, and faithful margin scoring."""

from __future__ import annotations

import numpy as np

from music_assistant.providers.sonic_analysis.clap_prompts import SCALAR_PROMPT_PAIRS

_AROUSAL_POS, _AROUSAL_NEG = SCALAR_PROMPT_PAIRS["arousal"]

AROUSAL_CONFIGS: dict[str, tuple[list[str], list[str]]] = {
    "current": ([_AROUSAL_POS], [_AROUSAL_NEG]),
    "concise_energy": (
        ["high energy, intense, powerful, driving music"],
        ["low energy, calm, gentle, relaxed music"],
    ),
    "tempo_dynamics": (
        ["fast tempo, loud, pounding rhythm, big dynamics"],
        ["slow tempo, quiet, sparse, soft dynamics"],
    ),
    "arousal_explicit": (
        ["high arousal, exciting, stimulating, agitated"],
        ["low arousal, soothing, sedate, tranquil"],
    ),
    "ensemble": (
        [
            "high energy, intense music",
            "loud, powerful, driving track",
            "fast tempo, energetic rhythm",
            "aggressive, hard-hitting drums",
            "exciting, stimulating, intense",
            "explosive, full, and loud dynamics",
            "frantic, agitated, high arousal",
            "roaring, electrifying, raucous",
        ],
        [
            "low energy, calm music",
            "soft, quiet, gentle track",
            "slow tempo, relaxed rhythm",
            "soothing, peaceful, mellow",
            "sparse, minimal, subdued",
            "tranquil, serene, low arousal",
            "delicate, whispered, intimate",
            "ambient, meditative, still",
        ],
    ),
}
# ensemble_small = first 4 high / first 4 low of ensemble (size-effect probe)
AROUSAL_CONFIGS["ensemble_small"] = (
    AROUSAL_CONFIGS["ensemble"][0][:4],
    AROUSAL_CONFIGS["ensemble"][1][:4],
)


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def build_centroid(model, prompts: list[str]) -> np.ndarray:
    """L2-normalized mean of the L2-normalized text embeddings of `prompts`."""
    embs = model.get_text_embeddings(prompts).detach().cpu().numpy().astype(np.float32)
    centroid = _l2(embs).mean(axis=0)
    return _l2(centroid).astype(np.float32)


def score_margins(
    model, windows_by_clip: list[np.ndarray], pos_centroid: np.ndarray, neg_centroid: np.ndarray
) -> list[float]:
    """Per clip, mean over windows of compute_similarity(window,pos) - (...,neg)."""
    import torch  # noqa: PLC0415

    centroids = torch.from_numpy(np.stack([pos_centroid, neg_centroid], axis=0))
    scores: list[float] = []
    for windows in windows_by_clip:
        audio = torch.from_numpy(np.asarray(windows, dtype=np.float32))
        sims = model.compute_similarity(audio, centroids)  # (W, 2)
        sims = sims.detach().cpu().numpy()
        margins = sims[:, 0] - sims[:, 1]
        scores.append(float(np.mean(margins)))
    return scores


import json  # noqa: E402
import os  # noqa: E402

from aa_benchmark import metrics  # noqa: E402


def evaluate_configs(
    model, windows_by_clip: list[np.ndarray], arousal: np.ndarray, configs: dict
) -> list[dict]:
    """Score each prompt config; return per-config metrics sorted by Spearman desc."""
    truth = np.asarray(arousal, dtype=np.float32).tolist()
    out: list[dict] = []
    for name, (pos_prompts, neg_prompts) in configs.items():
        pos_c = build_centroid(model, pos_prompts)
        neg_c = build_centroid(model, neg_prompts)
        scores = score_margins(model, windows_by_clip, pos_c, neg_c)
        out.append(
            {
                "name": name,
                "spearman": metrics.spearman(scores, truth),
                "pearson": metrics.pearson(scores, truth),
                "n_pos": len(pos_prompts),
                "n_neg": len(neg_prompts),
            }
        )
    out.sort(key=lambda r: r["spearman"], reverse=True)
    return out


def write_prompt_report(results: list[dict], out_dir: str, probe_ceiling: float = 0.785) -> None:
    """Write results.json and a leaderboard.md (with the probe-ceiling reference)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    lines = [
        "# Arousal Prompt Configs — DEAM (in-distribution)",
        "",
        "| config | prompts (pos/neg) | Spearman | Pearson |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['n_pos']}/{r['n_neg']} | {r['spearman']:.3f} | {r['pearson']:.3f} |"
        )
    lines += [
        "",
        f"Reference: zero-shot production baseline ≈ 0.544 (the `current` config reproduces it); "
        f"linear-probe ceiling = **{probe_ceiling:.3f}**.",
        "",
        "Caveat: in-distribution DEAM (western pop/rock). The pre-decided `ensemble` is the "
        "honest result; the single best across many configs is exploratory.",
        "",
    ]
    with open(os.path.join(out_dir, "leaderboard.md"), "w") as fh:
        fh.write("\n".join(lines))
