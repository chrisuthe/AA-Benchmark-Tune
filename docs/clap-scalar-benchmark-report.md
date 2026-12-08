# Benchmarking Music Assistant's CLAP Audio-Analysis Scalars

**Date:** 2026-06-17
**Subject:** How good are the `sonic_analysis` provider's zero-shot CLAP mood/quality scalars, measured against public ground truth and the published state of the art?
**Model under test:** Microsoft CLAP (`CLAP_weights_2023`), zero-shot — prompt-pair margin + Platt calibration, 7-second windows averaged per track. No training on any evaluation data.

---

## Executive summary

We built a measurement harness that scores the **exact production CLAP path** against two public, human-labeled datasets, then placed the results against the published literature. The headline:

- **The scalars are a genuinely strong zero-shot signal.** Across all five attributes, CLAP reliably *ranks* tracks by the quality in question. The original "questionable results" are **not** a discrimination failure.
- **Valence is essentially at the achievable ceiling.** Our valence correlation (Pearson 0.62) sits just under the best *supervised* result ever published on this dataset (0.669) — and that ceiling is set by human label noise, not model capacity. There is almost no headroom; further valence work is low-value.
- **Arousal is the clearest opportunity.** Universally, arousal is the *easier* axis — yet it is our *weakest*, inverting the field-wide pattern. This is a real, fixable gap, not a ceiling.
- **Honest metrics matter.** On the tag datasets, ROC-AUC flatters performance under class imbalance. Using the field-standard PR-AUC against base rates, **danceability** and **acousticness** show real zero-shot lift, while **instrumentalness cannot be validated** on the available proxy label (the label, not the model, is the limitation).

---

## What we measured

Five soft scalars the `sonic_analysis` provider derives from CLAP:

| Scalar | Ground-truth dataset | Task |
|---|---|---|
| valence, arousal | **DEAM** (1,802 clips, human valence/arousal annotations) | continuous regression |
| danceability, instrumentalness, acousticness | **MTG-Jamendo** (18k+ tracks, crowd tags) | binary classification (tag proxies) |

**Method.** The harness imports the production scoring path wholesale — the same CLAP model, prompt embeddings, calibration coefficients, 7-second windowing, and scoring function the live provider uses — so the numbers reflect what actually ships, not a re-implementation. Audio is scored at native sample rate (CLAP resamples internally), with no training on either dataset (fully zero-shot). Continuous scalars are scored by rank/linear correlation; binary scalars by ROC-AUC and PR-AUC.

---

## Results

### Emotion (DEAM) — zero-shot

| split | n | valence (Spearman / Pearson) | arousal (Spearman / Pearson) |
|---|---|---|---|
| all clips | 1,802 | 0.644 / **0.623** | 0.546 / **0.536** |
| 58 full-song canonical eval | 58 | 0.255 / 0.244 | 0.525 / 0.611 |

The 58-song split is tiny and high-variance (deliberate duration/source mismatch versus the development set); it is reported for completeness but does not anchor conclusions.

### Tags (MTG-Jamendo) — zero-shot

| scalar | n | base rate | ROC-AUC | **PR-AUC** | lift (PR-AUC ÷ base) |
|---|---|---|---|---|---|
| danceability | 18,284 | 0.095 | 0.768 | 0.234 | **~2.5×** |
| acousticness | 10,474 | 0.083 | 0.696 | 0.154 | **~1.9×** |
| instrumentalness | 10,474 | 0.945 | 0.734 | 0.976 | ~1.03× |

PR-AUC is read relative to the base rate (the no-skill floor). danceability and acousticness clear it with real lift; instrumentalness barely exceeds its 0.945 floor because the proxy label (absence of a `voice` tag ⇒ "instrumental") is 94.5% positive and noisy — it cannot evaluate the scalar, regardless of how well the model actually hears vocals.

---

## How we compare to the field

All comparisons below are **directional, not head-to-head**: the reference numbers are from models *trained on the labels*, while ours are zero-shot. Reaching these levels with no training is the core result.

| scalar | our result | published reference | standing |
|---|---|---|---|
| valence | Pearson 0.623 | best supervised **r = 0.669** (meta-analysis, 34 studies) | **at the ceiling** |
| arousal | Pearson 0.536 | best supervised **r = 0.809**; foundation-embedding R² ≈ 0.66–0.71 | **below — the gap** |
| danceability | ROC 0.768 / PR-AUC 0.234 | supervised mood/theme frontier ~0.78 ROC | near on ROC; real PR-AUC lift |
| instrumentalness | ROC 0.734 | instrument frontier ~0.78 ROC (MERT 78.1, MULE 76.6, Jukebox 78.5) | label-limited; inconclusive |
| acousticness | ROC 0.696 / PR-AUC 0.154 | same instrument frontier | below but real lift |

**Two structural facts from the literature frame these:**

1. **Valence has a low, label-imposed ceiling.** DEAM annotators agree with each other only at Cronbach's α ≈ 0.29 for valence (vs ≈ 0.65 for arousal). The best supervised model tops out near r = 0.669 because the signal isn't in the labels to recover. Our 0.62 is near that wall — improving it requires better labels, not better models.
2. **The tag datasets' official metric is PR-AUC, and it is harsh.** Supervised baselines post ROC-AUC ~0.73 alongside PR-AUC ~0.11 on these imbalanced tags. High ROC-AUC routinely coexists with low PR-AUC, so ROC-AUC must not be read as supervised parity.

The most notable anomaly: **our arousal is weaker than our valence**, which inverts the universal "arousal is easier" pattern. This points to CLAP under-resolving the energy/tempo dynamics arousal depends on — plausibly because per-track window-averaging smears out exactly that dynamic-range information — and marks arousal as the highest-value target.

---

## Opportunities for improvement (ranked by ROI)

1. **Linear/MLP probe on frozen CLAP embeddings — highest ROI.** The standard SOTA-producing protocol in the MARBLE benchmark is precisely a frozen backbone plus a small (1-layer, 512-unit) trained head. Wherever even modest in-domain labels exist, this is the cheapest route toward the ~0.78 ROC / R² ≈ 0.6 frontier without retraining the backbone — and the most likely lever to close the **arousal** gap.
2. **Better calibration (isotonic / temperature scaling) + prompt ensembling — high, low-cost.** For attributes that must stay zero-shot. Improves probability quality and ranking, especially on arousal and the imbalanced tags.
3. **Backbone augmentation toward MERT / MULE / Jukebox-class embeddings — medium.** These set the cited frontier; best used as a feature concatenated alongside CLAP rather than a replacement. Higher compute and engineering cost.
4. **LoRA / lightweight fine-tuning — lower for now.** Unquantified gains in the literature, and severe cross-dataset risk (out-of-genre R² collapses to −0.835). Only after a successful, strictly in-domain-validated probe.

**Also recommended:** a cleaner, balanced vocal/instrumental label set, since the Jamendo proxy cannot validate instrumentalness at all.

---

## Caveats

- **Zero-shot vs supervised** comparisons are directional; "near the field" means near models that trained on the data.
- **Metric mismatches are load-bearing:** we report Pearson/Spearman where some references report R² (not interchangeable), and ROC-AUC vs the official PR-AUC for tags.
- **Split mismatch:** most supervised DEAM papers use random splits, not the 58-song canonical eval set; our full-1802 and 58-song numbers are different populations.
- **The frontier embeddings (MERT/MULE/Jukebox) are not CLAP** — they bound the field, not a frozen-CLAP ceiling specifically.
- The tag results use **binary proxies** (danceability ← mood tags; instrumentalness ← voice-tag absence; acousticness ← acoustic-guitar tag), not the original multi-label tasks.

---

## Bottom line

The provider's CLAP scalars are a **strong, production-faithful, zero-shot signal** — well-suited to powering similarity and recommendation, where aggregate ranking is what matters. Valence is near its achievable ceiling and not worth chasing; **arousal is the one clear, fixable deficit**; and of the tag scalars, danceability and acousticness show real lift while instrumentalness awaits a better label. The single highest-value next step is a **frozen-CLAP linear probe targeting arousal**, validated in-domain.

---

### Reproducing

All numbers were produced by the `AA-Benchmark-Tune` harness, which scores the production CLAP path against locally-placed DEAM and MTG-Jamendo data and emits `metrics.json` plus reliability/histogram diagnostics. See the repository README for setup and the exact commands.

### Key sources

- Meta-analysis of music emotion recognition (ACM Computing Surveys, 2026) — supervised valence/arousal ceilings: https://dl.acm.org/doi/10.1145/3796518
- MARBLE: Music Audio Representation Benchmark (NeurIPS 2023) — frozen-probe frontier: https://proceedings.neurips.cc/paper_files/paper/2023/file/7cbeec46f979618beafb4f46d8f39f36-Paper-Datasets_and_Benchmarks.pdf
- MediaEval 2021 Emotion & Theme Recognition task — PR-AUC as the official metric: https://multimediaeval.github.io/2021-Emotion-and-Theme-Recognition-in-Music-Task/
- DEAM benchmark (PLOS One) — dataset construction and annotator agreement: https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0173392
- MERT: Acoustic Music Understanding with Self-Supervised Training: https://arxiv.org/html/2306.00107v3
- Foundation-embedding music emotion recognition (EmoMusic probing): https://arxiv.org/pdf/2510.04688
