"""Faithful offline driver for the production sonic_analysis CLAP scoring path.

Mirrors the provider's per-window inference: plan 7s windows with the imported
compute_clap_target_starts, embed each at the clip's native sample rate (CLAP
resamples to 44.1 kHz internally), average the similarity logits, and map them
to scalars with the imported score_scalars. Nothing about the scoring math is
reimplemented here.
"""

from __future__ import annotations

import librosa
import numpy as np

from music_assistant.providers.sonic_analysis import (
    CLAP_WINDOW_COUNTS,
    CLAP_WINDOW_SECONDS,
    compute_clap_target_starts,
)
from music_assistant.providers.sonic_analysis.clap_prompts import (
    PRECOMPUTED_EMBEDDINGS_PATH,
    SCALAR_PROMPT_PAIRS,
    hash_scalar_prompt_pairs,
    load_precomputed_prompt_embeddings,
    score_scalars,
)
from music_assistant.providers.sonic_analysis.vendored_clap import CLAP


class ScoringError(RuntimeError):
    """Raised when a clip cannot be scored (decode failure or no usable window)."""


class ClapScorer:
    """Loads CLAP once and scores audio files through the production path."""

    def __init__(self) -> None:
        import torch  # noqa: PLC0415

        embeddings, cached_hash = load_precomputed_prompt_embeddings(PRECOMPUTED_EMBEDDINGS_PATH)
        expected = hash_scalar_prompt_pairs(SCALAR_PROMPT_PAIRS)
        if cached_hash != expected:
            raise ScoringError(
                "Precomputed prompt embeddings are stale vs current SCALAR_PROMPT_PAIRS; "
                "re-run scripts/precompute_clap_prompt_embeddings.py in the server."
            )
        self._text_embeddings = torch.from_numpy(embeddings)
        self._model = CLAP(version="2023", use_cuda=False, text_enabled=False)

    def score_clip(self, audio_path: str, preset_n: int = CLAP_WINDOW_COUNTS["balanced"]) -> dict[str, float]:
        """Score one audio file, returning all five calibrated scalars in [0,1]."""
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
        sims_sum: np.ndarray | None = None
        n = 0
        for start in starts:
            window = audio[start : start + window_samples]
            if len(window) < window_samples:
                window = np.pad(window, (0, window_samples - len(window)))
            audio_embs = self._model.get_audio_embeddings_from_tensor(
                [torch.from_numpy(window)], sr
            )
            sims = self._model.compute_similarity(audio_embs, self._text_embeddings)
            row = sims[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
            sims_sum = row if sims_sum is None else sims_sum + row
            n += 1
        if sims_sum is None or n == 0:
            raise ScoringError(f"no windows scored for {audio_path}")
        return score_scalars(sims_sum / n)
