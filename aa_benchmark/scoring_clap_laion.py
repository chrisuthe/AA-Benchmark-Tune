"""LAION CLAP (laion/larger_clap_music) zero-shot scorer for backbone comparison.

Same prompts and windowing as the production MS-CLAP path; each scalar is scored
as the raw cosine-similarity margin (pos - neg) averaged across windows. No Platt
calibration — Spearman/AUC/PR-AUC are calibration-invariant.
"""

from __future__ import annotations

import librosa
import numpy as np

from music_assistant.providers.sonic_analysis import (
    CLAP_WINDOW_SECONDS,
    compute_clap_target_starts,
)
from music_assistant.providers.sonic_analysis.clap_prompts import SCALAR_PROMPT_PAIRS

from aa_benchmark.scoring import ScoringError

LAION_MODEL = "laion/larger_clap_music"


class ClapLaionScorer:
    """Loads laion/larger_clap_music once and scores clips as cosine-margin per scalar."""

    def __init__(self) -> None:
        import torch  # noqa: PLC0415
        from transformers import ClapModel, ClapProcessor  # noqa: PLC0415

        self._torch = torch
        self._model = ClapModel.from_pretrained(LAION_MODEL)
        self._model.eval()
        self._processor = ClapProcessor.from_pretrained(LAION_MODEL)
        flat: list[str] = []
        for pos, neg in SCALAR_PROMPT_PAIRS.values():
            flat.extend([pos, neg])
        text_inputs = self._processor(text=flat, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_out = self._model.get_text_features(**text_inputs)
        # ClapModel.get_text_features returns BaseModelOutputWithPooling; extract pooler_output.
        text_emb = text_out.pooler_output
        self._text_emb = torch.nn.functional.normalize(text_emb, dim=-1)

    def score_clip(self, audio_path: str, preset_n: int = 3) -> dict[str, float]:
        """Score one clip; returns {scalar: cosine_margin} for all five scalars."""
        torch = self._torch
        _model_sr = self._processor.feature_extractor.sampling_rate
        try:
            audio, sr = librosa.load(audio_path, sr=_model_sr, mono=True)
        except Exception as err:  # decode failure
            raise ScoringError(f"decode failed for {audio_path}: {err}") from err
        audio = np.asarray(audio, dtype=np.float32)
        sr = _model_sr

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
            audio_inputs = self._processor(
                audio=window, sampling_rate=sr, return_tensors="pt"
            )
            with torch.no_grad():
                audio_out = self._model.get_audio_features(**audio_inputs)
            # ClapModel.get_audio_features returns BaseModelOutputWithPooling; extract pooler_output.
            audio_emb = torch.nn.functional.normalize(audio_out.pooler_output, dim=-1)
            sims = (audio_emb @ self._text_emb.T).squeeze(0)
            row = sims.detach().cpu().numpy().astype(np.float32).reshape(-1)
            sims_sum = row if sims_sum is None else sims_sum + row
            n += 1
        if sims_sum is None or n == 0:
            raise ScoringError(f"no windows scored for {audio_path}")
        mean = sims_sum / n
        return {
            scalar: float(mean[2 * idx] - mean[2 * idx + 1])
            for idx, scalar in enumerate(SCALAR_PROMPT_PAIRS)
        }
