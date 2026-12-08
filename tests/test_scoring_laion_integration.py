import os

import numpy as np
import pytest
import soundfile as sf

RUN = os.environ.get("RUN_CLAP_INTEGRATION") == "1"
pytestmark = pytest.mark.skipif(
    not RUN, reason="set RUN_CLAP_INTEGRATION=1 to run (downloads laion/larger-clap-music)"
)

SCALARS = {"danceability", "valence", "arousal", "instrumentalness", "acousticness"}


def _tone(tmp_path, freq, name):
    sr = 44100
    t = np.linspace(0, 8.0, int(8.0 * sr), endpoint=False)
    audio = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    p = tmp_path / name
    sf.write(str(p), audio, sr)
    return str(p)


def test_laion_scorer_returns_five_finite_scalars(tmp_path):
    from aa_benchmark.scoring_clap_laion import ClapLaionScorer

    scorer = ClapLaionScorer()
    scores = scorer.score_clip(_tone(tmp_path, 220.0, "a.wav"), preset_n=1)
    assert set(scores) == SCALARS
    assert all(np.isfinite(v) for v in scores.values())
