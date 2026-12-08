import os

import numpy as np
import pytest
import soundfile as sf

RUN = os.environ.get("RUN_CLAP_INTEGRATION") == "1"

pytestmark = pytest.mark.skipif(
    not RUN, reason="set RUN_CLAP_INTEGRATION=1 to run (downloads CLAP audio weights)"
)


def test_score_clip_returns_five_scalars_in_unit_range(tmp_path):
    from aa_benchmark.scoring import ClapScorer

    # 8 s mono sine at 44.1 kHz -> one CLAP window (8 < 45+7 -> centered single).
    sr = 44100
    t = np.linspace(0, 8.0, int(8.0 * sr), endpoint=False)
    audio = 0.2 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    clip = tmp_path / "tone.wav"
    sf.write(str(clip), audio, sr)

    scorer = ClapScorer()
    scores = scorer.score_clip(str(clip), preset_n=1)
    assert set(scores) == {
        "danceability", "valence", "arousal", "instrumentalness", "acousticness",
    }
    assert all(0.0 <= v <= 1.0 for v in scores.values())
