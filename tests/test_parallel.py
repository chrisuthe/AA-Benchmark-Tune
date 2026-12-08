import os

import pytest

from aa_benchmark.parallel import resolve_threads, score_paths


def test_build_scorer_selects_class():
    import pytest
    from aa_benchmark.parallel import build_scorer
    from aa_benchmark.scoring import ClapScorer
    from aa_benchmark.scoring_clap_laion import ClapLaionScorer

    assert build_scorer("msclap") is ClapScorer
    assert build_scorer("clap-laion") is ClapLaionScorer
    with pytest.raises(ValueError):
        build_scorer("bogus")


def test_resolve_threads_balances_to_cores():
    assert resolve_threads(18, 72) == 4
    assert resolve_threads(72, 72) == 1
    assert resolve_threads(1, 72) == 72
    assert resolve_threads(100, 72) == 1  # never below 1


@pytest.mark.skipif(
    os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP weights, spawns workers)",
)
def test_parallel_matches_sequential(tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 44100
    t = np.linspace(0, 8.0, int(8.0 * sr), endpoint=False)
    paths = []
    for freq in (220.0, 440.0):
        audio = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        p = tmp_path / f"tone_{int(freq)}.wav"
        sf.write(str(p), audio, sr)
        paths.append(str(p))

    seq = score_paths(paths, preset_n=1, workers=1, threads_per_worker=1)
    par = score_paths(paths, preset_n=1, workers=2, threads_per_worker=1)
    assert len(seq) == len(par) == 2
    for s, p in zip(seq, par):
        assert s is not None and p is not None
        for k in s:
            assert s[k] == pytest.approx(p[k], abs=1e-6)
