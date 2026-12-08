import numpy as np
import pytest

from aa_benchmark.embeddings import mean_pool


def test_mean_pool_averages_windows():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([3.0, 2.0, 1.0], dtype=np.float32)
    out = mean_pool([a, b])
    assert np.allclose(out, [2.0, 2.0, 2.0])
    assert out.dtype == np.float32


def test_mean_pool_single_window_is_identity():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.allclose(mean_pool([a]), a)


def test_mean_pool_empty_raises():
    with pytest.raises(ValueError):
        mean_pool([])


import os


@pytest.mark.skipif(
    os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP)",
)
def test_embed_clip_real_returns_finite_vector(tmp_path):
    import soundfile as sf

    from aa_benchmark.embeddings import ClapEmbedder

    sr = 44100
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 30, 30 * sr))).astype("float32")
    wav = tmp_path / "tone.wav"
    sf.write(wav, tone, sr)

    emb = ClapEmbedder().embed_clip(str(wav), preset_n=3)
    assert emb.ndim == 1 and emb.shape[0] > 0
    assert np.all(np.isfinite(emb))


import aa_benchmark.embeddings as emb_mod
from aa_benchmark.embeddings import extract_paths


def test_extract_paths_sequential_aligns_and_skips(monkeypatch):
    class FakeEmbedder:
        def embed_clip(self, path, preset_n=3):
            if "bad" in path:
                raise emb_mod.ScoringError("boom")
            n = float(len(path))
            return np.array([n, n + 1.0], dtype=np.float32)

    monkeypatch.setattr(emb_mod, "ClapEmbedder", FakeEmbedder)
    out = extract_paths(["a.mp3", "bad.mp3", "ccc.mp3"], preset_n=3, workers=1, threads_per_worker=1)
    assert len(out) == 3
    assert out[1] is None  # the failing clip
    assert np.allclose(out[0], [5.0, 6.0])   # len("a.mp3") == 5
    assert np.allclose(out[2], [7.0, 8.0])   # len("ccc.mp3") == 7


@pytest.mark.skipif(
    os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP)",
)
def test_embed_clip_windows_matches_pool(tmp_path):
    import soundfile as sf

    from aa_benchmark.embeddings import ClapEmbedder, mean_pool

    sr = 44100
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 70, 70 * sr))).astype("float32")
    wav = tmp_path / "tone.wav"
    sf.write(wav, tone, sr)

    emb = ClapEmbedder()
    windows = emb.embed_clip_windows(str(wav), preset_n=3)
    assert len(windows) == 3
    assert all(w.ndim == 1 and np.all(np.isfinite(w)) for w in windows)
    assert np.allclose(mean_pool(windows), emb.embed_clip(str(wav), preset_n=3))
