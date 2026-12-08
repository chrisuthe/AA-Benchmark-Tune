import numpy as np

from aa_benchmark.window_cache import (
    flatten_windows,
    load_window_cache,
    save_window_cache,
    window_cache_key,
)


def _clips():
    return [
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),   # clip 0: 2 windows
        np.array([[5.0, 6.0]], dtype=np.float32),               # clip 1: 1 window
        np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32),  # clip 2: 2 windows
    ]


def test_flatten_windows_shapes():
    embs, clip_index = flatten_windows(_clips())
    assert embs.shape == (5, 2)
    assert clip_index.tolist() == [0, 0, 1, 2, 2]


def test_window_cache_round_trips(tmp_path):
    clips = _clips()
    embs, clip_index = flatten_windows(clips)
    clip_ids = ["2", "3", "2001"]
    arousal = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    key = window_cache_key("msclap", 3, "split=all")
    p = str(tmp_path / "win.npz")
    save_window_cache(p, embs, clip_index, clip_ids, arousal, key)

    got = load_window_cache(p, key)
    assert got is not None
    windows_by_clip, ids2, ar2 = got
    assert ids2 == clip_ids
    assert np.allclose(ar2, arousal)
    assert len(windows_by_clip) == 3
    for a, b in zip(windows_by_clip, clips):
        assert np.allclose(a, b)


def test_load_window_cache_key_mismatch_and_absent(tmp_path):
    clips = _clips()
    embs, clip_index = flatten_windows(clips)
    p = str(tmp_path / "win.npz")
    save_window_cache(p, embs, clip_index, ["1", "2", "3"],
                      np.zeros(3, dtype=np.float32), window_cache_key("msclap", 3, "v1"))
    assert load_window_cache(p, window_cache_key("msclap", 8, "v1")) is None
    assert load_window_cache(str(tmp_path / "nope.npz"), "k") is None


import aa_benchmark.embeddings as emb_mod
from aa_benchmark.window_cache import extract_windows


def test_extract_windows_sequential_aligns_and_skips(monkeypatch):
    class FakeEmbedder:
        def embed_clip_windows(self, path, preset_n=3):
            if "bad" in path:
                raise emb_mod.ScoringError("boom")
            n = float(len(path))
            return [np.array([n, n + 1.0], dtype=np.float32),
                    np.array([n + 2.0, n + 3.0], dtype=np.float32)]

    monkeypatch.setattr(emb_mod, "ClapEmbedder", FakeEmbedder)
    out = extract_windows(["a.mp3", "bad.mp3", "ccc.mp3"], preset_n=3, workers=1, threads_per_worker=1)
    assert len(out) == 3
    assert out[1] is None
    assert out[0].shape == (2, 2)
    assert np.allclose(out[0][0], [5.0, 6.0])     # len("a.mp3") == 5
    assert np.allclose(out[2][0], [7.0, 8.0])     # len("ccc.mp3") == 7
