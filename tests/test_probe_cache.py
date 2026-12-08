import numpy as np

from aa_benchmark.probe import cache_key, load_cache, save_cache


def test_cache_round_trips(tmp_path):
    p = str(tmp_path / "emb.npz")
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    clip_ids = ["2", "3", "2001"]
    arousal = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    key = cache_key("msclap", 3, "promptsv1")
    save_cache(p, X, clip_ids, arousal, key)

    got = load_cache(p, key)
    assert got is not None
    X2, ids2, ar2 = got
    assert np.allclose(X2, X)
    assert ids2 == clip_ids
    assert np.allclose(ar2, arousal)


def test_load_cache_key_mismatch_returns_none(tmp_path):
    p = str(tmp_path / "emb.npz")
    X = np.zeros((2, 4), dtype=np.float32)
    save_cache(p, X, ["1", "2"], np.zeros(2, dtype=np.float32), cache_key("msclap", 3, "v1"))
    assert load_cache(p, cache_key("msclap", 8, "v1")) is None  # different preset


def test_load_cache_absent_returns_none(tmp_path):
    assert load_cache(str(tmp_path / "nope.npz"), "anykey") is None
