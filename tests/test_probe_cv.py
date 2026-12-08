import numpy as np

from aa_benchmark.probe import group_kfold_splits, run_cv


def test_group_kfold_no_group_in_train_and_test():
    # 10 groups, 2 rows each (20 rows); folds must keep a group wholly on one side.
    groups = [str(g) for g in range(10) for _ in range(2)]
    splits = group_kfold_splits(groups, n_folds=5)
    assert len(splits) == 5
    g = np.asarray(groups)
    for train_idx, test_idx in splits:
        assert set(g[train_idx]).isdisjoint(set(g[test_idx]))
        assert len(test_idx) > 0


def test_run_cv_probe_beats_uninformative_zero_shot():
    rng = np.random.default_rng(0)
    n, d = 200, 8
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = (X @ w + rng.normal(scale=0.1, size=n)).astype(np.float32)
    groups = [str(i) for i in range(n)]          # one clip per song
    zero_shot = rng.normal(size=n).astype(np.float32)  # uninformative baseline

    res = run_cv(X, groups, y, zero_shot, n_folds=5)
    assert res["n"] == n
    assert res["probe"]["spearman_mean"] > 0.9
    assert res["zero_shot"]["spearman_mean"] < 0.3
    assert len(res["per_fold"]) == 5
    # probe predictions are on the arousal scale, so R^2 is high; not asserted for zero-shot
    assert res["probe"]["r2_mean"] > 0.8
