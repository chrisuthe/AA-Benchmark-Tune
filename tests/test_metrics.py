import math

from aa_benchmark.metrics import accuracy, auc, mae, pearson, pr_auc, r2, reliability_bins, spearman


def test_spearman_perfect_rank():
    assert math.isclose(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, rel_tol=1e-9)


def test_spearman_inverted_rank():
    assert math.isclose(spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, rel_tol=1e-9)


def test_mae_simple():
    assert math.isclose(mae([0.0, 1.0], [0.0, 0.0]), 0.5, rel_tol=1e-9)


def test_auc_perfect_separation():
    assert math.isclose(auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, rel_tol=1e-9)


def test_accuracy_threshold():
    assert math.isclose(accuracy([0.4, 0.6], [0, 1], threshold=0.5), 1.0, rel_tol=1e-9)


def test_pearson_perfect_linear():
    assert math.isclose(pearson([1, 2, 3, 4], [2, 4, 6, 8]), 1.0, rel_tol=1e-9)


def test_pearson_inverted():
    assert math.isclose(pearson([1, 2, 3, 4], [8, 6, 4, 2]), -1.0, rel_tol=1e-9)


def test_pr_auc_perfect_separation():
    assert math.isclose(pr_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, rel_tol=1e-9)


def test_reliability_bins_counts_and_rate():
    pred = [0.05, 0.15, 0.95]
    label = [0, 0, 1]
    bins = reliability_bins(pred, label, n_bins=10)
    counts = {round(center, 2): (rate, n) for center, rate, n in bins}
    # Two preds fall in [0.0,0.2) bins, one in the top bin with a positive label.
    assert any(n == 1 and rate == 1.0 for _c, (rate, n) in counts.items())
    assert sum(n for _c, (_r, n) in counts.items()) == 3


def test_r2_perfect_prediction_is_one():
    truth = [1.0, 2.0, 3.0, 4.0]
    assert r2(truth, truth) == 1.0


def test_r2_matches_hand_computed_value():
    # truth mean = 2.5; SS_tot = 5.0. preds give SS_res = 0.25+0.25+0.25+0.25 = 1.0
    # R^2 = 1 - 1.0/5.0 = 0.8
    truth = [1.0, 2.0, 3.0, 4.0]
    pred = [1.5, 1.5, 3.5, 3.5]
    assert abs(r2(pred, truth) - 0.8) < 1e-9
