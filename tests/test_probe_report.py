import json

from aa_benchmark.probe import write_probe_report


def _fake_results():
    return {
        "n": 1802, "d": 1024, "n_folds": 5, "baseline_ref": 0.546,
        "probe": {
            "spearman_mean": 0.71, "spearman_std": 0.02,
            "pearson_mean": 0.70, "pearson_std": 0.02,
            "r2_mean": 0.49, "r2_std": 0.03,
            "overall_spearman": 0.71, "overall_pearson": 0.70, "overall_r2": 0.49,
        },
        "zero_shot": {
            "spearman_mean": 0.546, "spearman_std": 0.03,
            "pearson_mean": 0.53, "pearson_std": 0.03,
            "r2_mean": -0.2, "r2_std": 0.1,
            "overall_spearman": 0.546, "overall_pearson": 0.53, "overall_r2": -0.2,
        },
        "per_fold": [{"fold": 0, "alpha": 10.0, "n_test": 360,
                      "probe_spearman": 0.71, "probe_pearson": 0.70, "probe_r2": 0.49,
                      "zero_shot_spearman": 0.546, "zero_shot_pearson": 0.53, "zero_shot_r2": -0.2}],
    }


def test_write_probe_report_emits_json_and_summary(tmp_path):
    out = str(tmp_path)
    write_probe_report(_fake_results(), out)

    with open(tmp_path / "results.json") as fh:
        loaded = json.load(fh)
    assert loaded["probe"]["spearman_mean"] == 0.71

    summary = (tmp_path / "summary.md").read_text()
    assert "0.710" in summary          # probe headline
    assert "0.546" in summary          # zero-shot baseline reference
    assert "in-distribution" in summary.lower()
