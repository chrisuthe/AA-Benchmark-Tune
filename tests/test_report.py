import json
import math
import os

from aa_benchmark.report import build_metrics, write_report


def test_build_metrics_continuous_and_binary_and_empty():
    paired = {
        "valence": {"pred": [1, 2, 3, 4], "truth": [10, 20, 30, 40]},
        "danceability": {"pred": [0.1, 0.9], "label": [0, 1]},
        "acousticness": {"pred": [], "label": []},
    }
    m = build_metrics(paired)
    assert m["valence"]["kind"] == "continuous"
    assert m["valence"]["n"] == 4
    assert abs(m["valence"]["spearman"] - 1.0) < 1e-9
    assert abs(m["valence"]["pearson"] - 1.0) < 1e-9
    assert m["danceability"]["kind"] == "binary"
    assert abs(m["danceability"]["auc"] - 1.0) < 1e-9
    assert math.isclose(m["danceability"]["pr_auc"], 1.0, rel_tol=1e-9)
    assert m["danceability"]["positive_rate"] == 0.5
    assert m["acousticness"]["n"] == 0
    assert m["acousticness"]["note"] == "no coverage"


def test_write_report_emits_json_and_pngs(tmp_path):
    paired = {"danceability": {"pred": [0.1, 0.9], "label": [0, 1]}}
    m = build_metrics(paired)
    write_report(m, paired, str(tmp_path))
    assert os.path.exists(tmp_path / "metrics.json")
    with open(tmp_path / "metrics.json") as fh:
        assert json.load(fh)["danceability"]["kind"] == "binary"
    assert os.path.exists(tmp_path / "reliability_danceability.png")
    assert os.path.exists(tmp_path / "hist_danceability.png")
