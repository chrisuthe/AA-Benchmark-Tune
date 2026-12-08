import json
import os as _os

import numpy as np
import pytest

from aa_benchmark.probe import fit_full, write_xval_report


def test_fit_full_predicts_heldout_block():
    rng = np.random.default_rng(0)
    n, d = 200, 8
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = (X @ w + rng.normal(scale=0.1, size=n)).astype(np.float32)
    groups = [str(i) for i in range(n)]
    pipe, alpha = fit_full(X, groups, y)
    assert alpha in (1.0, 10.0, 100.0, 1000.0)
    # fresh points from the same generator are predicted well
    Xt = rng.normal(size=(50, d)).astype(np.float32)
    yt = Xt @ w
    from aa_benchmark.metrics import spearman

    assert spearman(pipe.predict(Xt).tolist(), yt.tolist()) > 0.9


def test_write_xval_report_emits_table(tmp_path):
    results = {
        "n_pmemo": 760,
        "indist_probe": 0.785,
        "indist_prompt": 0.616,
        "probe": {"spearman": 0.70, "pearson": 0.69},
        "arousal_explicit": {"spearman": 0.60, "pearson": 0.59},
        "current": {"spearman": 0.55, "pearson": 0.54},
        "gap": 0.085,
    }
    write_xval_report(results, str(tmp_path))
    loaded = json.loads((tmp_path / "results.json").read_text())
    assert loaded["probe"]["spearman"] == 0.70
    md = (tmp_path / "summary.md").read_text()
    assert "PMEmo" in md
    assert "0.700" in md and "0.785" in md
    assert "generaliz" in md.lower()


@pytest.mark.skipif(
    _os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP; needs DEAM+PMEmo)",
)
def test_xval_end_to_end_small(tmp_path):
    import numpy as np

    from eval_arousal_probe_xval import run_xval

    results = run_xval(
        deam_dir=_os.path.expanduser("~/aa-data/deam"),
        pmemo_dir=_os.path.expanduser("~/aa-data/pmemo"),
        out_dir=str(tmp_path),
        workers=2,
        limit=24,  # small subset for a fast smoke
    )
    for key in ("probe", "arousal_explicit", "current"):
        assert np.isfinite(results[key]["spearman"])
