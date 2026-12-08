from collections import namedtuple

from eval_clap_scalars import pair_scores

Row = namedtuple("Row", ["valence", "arousal"])


def test_pair_scores_pmemo_uses_continuous_va_path():
    rows = [Row(0.5, 0.4), Row(0.2, 0.9)]
    scores = [{"valence": 0.55, "arousal": 0.45}, {"valence": 0.25, "arousal": 0.85}]
    paired, skipped = pair_scores(rows, "pmemo", scores)
    assert skipped == 0
    assert set(paired) == {"valence", "arousal"}
    assert paired["arousal"]["pred"] == [0.45, 0.85]
    assert paired["arousal"]["truth"] == [0.4, 0.9]
