from collections import namedtuple

from eval_clap_scalars import pair_dataset, pair_scores
from aa_benchmark.report import build_metrics

DeamRow = namedtuple("DeamRow", ["clip_id", "audio_path", "valence", "arousal"])
JamendoRow = namedtuple("JamendoRow", ["track_id", "audio_path", "labels"])


class FakeScorer:
    def score_clip(self, audio_path, preset_n=3):
        # Deterministic by path so metrics are computable.
        base = 0.8 if "hi" in audio_path else 0.2
        return {
            "danceability": base, "valence": base, "arousal": base,
            "instrumentalness": base, "acousticness": base,
        }


def test_pair_dataset_deam_builds_continuous_pairs():
    rows = [
        DeamRow("1", "/x/hi.wav", valence=7.0, arousal=6.0),
        DeamRow("2", "/x/lo.wav", valence=2.0, arousal=3.0),
    ]
    paired, skipped = pair_dataset(rows, "deam", FakeScorer())
    assert skipped == 0
    assert paired["valence"]["pred"] == [0.8, 0.2]
    assert paired["valence"]["truth"] == [7.0, 2.0]
    # DEAM never produces binary-scalar pairs.
    assert "danceability" not in paired


def test_pair_dataset_skips_scoring_errors():
    from aa_benchmark.scoring import ScoringError

    class Boom:
        def score_clip(self, audio_path, preset_n=3):
            raise ScoringError("nope")

    rows = [DeamRow("1", "/x/hi.wav", 7.0, 6.0)]
    paired, skipped = pair_dataset(rows, "deam", Boom())
    assert skipped == 1
    assert paired == {} or all(len(v["pred"]) == 0 for v in paired.values())


def test_zero_coverage_scalar_flagged_no_coverage():
    """A jamendo scalar with no eligible clips must appear in metrics as n=0 / 'no coverage'."""
    # acousticness label is always None — the other two have labels.
    rows = [
        JamendoRow("1", "/x/hi.wav", {"danceability": 1, "instrumentalness": 0, "acousticness": None}),
        JamendoRow("2", "/x/lo.wav", {"danceability": 0, "instrumentalness": 1, "acousticness": None}),
    ]
    paired, skipped = pair_dataset(rows, "jamendo", FakeScorer())
    assert skipped == 0
    # acousticness slot must exist (pre-seeded) but be empty
    assert "acousticness" in paired
    assert len(paired["acousticness"]["pred"]) == 0

    metrics = build_metrics(paired)
    assert "acousticness" in metrics, "acousticness must appear in metrics, not be dropped"
    assert metrics["acousticness"]["n"] == 0
    assert metrics["acousticness"]["note"] == "no coverage"


def test_pair_scores_deam_skips_none():
    rows = [
        DeamRow("1", "/x/a.wav", valence=7.0, arousal=6.0),
        DeamRow("2", "/x/b.wav", valence=2.0, arousal=3.0),
    ]
    scores = [
        {"valence": 0.8, "arousal": 0.7, "danceability": 0.0, "instrumentalness": 0.0, "acousticness": 0.0},
        None,
    ]
    paired, skipped = pair_scores(rows, "deam", scores)
    assert skipped == 1
    assert paired["valence"]["pred"] == [0.8]
    assert paired["valence"]["truth"] == [7.0]
    assert "danceability" not in paired
