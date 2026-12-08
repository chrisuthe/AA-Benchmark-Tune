import os

from aa_benchmark.datasets.pmemo import load_pmemo


def _make_pmemo(tmp_path):
    root = tmp_path / "PMEmo2019"
    (root / "annotations").mkdir(parents=True)
    (root / "chorus").mkdir()
    (root / "annotations" / "static_annotations.csv").write_text(
        "musicId,Arousal(mean),Valence(mean)\n1,0.4,0.575\n4,0.2625,0.2875\n5,0.15,0.2\n"
    )
    # audio for 1 and 4 only; 5 is missing -> skipped
    (root / "chorus" / "1.mp3").write_bytes(b"x")
    (root / "chorus" / "4.mp3").write_bytes(b"x")
    return tmp_path


def test_load_pmemo_reads_rows_and_skips_missing_audio(tmp_path):
    data_dir = _make_pmemo(tmp_path)
    rows = load_pmemo(str(data_dir))
    assert len(rows) == 2  # song 5 skipped (no mp3)
    by_id = {r.clip_id: r for r in rows}
    assert set(by_id) == {"1", "4"}
    assert abs(by_id["1"].arousal - 0.4) < 1e-9
    assert abs(by_id["1"].valence - 0.575) < 1e-9
    assert by_id["1"].audio_path.endswith(os.path.join("chorus", "1.mp3"))
    assert os.path.exists(by_id["1"].audio_path)


def test_load_pmemo_accepts_root_pointing_at_pmemo2019(tmp_path):
    _make_pmemo(tmp_path)
    rows = load_pmemo(str(tmp_path / "PMEmo2019"))  # data_dir IS the PMEmo2019 dir
    assert len(rows) == 2
