from pathlib import Path

from aa_benchmark.datasets.deam import load_deam

FIXTURE = str(Path(__file__).parent / "fixtures" / "deam")


def test_load_deam_parses_and_skips_missing_audio():
    rows = load_deam(FIXTURE)
    # song 3 has annotations but no audio file -> skipped.
    # song 2 and 2050 both have audio -> 2 rows returned.
    assert len(rows) == 2
    clip_ids = {r.clip_id for r in rows}
    assert "2" in clip_ids
    assert "2050" in clip_ids
    row2 = next(r for r in rows if r.clip_id == "2")
    assert row2.valence == 5.5
    assert row2.arousal == 6.1
    assert row2.audio_path.endswith("MEMD_audio/2.mp3")


def test_load_deam_split_excerpts():
    rows = load_deam(FIXTURE, split="excerpts")
    clip_ids = {r.clip_id for r in rows}
    assert clip_ids == {"2"}


def test_load_deam_split_fullsongs():
    rows = load_deam(FIXTURE, split="fullsongs")
    clip_ids = {r.clip_id for r in rows}
    assert clip_ids == {"2050"}


def test_load_deam_split_all_default():
    rows = load_deam(FIXTURE)
    clip_ids = {r.clip_id for r in rows}
    assert "2" in clip_ids
    assert "2050" in clip_ids
    assert "3" not in clip_ids  # still skipped (no audio)


def test_load_deam_split_invalid_raises():
    import pytest
    with pytest.raises(ValueError):
        load_deam(FIXTURE, split="bogus")
