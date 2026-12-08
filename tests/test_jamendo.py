from pathlib import Path

from aa_benchmark.datasets.jamendo import load_jamendo

FIXTURE = str(Path(__file__).parent / "fixtures" / "jamendo")
TSV = str(Path(FIXTURE) / "autotagging.tsv")


def test_load_jamendo_maps_tags_and_skips_missing_audio():
    rows = load_jamendo(FIXTURE + "/audio", TSV)
    # track_2000001 has no audio file -> skipped.
    # track_3000003 resolves via .low.mp3 fallback -> included.
    assert len(rows) == 2
    row = rows[0]
    assert row.track_id == "track_1054056"
    assert row.audio_path.endswith("56/1054056.mp3")
    # 'party' mood -> danceability positive.
    assert row.labels["danceability"] == 1
    # has an instrument tag and no 'voice' -> instrumental positive.
    assert row.labels["instrumentalness"] == 1
    # has electricguitar, no acousticguitar -> acoustic negative.
    assert row.labels["acousticness"] == 0


def test_load_jamendo_resolves_audio_low_variant():
    rows = load_jamendo(FIXTURE + "/audio", TSV)
    low_rows = [r for r in rows if r.track_id == "track_3000003"]
    assert len(low_rows) == 1, "track_3000003 should be loaded via .low.mp3 fallback"
    row = low_rows[0]
    assert row.audio_path.endswith("77/3000003.low.mp3")
    # 'energetic' mood -> danceability positive.
    assert row.labels["danceability"] == 1
    # has acousticguitar, no voice -> instrumental positive.
    assert row.labels["instrumentalness"] == 1
    # has acousticguitar -> acousticness positive.
    assert row.labels["acousticness"] == 1
