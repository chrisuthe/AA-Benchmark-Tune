import os
import tarfile
import zipfile

import pytest

import aa_benchmark.datasets.download as dl
from aa_benchmark.datasets.download import DatasetDownloadError, _extract_tars, _extract_zip, _run_with_retries, deam_present, ensure_dataset, jamendo_present


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("x")


def test_extract_zip_places_members(tmp_path):
    src = tmp_path / "a.zip"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("MEMD_audio/2.mp3", b"data")
    dest = tmp_path / "out"
    _extract_zip(str(src), str(dest))
    assert (dest / "MEMD_audio" / "2.mp3").exists()


def test_deam_present_true_when_annotations_and_audio(tmp_path):
    d = str(tmp_path)
    _touch(os.path.join(d, "annotations", "song_level", "static_annotations_averaged_songs_1.csv"))
    _touch(os.path.join(d, "MEMD_audio", "2.mp3"))
    assert deam_present(d) is True


def test_deam_present_false_without_audio(tmp_path):
    d = str(tmp_path)
    _touch(os.path.join(d, "annotations", "song_level", "static_annotations_averaged_songs_1.csv"))
    assert deam_present(d) is False


def test_jamendo_present_true_when_tsv_and_audio(tmp_path):
    d = str(tmp_path)
    _touch(os.path.join(d, "mtg-jamendo-dataset", "data", "autotagging.tsv"))
    _touch(os.path.join(d, "audio", "01", "x.low.mp3"))
    assert jamendo_present(d) is True


def test_jamendo_present_false_without_tsv(tmp_path):
    d = str(tmp_path)
    _touch(os.path.join(d, "audio", "01", "x.low.mp3"))
    assert jamendo_present(d) is False


def test_extract_tars_unpacks_and_removes(tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    member = tmp_path / "01"
    member.mkdir()
    (member / "x.low.mp3").write_bytes(b"data")
    tar_path = audio / "shard-01.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(str(member / "x.low.mp3"), arcname="01/x.low.mp3")
    _extract_tars(str(audio))
    assert (audio / "01" / "x.low.mp3").exists()
    assert not tar_path.exists()  # tar removed after extraction


def test_ensure_skips_when_present(tmp_path, monkeypatch):
    d = str(tmp_path)
    _touch(os.path.join(d, "annotations", "x", "static_annotations_averaged_songs_1.csv"))
    _touch(os.path.join(d, "MEMD_audio", "2.mp3"))

    def boom(_):
        raise AssertionError("downloader should not be called when present")

    monkeypatch.setattr(dl, "download_deam", boom)
    ensure_dataset("deam", d)  # no raise


def test_ensure_downloads_when_absent(tmp_path, monkeypatch):
    d = str(tmp_path)

    def fake(data_dir):
        _touch(os.path.join(data_dir, "annotations", "x", "static_annotations_averaged_songs_1.csv"))
        _touch(os.path.join(data_dir, "MEMD_audio", "2.mp3"))

    monkeypatch.setattr(dl, "download_deam", fake)
    ensure_dataset("deam", d)
    assert dl.deam_present(d) is True


def test_ensure_raises_when_download_produces_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "download_deam", lambda _data_dir: None)
    with pytest.raises(DatasetDownloadError):
        ensure_dataset("deam", str(tmp_path))


def test_ensure_unknown_dataset_raises(tmp_path):
    with pytest.raises(DatasetDownloadError):
        ensure_dataset("nope", str(tmp_path))


def test_run_with_retries_succeeds_after_transient_failures(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky(cmd):
        calls["n"] += 1
        if calls["n"] < 3:
            raise DatasetDownloadError("connection broken")

    monkeypatch.setattr(dl, "_run", flaky)
    _run_with_retries(["x"], attempts=4)
    assert calls["n"] == 3  # failed twice, succeeded on the third


def test_run_with_retries_reraises_after_exhausting(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    def always_fail(cmd):
        raise DatasetDownloadError("nope")

    monkeypatch.setattr(dl, "_run", always_fail)
    import pytest
    with pytest.raises(DatasetDownloadError):
        _run_with_retries(["x"], attempts=2)


def _make_pmemo_tree(tmp_path):
    root = tmp_path / "PMEmo2019"
    (root / "annotations").mkdir(parents=True)
    (root / "chorus").mkdir()
    (root / "annotations" / "static_annotations.csv").write_text("musicId,Arousal(mean),Valence(mean)\n1,0.4,0.5\n")
    (root / "chorus" / "1.mp3").write_bytes(b"x")
    return tmp_path


def test_pmemo_present_true_false(tmp_path):
    assert dl.pmemo_present(str(tmp_path)) is False
    _make_pmemo_tree(tmp_path)
    assert dl.pmemo_present(str(tmp_path)) is True


def test_ensure_dataset_pmemo_skips_when_present(tmp_path, monkeypatch):
    _make_pmemo_tree(tmp_path)
    called = {"n": 0}
    monkeypatch.setattr(dl, "download_pmemo", lambda d: called.__setitem__("n", called["n"] + 1))
    dl.ensure_dataset("pmemo", str(tmp_path))
    assert called["n"] == 0  # present -> downloader not called


def test_ensure_dataset_pmemo_downloads_when_absent(tmp_path, monkeypatch):
    def fake_dl(d):
        _make_pmemo_tree(tmp_path)  # simulate a successful download
    monkeypatch.setattr(dl, "download_pmemo", fake_dl)
    dl.ensure_dataset("pmemo", str(tmp_path))
    assert dl.pmemo_present(str(tmp_path)) is True


def _make_mtat_tree(tmp_path):
    (tmp_path / "clip_info_final.csv").write_text('"clip_id"\t"mp3_path"\n"10"\t"a/x.mp3"\n')
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "a").mkdir()
    (tmp_path / "audio" / "a" / "x.mp3").write_bytes(b"x")
    return tmp_path


def test_mtat_present_true_false(tmp_path):
    assert dl.mtat_present(str(tmp_path)) is False
    _make_mtat_tree(tmp_path)
    assert dl.mtat_present(str(tmp_path)) is True


def test_ensure_dataset_mtat_downloads_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "download_mtat", lambda d: _make_mtat_tree(tmp_path))
    dl.ensure_dataset("mtat", str(tmp_path))
    assert dl.mtat_present(str(tmp_path)) is True
