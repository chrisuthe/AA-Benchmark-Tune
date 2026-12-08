"""Auto-download DEAM and Jamendo into a data dir if missing. Fail loudly on errors."""

from __future__ import annotations

import glob
import os
import subprocess
import tarfile
import time
import urllib.request
import zipfile


class DatasetDownloadError(RuntimeError):
    """Raised when a dataset download fails or produces unusable data."""


def deam_present(data_dir: str) -> bool:
    """True if DEAM annotations CSV(s) and at least one MEMD_audio mp3 exist."""
    ann = glob.glob(
        os.path.join(data_dir, "annotations", "**", "static_annotations_averaged_songs_*.csv"),
        recursive=True,
    )
    audio = glob.glob(os.path.join(data_dir, "MEMD_audio", "*.mp3"))
    return bool(ann) and bool(audio)


def jamendo_present(data_dir: str) -> bool:
    """True if the Jamendo master TSV and at least one audio mp3 exist."""
    tsv = os.path.join(data_dir, "mtg-jamendo-dataset", "data", "autotagging.tsv")
    audio = glob.glob(os.path.join(data_dir, "audio", "**", "*.mp3"), recursive=True)
    return os.path.exists(tsv) and bool(audio)


def _resolve_pmemo_root(data_dir: str) -> str:
    """Resolve the PMEmo root directory, handling nested PMEmo2019 subdir."""
    nested = os.path.join(data_dir, "PMEmo2019")
    return nested if os.path.isdir(nested) else data_dir


def pmemo_present(data_dir: str) -> bool:
    """True if PMEmo static annotations CSV and at least one chorus mp3 exist."""
    root = _resolve_pmemo_root(data_dir)
    ann = os.path.join(root, "annotations", "static_annotations.csv")
    audio = glob.glob(os.path.join(root, "chorus", "*.mp3"))
    return os.path.exists(ann) and bool(audio)


def mtat_present(data_dir: str) -> bool:
    """True if the MTAT clip-info CSV and at least one audio mp3 exist."""
    csv = os.path.join(data_dir, "clip_info_final.csv")
    audio = glob.glob(os.path.join(data_dir, "audio", "**", "*.mp3"), recursive=True)
    return os.path.exists(csv) and bool(audio)


DEAM_AUDIO_URL = "https://cvml.unige.ch/databases/DEAM/DEAM_audio.zip"
DEAM_ANNOTATIONS_URL = "https://cvml.unige.ch/databases/DEAM/DEAM_Annotations.zip"
PMEMO_DRIVE_URL = "https://drive.google.com/drive/folders/1qDk6hZDGVlVXgckjLq9LvXLZ9EgK9gw0"
MTAT_CSV_MIRRORS = (
    "https://mirg.city.ac.uk/datasets/magnatagatune",
    "http://mi.soi.city.ac.uk/datasets/magnatagatune",
)
MTAT_CSV_FILES = ("comparisons_final.csv", "clip_info_final.csv")
MTAT_MP3_PARTS = ("mp3.zip.001", "mp3.zip.002", "mp3.zip.003")


def _download_file(url: str, dest: str) -> None:
    """Stream a URL to a local file, raising DatasetDownloadError on failure."""
    try:
        urllib.request.urlretrieve(url, dest)  # noqa: S310 — hardcoded https dataset URL
    except Exception as err:
        raise DatasetDownloadError(f"download failed for {url}: {err}") from err


def _extract_zip(zip_path: str, dest_dir: str) -> None:
    """Extract a zip archive into dest_dir, raising DatasetDownloadError on failure."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
    except Exception as err:
        raise DatasetDownloadError(f"extract failed for {zip_path}: {err}") from err


def download_deam(data_dir: str) -> None:
    """Download + extract DEAM audio and annotations into data_dir (stdlib only)."""
    os.makedirs(data_dir, exist_ok=True)
    audio_zip = os.path.join(data_dir, "DEAM_audio.zip")
    ann_zip = os.path.join(data_dir, "DEAM_Annotations.zip")
    print(f"DEAM: downloading audio (~1.3 GB) from {DEAM_AUDIO_URL}", flush=True)
    _download_file(DEAM_AUDIO_URL, audio_zip)
    print(f"DEAM: downloading annotations from {DEAM_ANNOTATIONS_URL}", flush=True)
    _download_file(DEAM_ANNOTATIONS_URL, ann_zip)
    print("DEAM: extracting audio -> MEMD_audio/ ...", flush=True)
    _extract_zip(audio_zip, data_dir)
    print("DEAM: extracting annotations -> annotations/ ...", flush=True)
    _extract_zip(ann_zip, data_dir)
    os.remove(audio_zip)
    os.remove(ann_zip)


JAMENDO_REPO = "https://github.com/MTG/mtg-jamendo-dataset"


def _run(cmd: list[str]) -> None:
    """Run a subprocess (streaming output), raising DatasetDownloadError on failure."""
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as err:
        raise DatasetDownloadError(f"command not found: {cmd[0]} ({err})") from err
    except subprocess.CalledProcessError as err:
        raise DatasetDownloadError(
            f"command failed (exit {err.returncode}): {' '.join(cmd)}"
        ) from err


def _run_with_retries(cmd: list[str], attempts: int = 4) -> None:
    """Run `_run(cmd)`, retrying on DatasetDownloadError (MTG download.py resumes).

    Each retry re-invokes the command, which skips already-downloaded shards, so
    transient network drops during the ~46 GB pull are recovered automatically.
    """
    last: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            _run(cmd)
            return
        except DatasetDownloadError as err:
            last = err
            print(f"download attempt {i}/{attempts} failed: {err}; retrying...", flush=True)
            time.sleep(5)
    raise DatasetDownloadError(f"download failed after {attempts} attempts: {last}") from last


def _extract_tars(audio_dir: str) -> None:
    """Extract and remove any *.tar shards under audio_dir (audio-low)."""
    tars = sorted(glob.glob(os.path.join(audio_dir, "*.tar")))
    for i, tar_path in enumerate(tars, 1):
        print(
            f"Jamendo: extracting shard {i}/{len(tars)}: {os.path.basename(tar_path)}",
            flush=True,
        )
        try:
            with tarfile.open(tar_path) as tf:
                tf.extractall(audio_dir, filter="data")
            os.remove(tar_path)
        except Exception as err:
            raise DatasetDownloadError(f"tar extract failed for {tar_path}: {err}") from err


def download_jamendo(data_dir: str) -> None:
    """Clone the MTG repo, download audio-low shards, and extract them into data_dir/audio."""
    clone_dir = os.path.join(data_dir, "mtg-jamendo-dataset")
    audio_dir = os.path.join(data_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    if not os.path.exists(clone_dir):
        print(f"Jamendo: cloning {JAMENDO_REPO} ...", flush=True)
        _run(["git", "clone", "--depth", "1", JAMENDO_REPO, clone_dir])
    download_py = os.path.join(clone_dir, "scripts", "download", "download.py")
    print("Jamendo: downloading audio-low (~46 GB) via MTG download.py ...", flush=True)
    _run_with_retries([
        "python", download_py,
        "--dataset", "autotagging_moodtheme",
        "--type", "audio-low",
        "--from", "mtg-fast",
        audio_dir,
    ])
    _extract_tars(audio_dir)


def download_pmemo(data_dir: str) -> None:
    """Download the PMEmo Google-Drive folder (PMEmo2019.zip) and extract it.

    The Drive folder holds exactly PMEmo2019.zip + README.txt; gdown's folder
    download handles those two entries (well under its listing cap). Retried on
    failure (Drive rate-limits).
    """
    import gdown  # noqa: PLC0415

    os.makedirs(data_dir, exist_ok=True)
    last: Exception | None = None
    for i in range(1, 4):
        try:
            gdown.download_folder(url=PMEMO_DRIVE_URL, output=data_dir, quiet=False)
            break
        except Exception as err:  # noqa: BLE001 — retry transient Drive failures
            last = err
            print(f"PMEmo download attempt {i}/3 failed: {err}; retrying...", flush=True)
            time.sleep(5)
    else:
        raise DatasetDownloadError(f"PMEmo download failed after 3 attempts: {last}") from last

    zip_path = os.path.join(data_dir, "PMEmo2019.zip")
    if not os.path.exists(zip_path):
        raise DatasetDownloadError(f"PMEmo2019.zip not found at {zip_path} after download")
    print("PMEmo: extracting PMEmo2019.zip ...", flush=True)
    _extract_zip(zip_path, data_dir)


def _download_first_available(filename: str, dest: str) -> None:
    """Download filename from the first MTAT mirror that serves it."""
    last: Exception | None = None
    for base in MTAT_CSV_MIRRORS:
        try:
            _download_file(f"{base}/{filename}", dest)
            return
        except DatasetDownloadError as err:
            last = err
    raise DatasetDownloadError(f"MTAT: all mirrors failed for {filename}: {last}") from last


def download_mtat(data_dir: str) -> None:
    """Download MTAT CSVs and the 3-part mp3 archive, then concat + extract audio."""
    os.makedirs(data_dir, exist_ok=True)
    for csv_name in MTAT_CSV_FILES:
        print(f"MTAT: downloading {csv_name} ...", flush=True)
        _download_first_available(csv_name, os.path.join(data_dir, csv_name))

    audio_dir = os.path.join(data_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    part_paths = []
    for part in MTAT_MP3_PARTS:
        dest = os.path.join(data_dir, part)
        print(f"MTAT: downloading {part} (~1 GB) ...", flush=True)
        _download_first_available(part, dest)
        part_paths.append(dest)

    merged = os.path.join(data_dir, "mp3_all.zip")
    print("MTAT: concatenating mp3 parts ...", flush=True)
    with open(merged, "wb") as out:
        for p in part_paths:
            with open(p, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    out.write(chunk)
    print("MTAT: extracting audio ...", flush=True)
    _extract_zip(merged, audio_dir)
    os.remove(merged)
    for p in part_paths:
        os.remove(p)


def ensure_dataset(dataset: str, data_dir: str) -> None:
    """Download `dataset` into `data_dir` if not already present; fail loudly on errors.

    Idempotent: present -> skip. After downloading, re-checks presence and raises
    DatasetDownloadError if the data still isn't detected.
    """
    checks = {"deam": deam_present, "jamendo": jamendo_present, "pmemo": pmemo_present, "mtat": mtat_present}
    downloaders = {"deam": download_deam, "jamendo": download_jamendo, "pmemo": download_pmemo, "mtat": download_mtat}
    if dataset not in checks:
        raise DatasetDownloadError(f"no downloader for dataset {dataset!r}")
    if checks[dataset](data_dir):
        print(f"{dataset}: present at {data_dir}, skipping download", flush=True)
        return
    print(f"{dataset}: not found at {data_dir}; downloading...", flush=True)
    downloaders[dataset](data_dir)
    if not checks[dataset](data_dir):
        raise DatasetDownloadError(
            f"{dataset}: download ran but data still not detected at {data_dir}"
        )
