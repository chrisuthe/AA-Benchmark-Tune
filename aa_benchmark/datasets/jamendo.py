"""Loader for MTG-Jamendo: joins downloaded audio with the master tag file.

Tag -> scalar mapping (see design spec):
  danceability    : positive if any DANCE_MOODS tag present; negative if the
                    track has some mood/theme tag but none of them.
  instrumentalness: among tracks with >=1 instrument tag, positive if no
                    'instrument---voice', negative if voice present.
  acousticness    : among tracks with >=1 instrument tag, positive if
                    'instrument---acousticguitar' present, else negative
                    (weak signal; flagged low-coverage downstream).
None means the track is not eligible to score that scalar.
"""

from __future__ import annotations

import csv
import os
from collections import namedtuple

JamendoRow = namedtuple("JamendoRow", ["track_id", "audio_path", "labels"])

DANCE_MOODS = {"mood/theme---party", "mood/theme---energetic", "mood/theme---groovy"}
VOICE_TAG = "instrument---voice"
ACOUSTIC_TAG = "instrument---acousticguitar"


def _label_danceability(tags: set[str]) -> int | None:
    has_mood = any(t.startswith("mood/theme---") for t in tags)
    if tags & DANCE_MOODS:
        return 1
    return 0 if has_mood else None


def _label_instrumentalness(tags: set[str]) -> int | None:
    has_instrument = any(t.startswith("instrument---") for t in tags)
    if not has_instrument:
        return None
    return 0 if VOICE_TAG in tags else 1


def _label_acousticness(tags: set[str]) -> int | None:
    has_instrument = any(t.startswith("instrument---") for t in tags)
    if not has_instrument:
        return None
    return 1 if ACOUSTIC_TAG in tags else 0


def _resolve_audio(audio_dir: str, rel_path: str) -> str | None:
    direct = os.path.join(audio_dir, rel_path)
    if os.path.exists(direct):
        return direct
    if rel_path.endswith(".mp3"):
        low = os.path.join(audio_dir, rel_path[:-4] + ".low.mp3")
        if os.path.exists(low):
            return low
    return None


def load_jamendo(audio_dir: str, tsv_path: str) -> list[JamendoRow]:
    """Return JamendoRow entries for tracks present in both the TSV and on disk.

    :param audio_dir: directory containing the foldered audio (``<NN>/<id>.mp3``).
    :param tsv_path: path to the master ``autotagging.tsv`` tag file.
    """
    rows: list[JamendoRow] = []
    with open(tsv_path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise FileNotFoundError(f"Empty Jamendo TSV: {tsv_path!r}")
        for fields in reader:
            if len(fields) < 5:
                continue
            track_id = fields[0]
            rel_path = fields[3]
            tags = {t for t in fields[5:] if t}
            audio_path = _resolve_audio(audio_dir, rel_path)
            if audio_path is None:
                continue
            labels = {
                "danceability": _label_danceability(tags),
                "instrumentalness": _label_instrumentalness(tags),
                "acousticness": _label_acousticness(tags),
            }
            rows.append(JamendoRow(track_id=track_id, audio_path=audio_path, labels=labels))
    return rows
