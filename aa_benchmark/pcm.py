"""Decode an audio file to interleaved float32 PCM chunks via ffmpeg.

Matches the format the AA providers are driven with in the server tests:
PCM_F32LE, 44100 Hz, stereo, 1-second chunks.
"""

from __future__ import annotations

import subprocess


def decode_pcm_chunks(
    audio_path: str, sample_rate: int = 44100, channels: int = 2
) -> list[bytes]:
    """Return the clip as 1-second interleaved float32 PCM chunks."""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", audio_path,
            "-ar", str(sample_rate), "-ac", str(channels),
            "-f", "f32le", "-",
        ],
        capture_output=True,
        check=True,
    )
    pcm = proc.stdout
    chunk_size = sample_rate * channels * 4  # 1 second of f32le
    return [pcm[i : i + chunk_size] for i in range(0, len(pcm), chunk_size)] or [b""]
