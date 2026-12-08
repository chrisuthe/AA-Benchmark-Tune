import numpy as np
import soundfile as sf

from aa_benchmark.pcm import decode_pcm_chunks


def test_decode_pcm_chunks_shape(tmp_path):
    sr = 44100
    tone = (0.1 * np.sin(2 * np.pi * 220 * np.linspace(0, 2.5, int(2.5 * sr)))).astype("float32")
    wav = tmp_path / "t.wav"
    sf.write(wav, tone, sr)  # mono source

    chunks = decode_pcm_chunks(str(wav), sample_rate=44100, channels=2)
    full = b"".join(chunks)
    # 2.5s stereo float32 -> 2.5 * 44100 * 2 * 4 bytes (allow ffmpeg's +/- a frame)
    expected = int(2.5 * 44100) * 2 * 4
    assert abs(len(full) - expected) < (44100 * 2 * 4)  # within 1s tolerance
    # every chunk but the last is exactly one second
    one_sec = 44100 * 2 * 4
    assert all(len(c) == one_sec for c in chunks[:-1])
    assert 0 < len(chunks[-1]) <= one_sec
