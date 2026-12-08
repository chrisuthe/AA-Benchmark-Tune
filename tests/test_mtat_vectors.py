import numpy as np
from music_assistant.models.audio_analysis import AudioAnalysisData

from aa_benchmark.mtat_vectors import load_vectors, merge_analysis, save_vectors


def test_merge_prefers_sonic_analysis_on_conflict():
    rms_sa = np.ones(1800, dtype=np.float32)
    rms_sf = np.zeros(1800, dtype=np.float32)
    results = {
        "sonic_analysis": AudioAnalysisData(energy=0.5, rms_energy=rms_sa),
        "smart_fades": AudioAnalysisData(bpm=120.0, key="C", mode="major", rms_energy=rms_sf),
    }
    merged = merge_analysis(results)
    assert merged.bpm == 120.0 and merged.key == "C"   # smart_fades-only fields kept
    assert merged.energy == 0.5                          # sonic_analysis field kept
    assert np.allclose(merged.rms_energy, rms_sa)        # conflict -> sonic_analysis wins


def test_vector_cache_round_trips(tmp_path):
    p = str(tmp_path / "v.npz")
    clip_ids = ["10", "20"]
    vecs = np.arange(36, dtype=np.float32).reshape(2, 18)
    save_vectors(p, clip_ids, vecs, "k1")
    got = load_vectors(p, "k1")
    assert got is not None
    ids2, v2 = got
    assert ids2 == clip_ids and np.allclose(v2, vecs)
    assert load_vectors(p, "k2") is None  # key mismatch


import os as _os

import pytest


@pytest.mark.skipif(
    _os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP + smart_fades models; needs MTAT audio)",
)
def test_analyze_one_mtat_clip_full_vector():
    import asyncio

    from music_assistant.providers.sonic_similarity.vectors import assemble_vector

    from aa_benchmark.analysis_driver import analyze_clip, build_mock_mass, make_providers
    from aa_benchmark.datasets.mtat import load_clip_paths, load_mtat_triplets, triplet_clip_ids
    from aa_benchmark.mtat_vectors import merge_analysis

    data_dir = _os.path.expanduser("~/aa-data/mtat")
    paths = load_clip_paths(data_dir)
    triplets = load_mtat_triplets(data_dir)
    clip_id = triplet_clip_ids(triplets)[0]
    audio_path = _os.path.join(data_dir, "audio", paths[clip_id])

    async def _run():
        mass = build_mock_mass()
        providers = await make_providers(mass)
        return await analyze_clip(providers, mass, clip_id, audio_path)

    results = asyncio.run(_run())
    # both providers populated their signature fields
    assert results["smart_fades"] is not None and results["smart_fades"].bpm is not None
    assert results["smart_fades"].key is not None
    assert results["sonic_analysis"] is not None and results["sonic_analysis"].arousal is not None

    merged = merge_analysis(results)
    vec = assemble_vector(merged)
    assert vec is not None and len(vec) == 18
    import math
    assert all(isinstance(x, float) and not math.isnan(x) for x in vec)
