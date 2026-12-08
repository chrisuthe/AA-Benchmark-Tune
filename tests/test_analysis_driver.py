import asyncio

from music_assistant.models.audio_analysis import AudioAnalysisData

import aa_benchmark.analysis_driver as drv


def test_build_mock_mass_exposes_capture_surface():
    mass = drv.build_mock_mass()
    # the attributes the real providers touch must exist and not raise
    mass.streams.audio_analysis.ensure_inference_runtime_configured()
    assert mass.streams.audio_analysis.set_audio_analysis is not None


def test_analyze_clip_runs_lifecycle_and_captures(monkeypatch, tmp_path):
    # a fake provider that records lifecycle calls and "finalizes" an AudioAnalysisData
    class FakeProvider:
        def __init__(self, domain, bpm):
            self.domain = domain
            self._bpm = bpm
            self.mass = None
            self.calls = []

        async def start_analysis(self, session_id, streamdetails, audio_format):
            self.calls.append("start")
            return True

        async def process_pcm_chunk(self, session_id, pcm):
            self.calls.append("chunk")

        async def finalize(self, session_id):
            self.calls.append("finalize")
            await self.mass.streams.audio_analysis.set_audio_analysis(
                item_id="x", provider_instance_id_or_domain="mtat",
                aa_provider_domain=self.domain,
                analysis=AudioAnalysisData(bpm=self._bpm),
            )

    monkeypatch.setattr(drv, "decode_pcm_chunks", lambda p, **k: [b"\x00\x00\x00\x00"])
    mass = drv.build_mock_mass()
    p1 = FakeProvider("sonic_analysis", None); p1.mass = mass
    p2 = FakeProvider("smart_fades", 120.0); p2.mass = mass
    providers = {"sonic_analysis": p1, "smart_fades": p2}

    out = asyncio.run(drv.analyze_clip(providers, mass, "x", str(tmp_path / "x.mp3")))
    assert out["smart_fades"].bpm == 120.0
    assert "finalize" in p1.calls and "chunk" in p1.calls
