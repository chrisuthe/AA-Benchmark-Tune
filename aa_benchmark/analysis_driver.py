"""Drive the real sonic_analysis + smart_fades AA providers offline.

Mirrors the server's own provider tests: a mock MusicAssistant, the lifecycle
start_analysis -> process_pcm_chunk -> finalize, capturing the AudioAnalysisData
each provider hands to set_audio_analysis. No MA server/DB/library.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

from aa_benchmark.pcm import decode_pcm_chunks

PCM_SAMPLE_RATE = 44100
PCM_CHANNELS = 2


def build_mock_mass() -> Mock:
    """Return a mock MusicAssistant exposing only what the AA providers touch."""
    mass = Mock()
    mass.cache = Mock()
    mass.cache.get = AsyncMock(return_value=None)
    mass.cache.set = AsyncMock()
    mass.music = Mock()
    aa = mass.streams.audio_analysis
    aa.set_audio_analysis = AsyncMock()
    aa.get_audio_analysis_version = AsyncMock(return_value=None)
    aa.ensure_inference_runtime_configured = Mock()
    mass.config = Mock()
    mass.config.get = Mock(return_value={})
    # Some provider paths schedule helper coroutines; run them as real tasks.
    mass.create_task = lambda coro, *a, **k: asyncio.ensure_future(coro)
    return mass


def _make_one(provider_cls, domain: str, mass: Mock):
    manifest = Mock()
    manifest.domain = domain
    manifest.name = domain
    config = Mock()
    config.instance_id = f"{domain}_bench"
    config.name = domain
    config.enabled = True
    config.get_value = Mock(return_value="GLOBAL")
    config.values = {}
    return provider_cls(mass, manifest, config, set())


async def make_providers(mass: Mock) -> dict[str, object]:
    """Instantiate + async-init the real sonic_analysis and smart_fades providers."""
    from music_assistant.providers.smart_fades.provider import SmartFadesProvider
    from music_assistant.providers.sonic_analysis import SonicAnalysisProvider

    providers = {
        "sonic_analysis": _make_one(SonicAnalysisProvider, "sonic_analysis", mass),
        "smart_fades": _make_one(SmartFadesProvider, "smart_fades", mass),
    }
    for prov in providers.values():
        await prov.handle_async_init()
    return providers


async def analyze_clip(
    providers: dict[str, object], mass: Mock, clip_id: str, audio_path: str
) -> dict[str, object | None]:
    """Run each provider's lifecycle over the clip; return {domain: AudioAnalysisData|None}."""
    from music_assistant_models.enums import ContentType, MediaType
    from music_assistant_models.media_items import AudioFormat

    audio_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, bit_depth=32,
        sample_rate=PCM_SAMPLE_RATE, channels=PCM_CHANNELS,
    )
    chunks = decode_pcm_chunks(audio_path, sample_rate=PCM_SAMPLE_RATE, channels=PCM_CHANNELS)
    # Real per-clip duration from the decoded PCM (sonic_analysis needs a concrete
    # float for compute_clap_target_starts); correct for any clip length, not just MTAT.
    duration = sum(len(c) for c in chunks) / float(PCM_SAMPLE_RATE * PCM_CHANNELS * 4)

    results: dict[str, object | None] = {}
    for domain, prov in providers.items():
        streamdetails = Mock()
        streamdetails.item_id = clip_id
        streamdetails.provider = "mtat"
        streamdetails.queue_id = "mtat"
        streamdetails.uri = f"mtat://{clip_id}"
        streamdetails.media_type = MediaType.TRACK
        streamdetails.duration = duration
        session_id = f"mtat:mtat:{clip_id}:{domain}"

        mass.streams.audio_analysis.set_audio_analysis.reset_mock()
        await prov.start_analysis(session_id, streamdetails, audio_format)
        for chunk in chunks:
            if chunk:
                await prov.process_pcm_chunk(session_id, chunk)
        await prov.finalize(session_id)

        call = mass.streams.audio_analysis.set_audio_analysis.call_args
        results[domain] = call.kwargs.get("analysis") if call is not None else None
    return results
