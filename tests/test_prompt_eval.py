import numpy as np
import torch

from aa_benchmark.prompt_eval import AROUSAL_CONFIGS, build_centroid, score_margins


class StubModel:
    """Minimal CLAP stand-in: text embeddings are looked up; similarity is the
    production formula without logit_scale (scale is a positive constant → rank-safe)."""

    def __init__(self, table):
        self._table = table  # prompt -> list[float]

    def get_text_embeddings(self, prompts):
        return torch.tensor([self._table[p] for p in prompts], dtype=torch.float32)

    def compute_similarity(self, audio, text):
        a = audio / audio.norm(dim=-1, keepdim=True)
        t = text / text.norm(dim=-1, keepdim=True)
        return (t @ a.T).T  # (n_audio, n_text)


def test_build_centroid_single_prompt_is_normalized_vector():
    m = StubModel({"p": [3.0, 4.0]})
    c = build_centroid(m, ["p"])
    assert np.allclose(c, [0.6, 0.8])  # 3-4-5 normalized


def test_build_centroid_averages_then_normalizes():
    m = StubModel({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    c = build_centroid(m, ["a", "b"])
    assert np.allclose(c, [np.sqrt(0.5), np.sqrt(0.5)])


def test_score_margins_orders_clips():
    # pos points +x, neg points +y; a clip whose window points +x scores high.
    m = StubModel({})
    pos = np.array([1.0, 0.0], dtype=np.float32)
    neg = np.array([0.0, 1.0], dtype=np.float32)
    windows_by_clip = [
        np.array([[1.0, 0.0]], dtype=np.float32),   # aligned with pos -> high margin
        np.array([[0.0, 1.0]], dtype=np.float32),   # aligned with neg -> low margin
        np.array([[1.0, 1.0]], dtype=np.float32),   # neutral -> middle
    ]
    scores = score_margins(m, windows_by_clip, pos, neg)
    assert scores[0] > scores[2] > scores[1]


def test_current_config_sourced_from_server_pairs():
    from music_assistant.providers.sonic_analysis.clap_prompts import SCALAR_PROMPT_PAIRS

    pos, neg = AROUSAL_CONFIGS["current"]
    assert pos == [SCALAR_PROMPT_PAIRS["arousal"][0]]
    assert neg == [SCALAR_PROMPT_PAIRS["arousal"][1]]


import json

from aa_benchmark.prompt_eval import evaluate_configs, write_prompt_report


def test_evaluate_configs_ranks_better_config_first():
    m = StubModel({"hi": [1.0, 0.0], "lo": [0.0, 1.0], "bad": [1.0, 1.0]})
    # clips: arousal increases with +x alignment
    windows_by_clip = [
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[0.7, 0.3]], dtype=np.float32),
        np.array([[0.3, 0.7]], dtype=np.float32),
        np.array([[0.0, 1.0]], dtype=np.float32),
    ]
    arousal = np.array([1.0, 0.7, 0.3, 0.0], dtype=np.float32)
    configs = {
        "good": (["hi"], ["lo"]),       # aligned with the truth direction
        "useless": (["bad"], ["bad"]),  # zero margin everywhere
    }
    res = evaluate_configs(m, windows_by_clip, arousal, configs)
    assert [r["name"] for r in res][0] == "good"
    assert res[0]["spearman"] > 0.9
    assert res[0]["n_pos"] == 1


def test_write_prompt_report_emits_files(tmp_path):
    results = [
        {"name": "ensemble", "spearman": 0.66, "pearson": 0.65, "n_pos": 8, "n_neg": 8},
        {"name": "current", "spearman": 0.544, "pearson": 0.535, "n_pos": 1, "n_neg": 1},
    ]
    write_prompt_report(results, str(tmp_path))
    loaded = json.loads((tmp_path / "results.json").read_text())
    assert loaded[0]["name"] == "ensemble"
    md = (tmp_path / "leaderboard.md").read_text()
    assert "ensemble" in md and "0.660" in md
    assert "0.785" in md            # probe ceiling reference
    assert "in-distribution" in md.lower()


import os as _os

import pytest


@pytest.mark.skipif(
    _os.environ.get("RUN_CLAP_INTEGRATION") != "1",
    reason="set RUN_CLAP_INTEGRATION=1 to run (loads CLAP)",
)
def test_evaluate_configs_real_model_runs(tmp_path):
    import numpy as np
    import soundfile as sf

    from aa_benchmark.embeddings import ClapEmbedder
    from aa_benchmark.prompt_eval import AROUSAL_CONFIGS, evaluate_configs
    from music_assistant.providers.sonic_analysis.vendored_clap import CLAP

    sr = 44100
    embedder = ClapEmbedder()
    windows_by_clip = []
    for freq in (110, 220, 440, 880):
        tone = (0.2 * np.sin(2 * np.pi * freq * np.linspace(0, 20, 20 * sr))).astype("float32")
        wav = tmp_path / f"t{freq}.wav"
        sf.write(wav, tone, sr)
        windows_by_clip.append(np.stack(embedder.embed_clip_windows(str(wav), preset_n=2)))
    arousal = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float32)

    text_model = CLAP(version="2023", use_cuda=False, text_enabled=True)
    res = evaluate_configs(text_model, windows_by_clip, arousal,
                           {"current": AROUSAL_CONFIGS["current"], "ensemble": AROUSAL_CONFIGS["ensemble"]})
    assert {r["name"] for r in res} == {"current", "ensemble"}
    assert all(np.isfinite(r["spearman"]) for r in res)
