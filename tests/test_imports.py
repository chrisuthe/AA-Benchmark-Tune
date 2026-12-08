def test_server_scoring_imports():
    # Proves the editable server install is wired up and score_scalars is present.
    from music_assistant.providers.sonic_analysis.clap_prompts import score_scalars
    assert callable(score_scalars)


def test_window_planner_imports():
    from music_assistant.providers.sonic_analysis import compute_clap_target_starts
    assert callable(compute_clap_target_starts)
