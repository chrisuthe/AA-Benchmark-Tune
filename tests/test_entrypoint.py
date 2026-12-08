import pytest

from aa_benchmark.entrypoint import build_argv_from_env


def test_build_argv_minimal_defaults():
    argv = build_argv_from_env({"DATASET": "deam", "RUN_TS": "20260617-120000"})
    assert argv == [
        "--dataset", "deam",
        "--data-dir", "/data/deam",
        "--out", "/out/deam-msclap-20260617-120000",
        "--preset", "balanced",
        "--model", "msclap",
        "--download-if-missing",
    ]


def test_build_argv_overrides_and_options():
    env = {
        "DATASET": "jamendo",
        "DATA_DIR": "/data/jamendo",
        "OUT_DIR": "/out/custom",
        "WORKERS": "32",
        "THREADS_PER_WORKER": "2",
        "LIMIT": "100",
        "PRESET": "thorough",
        "DEAM_SPLIT": "fullsongs",
        "TSV": "/data/jamendo/x.tsv",
    }
    argv = build_argv_from_env(env)
    assert argv[:4] == ["--dataset", "jamendo", "--data-dir", "/data/jamendo"]
    assert "--out" in argv and "/out/custom" in argv
    assert "--workers" in argv and "32" in argv
    assert "--threads-per-worker" in argv and "2" in argv
    assert "--limit" in argv and "100" in argv
    assert "--preset" in argv and "thorough" in argv
    assert "--deam-split" in argv and "fullsongs" in argv
    assert "--tsv" in argv and "/data/jamendo/x.tsv" in argv


def test_build_argv_requires_dataset():
    with pytest.raises(SystemExit):
        build_argv_from_env({})


def test_build_argv_download_on_by_default():
    argv = build_argv_from_env({"DATASET": "deam", "RUN_TS": "t"})
    assert "--download-if-missing" in argv


def test_build_argv_download_opt_out():
    argv = build_argv_from_env({"DATASET": "deam", "DOWNLOAD_IF_MISSING": "0"})
    assert "--download-if-missing" not in argv


def test_build_argv_model_default_msclap_in_outdir():
    argv = build_argv_from_env({"DATASET": "deam", "RUN_TS": "t"})
    assert "--model" in argv
    mi = argv.index("--model")
    assert argv[mi + 1] == "msclap"
    oi = argv.index("--out")
    assert argv[oi + 1] == "/out/deam-msclap-t"


def test_build_argv_model_clap_laion():
    argv = build_argv_from_env({"DATASET": "jamendo", "MODEL": "clap-laion", "RUN_TS": "t"})
    mi = argv.index("--model")
    assert argv[mi + 1] == "clap-laion"
    oi = argv.index("--out")
    assert argv[oi + 1] == "/out/jamendo-clap-laion-t"


def test_build_argv_pmemo_dataset():
    argv = build_argv_from_env({"DATASET": "pmemo", "RUN_TS": "20260618-120000"})
    assert "--dataset" in argv and argv[argv.index("--dataset") + 1] == "pmemo"
    assert "/out/pmemo-msclap-20260618-120000" in argv
    assert argv[argv.index("--data-dir") + 1] == "/data/pmemo"
