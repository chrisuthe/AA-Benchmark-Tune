"""Container entrypoint: translate env vars into eval_clap_scalars CLI args and run."""

from __future__ import annotations

import os
import sys


def build_argv_from_env(env: dict[str, str]) -> list[str]:
    """Map DATASET/DATA_DIR/... env vars to an eval_clap_scalars argv list.

    Raises SystemExit if DATASET is missing.
    """
    dataset = env.get("DATASET")
    if not dataset:
        raise SystemExit("DATASET env var is required (deam/jamendo/pmemo)")
    model = env.get("MODEL", "msclap")
    argv = ["--dataset", dataset]
    argv += ["--data-dir", env.get("DATA_DIR") or f"/data/{dataset}"]
    out_dir = env.get("OUT_DIR") or f"/out/{dataset}-{model}-{env.get('RUN_TS', 'run')}"
    argv += ["--out", out_dir]
    if env.get("WORKERS"):
        argv += ["--workers", env["WORKERS"]]
    if env.get("THREADS_PER_WORKER"):
        argv += ["--threads-per-worker", env["THREADS_PER_WORKER"]]
    argv += ["--preset", env.get("PRESET", "balanced")]
    argv += ["--model", model]
    if env.get("LIMIT"):
        argv += ["--limit", env["LIMIT"]]
    if env.get("DEAM_SPLIT"):
        argv += ["--deam-split", env["DEAM_SPLIT"]]
    if env.get("TSV"):
        argv += ["--tsv", env["TSV"]]
    if env.get("DOWNLOAD_IF_MISSING", "1").lower() not in ("0", "false", "no"):
        argv += ["--download-if-missing"]
    return argv


def main() -> int:
    """Build argv from the process environment and run the eval."""
    from eval_clap_scalars import main as eval_main  # noqa: PLC0415

    return eval_main(build_argv_from_env(dict(os.environ)))


if __name__ == "__main__":
    sys.exit(main())
