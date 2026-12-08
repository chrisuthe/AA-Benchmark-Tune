#!/bin/sh
set -e
# Timestamp this run so OUT_DIR defaults don't collide across recreations.
export RUN_TS="$(date +%Y%m%d-%H%M%S)"
exec python -m aa_benchmark.entrypoint
