# syntax=docker/dockerfile:1
ARG BASE_IMAGE_VERSION=latest
FROM ghcr.io/music-assistant/base:${BASE_IMAGE_VERSION}

# uv for fast installs (matches the server's own build)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV VIRTUAL_ENV=/app/venv
RUN uv venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Install the MA server (production CLAP path incl. score_scalars) from a git ref.
# hass-client is a server runtime dep declared in the server's requirements_all.txt
# (not its pyproject.toml), so installing the server package alone misses it. The
# sonic_analysis import chain needs it. Pin matches the server's requirements_all.txt.
ARG SERVER_REPO=https://github.com/chrisuthe/server.git
ARG SERVER_REF=feat/clap-score-scalars-extraction
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 --branch "$SERVER_REF" "$SERVER_REPO" /tmp/server \
    && uv pip install --index-strategy unsafe-best-match /tmp/server \
    && uv pip install --index-strategy unsafe-best-match "hass-client==1.2.3" \
    && rm -rf /tmp/server
RUN uv pip install gdown

# Install the harness (+ dev extras so the build can self-test).
WORKDIR /app/aa-benchmark
COPY pyproject.toml ./
COPY aa_benchmark ./aa_benchmark
COPY eval_clap_scalars.py ./
COPY tests ./tests
RUN uv pip install --index-strategy unsafe-best-match ".[dev]"

# Self-test the build (gated CLAP integration tests skip without RUN_CLAP_INTEGRATION).
RUN python -m pytest -q

# Bake the CLAP audio-encoder weights so runs need no network.
RUN python -c "from aa_benchmark.scoring import ClapScorer; ClapScorer()"
# Bake the LAION CLAP weights too, so --model clap-laion runs are network-free.
RUN python -c "from aa_benchmark.scoring_clap_laion import ClapLaionScorer; ClapLaionScorer()"

VOLUME ["/data", "/out"]
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
