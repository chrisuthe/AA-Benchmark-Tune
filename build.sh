#!/bin/sh
set -e
TAG="${1:-aa-benchmark:latest}"
docker build \
  --build-arg SERVER_REF="${SERVER_REF:-feat/clap-score-scalars-extraction}" \
  --build-arg BASE_IMAGE_VERSION="${BASE_IMAGE_VERSION:-latest}" \
  -t "$TAG" .
echo "Built $TAG"
echo "Push with: docker push $TAG"
