#!/usr/bin/env bash
# build-local.sh — Local build without GitHub Actions
# Usage: ./scripts/build-local.sh [cuda12|cuda11|cuda13|all] [OLLAMA_VERSION]
#
# Examples:
#   ./scripts/build-local.sh cuda12 v0.9.0
#   ./scripts/build-local.sh all latest
#   ./scripts/build-local.sh cuda11

set -euo pipefail

TARGET="${1:-all}"
VERSION="${2:-latest}"
if [[ "${ADAPTIVE_GPU:-OFF}" == ON ]]; then
  VERSION="${2:-v0.40.22}"
fi
JOBS="${JOBS:-$(nproc)}"
if [[ "${ADAPTIVE_GPU:-OFF}" == ON ]]; then
  REGISTRY="${ADAPTIVE_IMAGE:-ollama-perf}"
else
  OWNER="${GITHUB_OWNER:-$(git config user.name | tr '[:upper:]' '[:lower:]' | tr ' ' '-')}"
  REGISTRY="ghcr.io/${OWNER}/ollama-legacy"
fi

if [ "$VERSION" = "latest" ]; then
  VERSION=$(curl -sf https://api.github.com/repos/ollama/ollama/releases/latest | jq -r '.tag_name')
  echo "→ Latest Ollama version: $VERSION"
fi

SHORT="${VERSION#v}"

build_variant() {
  local variant=$1 bonsai=OFF
  local options=()
  if [[ "${ADAPTIVE_GPU:-OFF}" == ON ]]; then
    if [[ "$variant" != cuda11-kepler ]]; then bonsai=ON; fi
    options+=(--build-arg ADAPTIVE_GPU=ON --build-arg BONSAI="$bonsai" --build-arg GGML_CUDA_FA=ON)
  else
    options+=(-t "${REGISTRY}:${variant}-latest")
  fi
  echo "=== Building $variant ($VERSION) ==="
  docker build \
    -f "dockerfiles/Dockerfile.$variant" \
    --build-arg OLLAMA_VERSION="$VERSION" \
    --build-arg JOBS="$JOBS" \
    "${options[@]}" -t "${REGISTRY}:${variant}-${SHORT}" .
}

case "$TARGET" in
  cuda12) build_variant cuda12-maxwell ;;
  cuda11) build_variant cuda11-kepler ;;
  cuda13) build_variant cuda13-ampere ;;
  all)
    build_variant cuda12-maxwell
    build_variant cuda11-kepler
    if [[ "${ADAPTIVE_GPU:-OFF}" == ON ]]; then build_variant cuda13-ampere; fi ;;
  *) echo "Unknown target: $TARGET (cuda11|cuda12|cuda13|all)"; exit 1 ;;
esac

echo ""
echo "Images:"
docker images "${REGISTRY}" --format "  {{.Repository}}:{{.Tag}}"
