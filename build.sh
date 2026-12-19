#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the Mistral5-Nano-DGX-Spark image.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: ./build.sh [docker build options...]

Builds the image tagged $IMAGE (override with IMAGE=...) on top of the pinned
vLLM nightly base image $BASE_IMAGE (override with BASE_IMAGE=...).

Examples:
  ./build.sh
  ./build.sh --no-cache
  IMAGE=mistral5-nano-dgx-spark:dev ./build.sh
EOF
}

BUILD_ARGS=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    *) BUILD_ARGS+=("$arg") ;;
  esac
done

command -v docker >/dev/null 2>&1 || die "docker is not installed or not in PATH"
[[ -f Dockerfile ]] || die "Dockerfile not found in $REPO_DIR"
[[ -f patches/mistral5-nano-bbeefbde4.patch ]] || die "patch missing: patches/mistral5-nano-bbeefbde4.patch"

log "Building $IMAGE"
log "Base: $BASE_IMAGE"
docker build "${BUILD_ARGS[@]}" --build-arg BASE="$BASE_IMAGE" -t "$IMAGE" -f Dockerfile .
log "Built $IMAGE"
