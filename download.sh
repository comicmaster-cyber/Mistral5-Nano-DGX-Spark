#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the Mistral 5 Nano checkpoint into MODEL_DIR (default ~/models/mistral5-nano).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: ./download.sh

Downloads mistralai/NemoChonk-Nano-95B-A7B-Preview (~58.94 GiB) into
$MODEL_DIR (override with MODEL_DIR=...).

Requires the Hugging Face CLI (hf) from huggingface_hub>=0.30:
  pip install -U "huggingface_hub[cli]"

The checkpoint is not included in this repository or Docker image. By
downloading it you agree to the Mistral 5 Ecosystem Open-Weight License.
EOF
}

case "${1:-}" in -h|--help) usage; exit 0 ;; esac

mkdir -p "$MODEL_DIR"

HF_BIN="${HF_BIN:-}"
if [[ -z "$HF_BIN" ]]; then
  if command -v hf >/dev/null 2>&1; then
    HF_BIN="$(command -v hf)"
  elif [[ -x "$REPO_DIR/.venv/bin/hf" ]]; then
    HF_BIN="$REPO_DIR/.venv/bin/hf"
  else
    die "hf CLI not found. Install it with: pip install -U \"huggingface_hub[cli]\" (or set HF_BIN=/path/to/hf)"
  fi
fi

log "Downloading $MODEL_ID"
log "Destination: $MODEL_DIR"
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}" \
  "$HF_BIN" download "$MODEL_ID" --local-dir "$MODEL_DIR"
log "Model ready in $MODEL_DIR"
