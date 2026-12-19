#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start (or restart) the Mistral5-Nano-DGX-Spark server on PORT (default 30000).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: ./start.sh [restart]

Starts container $CONTAINER_NAME from $IMAGE with the model at $MODEL_DIR
mounted read-only at /model. Overrides: source .env or set env variables
listed in .env.example.

Environment shortcuts:
  WAIT=0       do not wait for /v1/models readiness
  WARMUP=0     skip the post-ready warmup request
  DRY_RUN=1    print the docker run command without starting
  QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3  unquantized baseline
EOF
}

MODE="start"
case "${1:-}" in
  restart) MODE="restart"; shift ;;
  -h|--help|help) usage; exit 0 ;;
  start|"") ;;
  *) die "unknown argument: $1 (try --help)" ;;
esac
[[ $# -eq 0 ]] || die "unexpected arguments: $*"

command -v docker >/dev/null 2>&1 || die "docker is not installed or not in PATH"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE not found. Run ./build.sh first."
  [[ -f "$MODEL_DIR/params.json" && -f "$MODEL_DIR/tekken.json" ]] || \
    die "Model checkpoint not found in $MODEL_DIR. Run ./download.sh first (or set MODEL_DIR=...)."
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  if [[ "$MODE" != "restart" ]]; then
    log "$CONTAINER_NAME already exists. Use ./start.sh restart or ./stop.sh."
    exit 0
  fi
  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

mkdir -p "$FLASHINFER_CACHE_DIR" "$TRITON_CACHE_DIR"

MOE_ARGS=()
if [[ "$MOE_BACKEND" != "auto" ]]; then MOE_ARGS=(--moe-backend "$MOE_BACKEND"); fi
BATCH_ARGS=()
if [[ -n "$MAX_BATCHED" ]]; then BATCH_ARGS=(--max-num-batched-tokens "$MAX_BATCHED"); fi
SPEC_ARGS=()
if [[ -n "$SPEC_CONFIG" ]]; then
  SPEC_ARGS=(--speculative-config "$SPEC_CONFIG")
elif [[ -n "$MTP_N" && "$MTP_N" != "0" ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_N}")
fi
KERNEL_ARGS=()
if [[ -n "$KERNEL_CONFIG" ]]; then KERNEL_ARGS=(--kernel-config "$KERNEL_CONFIG"); fi
QUANT_ARGS=()
if [[ -n "$QUANT_CONFIG" ]]; then QUANT_ARGS=(--quantization-config "$QUANT_CONFIG"); fi
LANG_ARGS=()
if [[ "$LANG_ONLY" == "1" ]]; then LANG_ARGS=(--language-model-only); fi

DOCKER_RUN=(docker run -d --name "$CONTAINER_NAME" --restart "$RESTART_POLICY" --gpus all --ipc=host --shm-size 16g
  -p "${PORT}:8000"
  -v "$MODEL_DIR:/model:ro"
  -e HF_HUB_OFFLINE=1
  -v "$FLASHINFER_CACHE_DIR:/root/.cache/flashinfer"
  -v "$TRITON_CACHE_DIR:/root/.triton/cache"
  "$IMAGE" /model
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port 8000
    --tokenizer-mode mistral --config-format mistral --load-format mistral
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
    --max-model-len "$MLEN" --max-num-seqs "$MAX_SEQS" --gpu-memory-utilization "$GPU_UTIL"
    "${SPEC_ARGS[@]}" "${BATCH_ARGS[@]}" "${MOE_ARGS[@]}" "${KERNEL_ARGS[@]}" "${QUANT_ARGS[@]}" "${LANG_ARGS[@]}")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${DOCKER_RUN[@]}"; echo
  exit 0
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
"${DOCKER_RUN[@]}" >/dev/null
log "Started $CONTAINER_NAME ($IMAGE) on port $PORT (MTP_N=$MTP_N, moe=$MOE_BACKEND, quant=$([[ -n "$QUANT_CONFIG" ]] && echo fast || echo off))"

if [[ "$WAIT" != "1" ]]; then
  log "WAIT=0: not waiting for API readiness"
  exit 0
fi

URL="http://127.0.0.1:${PORT}/v1/models"
CHAT_URL="http://127.0.0.1:${PORT}/v1/chat/completions"
WAIT_STEPS=$(( WAIT_TIMEOUT / 5 ))
for _ in $(seq 1 "$WAIT_STEPS"); do
  if curl -fsS -m 2 "$URL" >/dev/null 2>&1; then
    log "API ready: http://127.0.0.1:${PORT}/v1 (model: $SERVED_NAME)"
    if [[ "$WARMUP" == "1" ]]; then
      curl -fsS -m 120 "$CHAT_URL" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}],\"max_tokens\":64,\"temperature\":0,\"reasoning_effort\":\"low\"}" \
        >/dev/null 2>&1 || warn "Warmup request failed; server is up, continuing"
      log "Warmup request completed"
    fi
    exit 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)" != "true" ]]; then
    warn "Container exited during startup; recent logs:"
    docker logs "$CONTAINER_NAME" 2>&1 | tail -40 >&2 || true
    exit 1
  fi
  sleep 5
done

warn "Timed out waiting ${WAIT_TIMEOUT}s for API; recent logs:"
docker logs "$CONTAINER_NAME" 2>&1 | tail -40 >&2 || true
exit 1
