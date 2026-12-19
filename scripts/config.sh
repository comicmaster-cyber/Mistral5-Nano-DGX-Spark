#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared configuration for Mistral5-Nano-DGX-Spark.
# Copy .env.example to .env to persist overrides.
# shellcheck shell=bash

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [[ -f "$REPO_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_DIR/.env"
  set +a
fi

PROJECT_NAME="${PROJECT_NAME:-Mistral5-Nano-DGX-Spark}"
IMAGE="${IMAGE:-mistral5-nano-dgx-spark:fast1}"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e}"
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/mistral5-nano}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/mistral5-nano}"
FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-$CACHE_ROOT/flashinfer}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"

CONTAINER_NAME="${CONTAINER_NAME:-mistral5-nano}"
SERVED_NAME="${SERVED_NAME:-mistral5-nano}"
PORT="${PORT:-30000}"
MLEN="${MLEN:-1048576}"
MAX_SEQS="${MAX_SEQS:-16}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
GPU_UTIL="${GPU_UTIL:-0.80}"
MOE_BACKEND="${MOE_BACKEND:-humming}"
MTP_N="${MTP_N:-1}"
SPEC_CONFIG="${SPEC_CONFIG:-}"
LANG_ONLY="${LANG_ONLY:-0}"
RESTART_POLICY="${RESTART_POLICY:-no}"
WAIT="${WAIT:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-360}"
WARMUP="${WARMUP:-1}"

DEFAULT_KERNEL_CONFIG='{"linear_backend_per_quant":{"mxfp8":"b12x"}}'
DEFAULT_QUANT_CONFIG='{"targets":{"re:.*lm_head$":"nvfp4_weight_only","re:.*self_attn\\.wqkv_gate$":"nvfp4_weight_only","re:.*model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.o_proj$":"nvfp4_weight_only","re:.*mlp\\.routed_expert_(down|up)_proj$":"nvfp4_weight_only","re:.*mlp\\.shared_experts\\.(w1|w2)$":"nvfp4_weight_only"}}'
KERNEL_CONFIG="${KERNEL_CONFIG:-$DEFAULT_KERNEL_CONFIG}"
QUANT_CONFIG="${QUANT_CONFIG:-$DEFAULT_QUANT_CONFIG}"
if [[ "$KERNEL_CONFIG" == "none" ]]; then KERNEL_CONFIG=""; fi
if [[ "$QUANT_CONFIG" == "none" ]]; then QUANT_CONFIG=""; fi

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
