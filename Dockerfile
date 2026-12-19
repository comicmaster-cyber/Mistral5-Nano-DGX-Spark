# SPDX-License-Identifier: Apache-2.0
# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on NVIDIA GB10 / SM121.
#
# Build:
#   ./build.sh                         # uses pinned BASE image below
#   docker build -t mistral5-nano-dgx-spark:fast1 -f Dockerfile .
#
# BASE is the arm64 linux nightly from 2026-12-18 (vLLM 0.36.0rc1 dev355,
# flashinfer 0.7.7, humming-kernels 0.1.21.post1). The patch adds:
#   - vllm#75326 Mistral Large 5 model support (merged 2026-12-18)
#   - SM121 sparse-MQA compute-capability gate (major 12)
#   - vllm#75378 fp32-head + quantized-head logits fix
#   - online-quantization wiring for BF16 GDP and MoE projections
# No csrc changes are required.
ARG BASE=vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e
FROM ${BASE}

LABEL org.opencontainers.image.title="Mistral5-Nano-DGX-Spark" \
      org.opencontainers.image.description="Mistral 5 Nano (95B-A7B Preview) fast recipe for NVIDIA DGX Spark / GB10 (SM121)" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG SP=/usr/local/lib/python3.14/dist-packages
COPY patches/mistral5-nano-bbeefbde4.patch /tmp/mistral5-nano.patch

RUN cd "${SP}" \
 && patch -p1 --no-backup-if-mismatch < /tmp/mistral5-nano.patch \
 && rm /tmp/mistral5-nano.patch \
 && python3 -m py_compile \
      "${SP}/vllm/models/mistral/mistral_large5/__init__.py" \
      "${SP}/vllm/models/mistral/mistral_large5/nvidia/model.py" \
      "${SP}/vllm/models/mistral/mistral_large5/nvidia/gdp.py" \
      "${SP}/vllm/models/mistral/mistral_large5/nvidia/moe.py" \
      "${SP}/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_mxfp4_moe.py" \
 && grep -q 'capability.major in (9, 10, 12)' \
      "${SP}/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py" \
 && python3 -c "from vllm.model_executor.models import ModelRegistry; from vllm.models.mistral.mistral_large5 import MistralLarge5ForConditionalGeneration; assert 'MistralLarge5ForConditionalGeneration' in ModelRegistry.get_supported_archs(); print('Mistral5-Nano-DGX-Spark overlay OK')"
