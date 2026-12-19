# Model handling in Mistral5-Nano-DGX-Spark

This document describes exactly how the Mistral 5 Nano checkpoint is acquired,
mounted, loaded, and quantized at runtime. No model weights are stored in this
repository or baked into the Docker image.

## 1. Model and checkpoint

- Hugging Face model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`
- Architecture: Mistral 5 Nano (NemoChonk), 95.2B total / 6.7B active parameters
- Checkpoint size: about 58.94 GiB (63.3 GB)
- License: Mistral 5 Ecosystem Open-Weight License
  - Public/ungated checkpoint, but review the model card and `LICENSE.md` on
    Hugging Face before use or redistribution.
  - Model-as-a-Service or organizations above the license revenue threshold
    require a separate agreement with Mistral.
- Files in the checkpoint directory:
  - `consolidated-00001-of-00004.safetensors` through `00004`
  - `consolidated.safetensors.index.json`
  - `params.json`
  - `tekken.json`

Download with:

```bash
./download.sh
# default destination: $HOME/models/mistral5-nano
# override: MODEL_DIR=/path/to/checkpoint ./download.sh
```

`download.sh` uses the Hugging Face CLI (`hf`) and sets
`HF_XET_HIGH_PERFORMANCE=1` by default. The default path is also used by
`start.sh`; a different path can be set with `MODEL_DIR`.

## 2. What is in the image vs. what stays external

| Item | Included? | Location |
|---|---|---|
| vLLM nightly base image | yes | wire image digest in `Dockerfile` |
| Python-only Mistral 5 patch | yes | `patches/mistral5-nano-bbeefbde4.patch` |
| Model weights | no | host `MODEL_DIR`, mounted read-only at `/model` |
| Tokenizer (`tekken.json`) | no | comes from the mounted checkpoint |
| Runtime Triton / FlashInfer caches | no | host cache dirs under `$CACHE_ROOT` |
| Benchmark scripts and results | repo only | `bench/`, `bench/results/` |

The Docker build is intentionally small and does not need the checkpoint:

```bash
./build.sh
# docker build --build-arg BASE=<pinned arm64 nightly> -t mistral5-nano-dgx-spark:fast1 .
```

The image is based on
`vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e`
(arm64, vLLM `0.36.0rc1.dev355+gbbeefbde4`, flashinfer 0.7.7,
humming-kernels 0.1.21.post1). The build applies a Python-only patch and
verifies the model class registration; it does not compile CUDA sources.

## 3. Loading the model

`start.sh` mounts the checkpoint read-only and launches vLLM with:

```text
--tokenizer-mode mistral
--config-format mistral
--load-format mistral
--reasoning-parser mistral
--tool-call-parser mistral
--enable-auto-tool-choice
--max-model-len 1048576
--max-num-seqs 16
--gpu-memory-utilization 0.80
```

The checkpoint stays unchanged on disk. There is no offline conversion,
requantized checkpoint output, or modified safetensors files. All
quantization is online during model loading, in memory.

## 4. Runtime processing and quantization

Mistral 5 Nano's checkpoint is already mixed precision:

- routed experts: MXFP4
- dense/model linear layers: MXFP8 or BF16
- router gate: FP32

The fast recipe adds the following runtime work:

| Layer group | Count | Checkpoint format | Runtime backend |
|---|---:|---|---|
| MoE routed experts | 28 target + 1 draft | MXFP4 | `HummingIndexedExperts` (unchanged) |
| Existing MXFP8 dense linears | 32 | MXFP8 | `B12xMxfp8LinearKernel` via `KERNEL_CONFIG` |
| `lm_head` | 1 | BF16 | `nvfp4_weight_only` -> `MarlinNvFp4LinearKernel` |
| GDP `wqkv_gate` | 32 | BF16 | `nvfp4_weight_only` -> `MarlinNvFp4LinearKernel` |
| GDP `o_proj` | 32 | BF16 | `nvfp4_weight_only` -> `MarlinNvFp4LinearKernel` |
| MoE `routed_expert_down_proj` | 28 | BF16 | `nvfp4_weight_only` -> `MarlinNvFp4LinearKernel` |
| MoE `routed_expert_up_proj` | 28 | BF16 | `nvfp4_weight_only` -> `MarlinNvFp4LinearKernel` |
| MoE `shared_experts.w1` / `w2` | 28 each | MXFP8 | MXFP8 dequant + NVFP4 -> `MarlinNvFp4LinearKernel` |
| Router `gate` | 28 | FP32 | unquantized FP32 |
| Small GDP / sparse-indexer / vision linears | remainder | BF16 | unquantized BF16 |

The 177 target-model linears in the `MarlinNvFp4LinearKernel` row are:

```text
1 lm_head
+ 32 GDP wqkv_gate
+ 32 GDP o_proj
+ 28 MoE routed_expert_down_proj
+ 28 MoE routed_expert_up_proj
+ 28 MoE shared_experts.w1
+ 28 MoE shared_experts.w2
= 177
```

The MTP draft layer also logs five NVFP4 entries (including the shared
`lm_head`), while the target model uses the 177 entries above.

### Why these patches are needed

`MistralLarge5QuantConfig` originally built GDP and MoE helper projections
with `quant_config=None`, so vLLM treated them as permanently unquantized.
The patch does the following:

1. Passes `quant_config=vllm_config.quant_config` to the GDP `wqkv_gate`,
   GDP `o_proj`, and MoE `routed_expert_down_proj` / `up_proj` layers.
2. Adds `mark_online_bf16_layer(prefix)` in `quant_config.py`. Those layers
   are stored as BF16 in the checkpoint; marking them prevents vLLM from
   treating them as already MXFP8-quantized checkpoint layers.
3. Allows a quantized target/draft `lm_head` to run with Mistral's FP32
   `head_dtype` (`LogitsProcessor._apply_head` fix from upstream PR #75378).
4. Uses vLLM's `--quantization-config targets` online quantizer with
   `nvfp4_weight_only` for the listed layer names.
5. Maps MXFP8 dense checkpoints to `B12xMxfp8LinearKernel` with:

   ```text
   --kernel-config '{"linear_backend_per_quant":{"mxfp8":"b12x"}}'
   ```

No checkpoint weights are modified on disk.

### MTP and KV cache

- `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`
  is the measured best N=1 setting (`MTP_N=1`).
- MTP-2 and MTP-3 were slower in the same session.
- Runtime quantization frees memory relative to BF16 and leaves room for a
  large KV pool. The observed 1M-context run had **6,811,963 KV tokens**
  (6.50x concurrent 1M requests on this cache allocation; values vary slightly
  with cache/build state).
- Startup takes roughly 3-4 minutes on GB10 depending on cold/warm caches.

## 5. Verifying what loaded

```bash
docker logs mistral5-nano 2>&1 | tr '\r' '\n' | grep -E \
  'Quantizing 177 layers|MarlinNvFp4LinearKernel|B12xMxfp8LinearKernel|HummingIndexedExperts|GPU KV cache size'
```

Expected target-model backend summary:

- `MarlinNvFp4LinearKernel`: 177 linears
- `B12xMxfp8LinearKernel`: 32 linears
- `HummingIndexedExperts`: 28 MoE layers
- `unquantized BF16`: small GDP/indexer/vision/embedding layers
- `unquantized FP32`: 28 router gates

## 6. Fallback / unquantized baseline

Disable online quantization and use the checkpoint's original precision:

```bash
QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3 ./start.sh restart
```

This leaves `lm_head`, GDP projections, and MoE helper projections in BF16
and uses B12X only where the checkpoint already contains MXFP8 data.

The lean quality A/B in this repository compares the fast recipe against the
same nightly image with `QUANT_CONFIG=none` (MTP-1 and B12X kept identical),
so quality differences isolate the online NVFP4 requantization.
