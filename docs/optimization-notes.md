# Mistral5-Nano-DGX-Spark optimization notes

Date: 2026-12-19

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`
Hardware: NVIDIA DGX Spark / GB10 (SM121, 128 GiB unified memory)

## 1. Summary

| Metric | Result |
|---|---:|
| Initial N=1 decode | ~19.0 tok/s |
| Final N=1 decode (3-round median) | **55.1 tok/s** |
| Final N=1 decode (5-round steady median) | **54.9 tok/s** (all-5 median 54.6) |
| Concurrency N=16 aggregate | **321.3 tok/s** (median, 3 rounds) |
| Cold prefill 9.2K | 3.515 s / 2731 adjusted tok/s |
| Cold prefill 36.6K | 14.040 s / 2631 adjusted tok/s |
| 12-item quality/feature probe | **12/12 PASS** |
| Lean quality A/B | fast 265/287 vs base 262/287 raw; 263/273 vs 260/273 valid |
| KV cache at 1M context | 6,811,963 tokens (6.50x concurrency) |
| Boot (through API ready) | ~3-4 min on GB10 |

Final image: `mistral5-nano-dgx-spark:fast1` (built from the pinned arm64
nightly image in `Dockerfile`).

## 2. Why the baseline was slow

Although Mistral 5 Nano is described as an MXFP4 model, only the 512 routed
experts were stored as MXFP4. The initial backend log showed:

- 28 routed-expert layers: `HummingIndexedExperts` (MXFP4)
- 88 dense MXFP8 layers (+6 in the MTP draft): `FlashInferCutlassMxfp8LinearKernel`
- 317 BF16/unquantized linears
- 28 FP32 router gates

Bandwidth-heavy BF16 weights in the initial configuration:

- `lm_head`: `262144 x 3072` BF16, about 1.5 GiB; read by target verification
  and repeatedly by the MTP draft, which shares the target head.
- GDP linear-attention `wqkv_gate`: input 3072 -> output 18432, about 113 MB
  per layer, 32 layers -> about 3.6 GB of active weight traffic per token.
- GDP `o_proj`: about 0.30 GB/token over 32 layers.
- MoE `routed_expert_down_proj` and `up_proj`: about 0.26 GB/token over 28 layers.
- MoE `shared_experts.w1` / `w2`: checkpoint MXFP8.
- MTP-3 ran the same MTP layer sequentially, reading the large head multiple
  times; SM121 sparse MQA uses the Triton fallback and rebuilds draft decode
  metadata eagerly.

GB10 decode is bandwidth-bound on unified memory, so increasing KV cache alone
does not improve single-stream decode. Reducing active weight bytes does.

## 3. Optimization progression (N=1 decode)

All rows use the same probe: `max_tokens=256`, greedy, `reasoning_effort=low`,
GB10, 1M context unless noted. Early arms used the pinned 5443de9 nightly;
later arms moved to the 12/18 nightly (vLLM `0.36.0rc1.dev355+gbbeefbde4`).

| Stage | Evidence | N=1 steady (tok/s) |
|---|---|---:|
| `5443de9` baseline, Humming, MTP-3 | `bench/results/n1-five-rounds` history / stage logs | 18.7-19.3 |
| + B12X MXFP8 override | early B12X probe | 17.5-21.2 (noisy) |
| + MTP-1 | early MTP sweep | 20.5 / **26.6** |
| + `lm_head` FP8 | head quantization arm | 22.3 / 32.6 / 31.8 |
| + `lm_head` NVFP4 | `nl1` arm | 26.0 / 33.7 / 34.5 |
| + GDP `wqkv_gate` MXFP8 | `gdnq2` arm | 28.2 / 42.0 / 42.0 |
| + GDP `wqkv_gate` NVFP4 | `w4` arm | 31.0 / 46.4 / 47.5 |
| + latest nightly + GDP `o_proj` NVFP4 | `gdnq3` 5-round set | median **50.1** |
| + MoE routed `down`/`up` NVFP4 | `gdnq4` 5-round set | median **52.2** |
| + MoE shared experts NVFP4 | `sharedq` 5-round set | median **54.2** |
| Final canonical image/default script | `bench/results/n1-five-rounds.json` | median **54.6** (steady 54.9) |

MTP-2 on the final weights was slower: 48.3 median over 5 rounds. MTP-1 is
therefore the default.

## 4. What changed

### 4.1 Nightly base

Moved from the 5443de9 nightly to the 12/18 nightly base:

- vLLM `0.36.0rc1.dev355+gbbeefbde4`
- flashinfer `0.7.7`
- humming-kernels `0.1.21.post1`
- patch backports `vllm#75326` Mistral Large 5 model support (merged 12/18)
- SM121 sparse MQA capability gate (`capability.major in (9, 10, 12)`)
- `vllm#75378` fp32-head + quantized-head logits fix

### 4.2 B12X MXFP8 dense override

```text
KERNEL_CONFIG='{"linear_backend_per_quant":{"mxfp8":"b12x"}}'
```

Replaces the checkpoint MXFP8 linear backend on SM121 for the remaining 32
dense/attention/indexer layers with `B12xMxfp8LinearKernel`.

### 4.3 `lm_head` online NVFP4

`lm_head` was BF16 and is shared between target verification and MTP draft.
It is quantized at load with `nvfp4_weight_only`, cutting its weight reads
from about 1.5 GiB BF16 to about 0.4 GiB. The fp32/quantized head logits fix
allows Mistral's FP32 `head_dtype` to stay numerically correct.

### 4.4 GDP linear-attention projections

- `wqkv_gate` (32 layers) and `o_proj` (32 layers) were built with
  `quant_config=None` and stored BF16.
- Patch wires `quant_config=vllm_config.quant_config` to those layers.
- `mark_online_bf16_layer(prefix)` in `quant_config.py` makes the checkpoint
  method unquantized so the online target loads and quantizes the BF16
  weights instead of looking for an MXFP8 checkpoint scale.
- Both are quantized online to `nvfp4_weight_only` (`MarlinNvFp4LinearKernel`).

### 4.5 MoE helper projections and shared experts

- `routed_expert_down_proj` and `routed_expert_up_proj` (28 layers each) are
  wired to `quant_config` and quantized to NVFP4.
- `shared_experts.w1` and `w2` are stored MXFP8 in the checkpoint; vLLM's
  online requantization source path dequantizes them to BF16 and then quantizes
  to NVFP4.
- Final target-model backend counts:
  - `MarlinNvFp4LinearKernel`: **177**
  - `B12xMxfp8LinearKernel`: **32**
  - `HummingIndexedExperts` (MXFP4): **28**
  - unquantized BF16: 196 (small GDP/indexer/vision/embedding layers)
  - unquantized FP32: 28 router gates

No checkpoint files are rewritten offline; all processing happens during model
load. See [model-handling.md](model-handling.md) for the full weight flow.

## 5. Final configuration

`scripts/config.sh` defaults:

```bash
IMAGE=mistral5-nano-dgx-spark:fast1
MODEL_DIR=$HOME/models/mistral5-nano
CACHE_ROOT=$HOME/.cache/mistral5-nano
CONTAINER_NAME=mistral5-nano
SERVED_NAME=mistral5-nano
PORT=30000
MLEN=1048576
MAX_SEQS=16
MAX_BATCHED=2048
GPU_UTIL=0.80
MOE_BACKEND=humming
MTP_N=1
KERNEL_CONFIG='{"linear_backend_per_quant":{"mxfp8":"b12x"}}'
QUANT_CONFIG='{"targets":{...}}'
```

Quantization targets in `DEFAULT_QUANT_CONFIG`:

- `re:.*lm_head$` -> `nvfp4_weight_only`
- `re:.*self_attn\.wqkv_gate$` -> `nvfp4_weight_only`
- GDP `o_proj` layer indices (32 layers) -> `nvfp4_weight_only`
- `re:.*mlp\.routed_expert_(down|up)_proj$` -> `nvfp4_weight_only`
- `re:.*mlp\.shared_experts\.(w1|w2)$` -> `nvfp4_weight_only`

Rollback to the unquantized checkpoint path:

```bash
QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3 ./start.sh restart
```

## 6. Concurrency benchmark

Measured with `bench/probe_decode.py` on the final image, one warmup request
followed by 3 rounds per concurrency level, `max_tokens=256`, greedy,
`reasoning_effort=low`, `MAX_SEQS=16`.

Raw: `bench/results/concurrency-fast.json`

| Concurrency | Aggregate tok/s (median) | Per-stream tok/s (median) | Median request latency | Wall time (median) | Success |
|---:|---:|---:|---:|---:|---:|
| 1 | **55.1** | 55.14 | 4.64 s | 4.64 s | 3/3 rounds, 100% |
| 2 | **88.0** | 44.00 | 5.80 s | 5.82 s | 3/3 rounds, 100% |
| 4 | **143.6** | 35.91 | 6.90 s | 7.13 s | 3/3 rounds, 100% |
| 8 | **215.7** | 26.96 | 9.38 s | 9.49 s | 3/3 rounds, 100% |
| 16 | **321.3** | 20.08 | 12.51 s | 12.75 s | 3/3 rounds, 100% |

Per-round aggregate values:

- N=1: 55.48, 55.14, 54.65
- N=2: 88.00, 89.14, 87.92
- N=4: 138.30, 143.62, 154.36
- N=8: 209.35, 215.71, 219.82
- N=16: 308.74, 321.34, 332.17

## 7. Cold prefill benchmark

`bench/probe_prefill.py --lengths 8192,32768 --rounds 1` on the final image
(unique random prompts per length):

| Prompt tokens | TTFT | Raw prefill | Adjusted prefill |
|---:|---:|---:|---:|
| 9,214 | 3.515 s | 2621 tok/s | **2731 tok/s** |
| 36,562 | 14.040 s | 2604 tok/s | **2631 tok/s** |

Raw: `bench/results/prefill.json`

## 8. Quality verification

### 8.1 Deterministic 12-item probe

`bench/probe_quality.py` on the final image: **12/12 PASS** (`bench/results/quality-probe.json`):

- arithmetic: 100-sum, 17*23
- Korean: capital, math, translation
- code: sum of squares
- EDA: Verilog blocking vs non-blocking
- exact instruction
- 30K needle recall: `4815162342` (9.23 s)
- tool calling: `get_weather(city=Seoul)`
- strict JSON schema: `{"name":"Ada","age":36}`
- vision: red image -> `Red`

### 8.2 Lean quality A/B (297 items)

Suite: `bench/lean/run.mjs`, `reasoning_effort=low`, conc=8, 297 items.
Base: same image/nightly with `QUANT_CONFIG=none` (MTP-1, B12X, Humming identical).

| Category | n | Fast | Base | Diff |
|---|---:|---:|---:|---:|
| GSM8K | 100 | 98 | 98 | 0 |
| MMLU | 57 | 51 | 50 | +1 |
| QA | 50 | 39 | 40 | -1 |
| Reasoning | 10 | 10 | 10 | 0 |
| Arithmetic chain | 10 | 10 | 10 | 0 |
| State tracking | 10 | 9 | 8 | +1 |
| Instruction following | 20 | 19 | 17 | +2 |
| Korean math | 20 | 19 | 19 | 0 |
| Korean following | 10 | 10 | 10 | 0 |
| **Scored total (excl. refusal)** | **287** | **265 (92.33%)** | **262 (91.29%)** | **+3** |
| **Valid without length truncation** | **273** | **263 (96.34%)** | **260 (95.24%)** | **+3** |

No quality regression was detected on this suite. All category differences
are 0-2 items (McNemar p=1.0; instruction-following p=0.5).

Harness notes:

- QA items use `max_tokens=64`; Mistral reasoning tokens can consume the
  budget before content (fast 12 / base 11 length stops). Non-length QA is
  fast 38/38 vs base 39/39; paired valid QA is 38/38 in both arms.
- MMLU has `max_tokens=1024`; fast 1 / base 2 length stops.
- `ko-math` comma numbers can confuse the harness last-integer parser
  (`17,000`); both model answers are correct.
- Refusal probes use a simple straight-apostrophe regex that misses Mistral's
  curly apostrophes; refusal is reported separately and excluded from the
  capability total.
- Mistral reasoning text is in `message.reasoning`, not `reasoning_content`.

Raw: `bench/results/lean-quality-fast.json`,
`bench/results/lean-quality-base.json`,
`bench/results/quality-ab-summary.json`.

## 9. Limitations and notes

- This is an aggressive online NVFP4 requantization using Marlin W4A16
  weight-only kernels on SM121 (no native FP4 compute). The 12-item probe
  and the 297-item lean suite are smoke/lean checks, not full official evals
  such as GSM8K full, GPQA, or long-form quality benchmarks.
- First request after a cold start can pay a Triton JIT compilation cost
  (`l2norm_fwd_kernel2`, ~3 s extra). `start.sh` sends a warmup request by
  default (`WARMUP=1`).
- Only one ~90 GiB model fits in GB10 unified memory at a time.
- The final N=8/16 concurrency was measured; 146K prefill was not re-measured
  on the final quantized path in the current recipe verification.
- Model weights are not redistributed here; see the model license.

## 10. Reproducing the measurements

```bash
./build.sh
./download.sh
./start.sh

python3 bench/probe_quality.py --out bench/results/quality-probe.json
python3 bench/probe_decode.py --streams 1,2,4,8,16 --rounds 3 \
  --max-tokens 256 --effort low --warmup 1 \
  --out bench/results/concurrency-fast.json
python3 bench/probe_prefill.py --lengths 8192,32768 --rounds 1 \
  --effort low --out bench/results/prefill.json
```

For the unquantized baseline lean run:

```bash
QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3 ./start.sh restart
node bench/lean/run.mjs --base http://localhost:30000 --model mistral5-nano \
  --stack base --conc 8 --out bench/results/lean-quality-base.json
./start.sh restart
```
