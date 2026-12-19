# Mistral5-Nano-DGX-Spark

A reproducible single-GPU serving recipe for **Mistral 5 Nano
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`)** on **NVIDIA DGX Spark / GB10
(SM121, arm64)** using vLLM.

The recipe ships:

- a buildable Docker image overlay on a pinned vLLM nightly (no CUDA rebuild)
- MTP-1 + B12X MXFP8 + online NVFP4 quantization of the remaining bandwidth
  bottlenecks (`lm_head`, GDP, and MoE helper projections)
- a model-handling guide and a reproducible quality/benchmark suite
- measured N=1..16 concurrency, cold-prefill, and quality results

**Highlights on GB10**

| Metric | Result |
|---|---:|
| N=1 decode | **55.1 tok/s** (median, 3 rounds after warmup) |
| N=16 decode | **321.3 tok/s** aggregate (median, 3 rounds) |
| Cold prefill 9.2K / 36.6K | 3.515 s (2731 tok/s adj) / 14.040 s (2631 tok/s adj) |
| 12-item deterministic quality probe | **12/12 PASS** |
| Lean quality A/B (297 items) | fast 265/287 vs baseline 262/287 raw; 263/273 vs 260/273 valid |
| Runtime KV cache at 1M ctx | 6,811,963 tokens (6.50x) |

The model checkpoint is **not** included in this repo or the Docker image.
The recipe downloads and mounts it read-only; all quantization happens online
during model loading. See [docs/model-handling.md](docs/model-handling.md).

## Requirements

- NVIDIA DGX Spark / GB10 (`sm_121`, arm64 Linux) or compatible ARM64 host
- Docker with NVIDIA Container Toolkit (`--gpus all`)
- ~60 GiB free disk for the checkpoint (~59 GiB), plus Docker image space
- `hf` CLI (`pip install -U "huggingface_hub[cli]"`) for `download.sh`
- `python3` for benchmark scripts; Node.js 18+ for the lean quality runner
- A Hugging Face account is not required for this public/ungated checkpoint,
  but you must comply with its license

> The pinned image digest is an arm64 Linux manifest for DGX Spark. The model
> weights are subject to the Mistral 5 Ecosystem Open-Weight License; see the
> Hugging Face model card and `NOTICE`.

## Quick start

```bash
git clone <repo-url> Mistral5-Nano-DGX-Spark
cd Mistral5-Nano-DGX-Spark

# 1. Build the serving image (pull pinned base + apply Python-only patch)
./build.sh

# 2. Download the checkpoint to $HOME/models/mistral5-nano
./download.sh

# 3. Start vLLM on port 30000 (waits for /v1/models and warms up)
./start.sh

# 4. Check the API
curl http://127.0.0.1:30000/v1/models
```

Example request (Mistral uses top-level `reasoning_effort`: `low`, `high`, or
`max`; `chat_template_kwargs` is not used by the Mistral parser):

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mistral5-nano",
    "messages": [{"role": "user", "content": "Explain cache coherence briefly."}],
    "temperature": 0,
    "max_tokens": 256,
    "reasoning_effort": "low"
  }'
```

For more general chat sampling the model card recommends
`temperature=1.0`, `top_p=1.0`, `min_p=0.005` and an explicit
`reasoning_effort`.

Stop/remove the container:

```bash
./stop.sh
```

`start.sh` waits up to `WAIT_TIMEOUT` (default 360 s), then sends one warmup
request (`WARMUP=1`). Use `WAIT=0` or `WARMUP=0` to disable those steps.

## Configuration

Defaults live in [`scripts/config.sh`](scripts/config.sh). Copy
[`.env.example`](.env.example) to `.env` or set environment variables.

| Variable | Default | Description |
|---|---|---|
| `IMAGE` | `mistral5-nano-dgx-spark:fast1` | Built serving image |
| `BASE_IMAGE` | `vllm/vllm-openai@sha256:2abda28d...` | Pinned arm64 nightly base |
| `MODEL_ID` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Hugging Face checkpoint |
| `MODEL_DIR` | `$HOME/models/mistral5-nano` | Read-only checkpoint mount at `/model` |
| `CACHE_ROOT` | `$HOME/.cache/mistral5-nano` | Host cache root for Triton/FlashInfer |
| `CONTAINER_NAME` | `mistral5-nano` | Docker container name |
| `SERVED_NAME` | `mistral5-nano` | API model name |
| `PORT` | `30000` | Host port mapped to container `8000` |
| `MLEN` | `1048576` | Max context length |
| `MAX_SEQS` | `16` | Max concurrent sequences |
| `MAX_BATCHED` | `2048` | Max batched tokens |
| `GPU_UTIL` | `0.80` | vLLM GPU memory utilization |
| `MOE_BACKEND` | `humming` | MoE backend |
| `MTP_N` | `1` | MTP speculative tokens (`0` disables) |
| `KERNEL_CONFIG` | `{"linear_backend_per_quant":{"mxfp8":"b12x"}}` | B12X MXFP8 dense override |
| `QUANT_CONFIG` | online NVFP4 targets | Fast online quantization recipe |
| `WAIT` / `WARMUP` | `1` / `1` | Readiness wait / warmup request in `start.sh` |

### Unquantized baseline / rollback

```bash
QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3 ./start.sh restart
```

This keeps MTP-3 and the original checkpoint precision for GDP/MoE helper
projections and `lm_head`; it is useful for A/B comparison and quality checks.

## How the model is handled

Full details: [docs/model-handling.md](docs/model-handling.md).

- The checkpoint is downloaded by `./download.sh` to `$MODEL_DIR`.
- `start.sh` mounts it read-only at `/model` and uses:
  `--tokenizer-mode mistral --config-format mistral --load-format mistral`.
- The image contains **no model weights**. `Dockerfile` only applies a
  Python-only vLLM patch on top of the pinned nightly image; no CUDA
  recompilation is needed.
- At load time, vLLM applies online NVFP4 weight-only quantization
  (`MarlinNvFp4LinearKernel` on SM121) to 177 target-model linears:
  - `lm_head` (1)
  - GDP `wqkv_gate` (32) and `o_proj` (32)
  - MoE `routed_expert_down_proj` / `up_proj` (28 + 28)
  - MoE `shared_experts.w1` / `w2` (28 + 28; checkpoint MXFP8 is dequantized
    and requantized to NVFP4)
- The remaining 32 checkpoint MXFP8 dense linears use
  `B12xMxfp8LinearKernel`; routed experts keep their checkpoint MXFP4
  `HummingIndexedExperts`; small GDP/indexer/vision layers remain BF16.
- MTP-1 shares the target `lm_head`; the aware fp32-head logits path is
  patched so quantized and FP32 target heads work together.
- No checkpoint file is rewritten on disk. Revert with `QUANT_CONFIG=none`.

## Performance

Measurements on DGX Spark GB10, `mistral5-nano-dgx-spark:fast1`, 1M context,
`MAX_SEQS=16`, MTP-1, Humming, B12X, and the default online NVFP4 targets.

### Concurrency (decode)

`bench/probe_decode.py --streams 1,2,4,8,16 --rounds 3 --max-tokens 256
--effort low --warmup 1` (one warmup request, 3 measured rounds per level;
aggregate / per-stream are medians of rounds):

| Concurrency | Aggregate tok/s | Per-stream tok/s | Median request latency | Success |
|---:|---:|---:|---:|---:|
| 1 | **55.1** | 55.14 | 4.64 s | 3/3 rounds, 100% |
| 2 | **88.0** | 44.00 | 5.80 s | 3/3 rounds, 100% |
| 4 | **143.6** | 35.91 | 6.90 s | 3/3 rounds, 100% |
| 8 | **215.7** | 26.96 | 9.38 s | 3/3 rounds, 100% |
| 16 | **321.3** | 20.08 | 12.51 s | 3/3 rounds, 100% |

Raw: [bench/results/concurrency-fast.json](bench/results/concurrency-fast.json).

### N=1 progression

| Stage | N=1 steady tok/s |
|---|---:|
| `5443de9` baseline, Humming, MTP-3 | 19.0 |
| + MTP-1 + B12X MXFP8 override | 26.6 |
| + `lm_head` FP8 / NVFP4 | 32.6 / 34.5 |
| + GDP `wqkv_gate` MXFP8 | 42.0 |
| + GDP `wqkv_gate` NVFP4 | 46.4-47.5 |
| + latest nightly + GDP `o_proj` NVFP4 | 50.1 |
| + MoE routed down/up NVFP4 | 52.2 |
| + MoE shared experts NVFP4 (final) | **55.1** |

### Cold prefill

`bench/probe_prefill.py --lengths 8192,32768 --rounds 1`:

| Prompt tokens | TTFT | Adjusted prefill |
|---:|---:|---:|
| 9,214 | 3.515 s | **2731 tok/s** |
| 36,562 | 14.040 s | **2631 tok/s** |

Raw: [bench/results/prefill.json](bench/results/prefill.json).

## Quality

### Deterministic 12-item probe

`python3 bench/probe_quality.py` → **12/12 PASS**:

- arithmetic (`1+...+100`, `17*23`) and code (`sum(i**2)`)
- Korean capital, math word problem, translation
- Verilog blocking vs non-blocking
- exact instruction following
- 30K-token needle recall (`4815162342`)
- tool calling (`get_weather(city=Seoul)`)
- strict JSON schema output
- vision color recognition (`Red`)

Raw: [bench/results/quality-probe.json](bench/results/quality-probe.json).

### Lean suite A/B (297 items)

Run with `bench/lean/run.mjs`, `reasoning_effort=low`, conc=8. The baseline
is the same nightly image with `QUANT_CONFIG=none` only (MTP-1, B12X, Humming
kept identical).

| Category | n | Fast (NVFP4) | Baseline (unquantized) | Diff |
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
| **Valid (no length truncation)** | **273** | **263 (96.34%)** | **260 (95.24%)** | **+3** |

No quality regression was detected on this suite; the per-category
differences are 0-2 items and not statistically significant.

Harness caveats (see [bench/lean/README.md](bench/lean/README.md)):

- QA items use `max_tokens=64`; Mistral reasoning tokens can exhaust that
  before visible content (fast 12 / base 11 length stops; non-length QA is
  38/38 vs 39/39; paired valid 38 items are 38/38 both).
- MMLU has `max_tokens=1024` (1 fast / 2 base length stops).
- `ko-math` comma numbers can trip the harness last-integer parser; model
  answers are correct in both arms.
- Refusal probes use a simple straight-apostrophe regex that misses Mistral's
  curly apostrophes; refusal is reported separately and excluded from the
  capability score.
- Mistral emits reasoning text in `message.reasoning`, not
  `reasoning_content`.

Raw: [fast](bench/results/lean-quality-fast.json),
[baseline](bench/results/lean-quality-base.json),
[summary](bench/results/quality-ab-summary.json).

## Repository layout

```text
Mistral5-Nano-DGX-Spark/
├── Dockerfile                  # pinned nightly + Python-only patch
├── build.sh                    # docker build wrapper
├── download.sh                 # Hugging Face checkpoint download
├── start.sh / stop.sh          # container lifecycle
├── scripts/config.sh           # defaults and env parsing
├── patches/
│   └── mistral5-nano-bbeefbde4.patch
├── docs/
│   ├── model-handling.md       # how the model is loaded/quantized
│   └── optimization-notes.md   # full optimization + quality A/B notes
├── bench/
│   ├── probe_decode.py         # N=1..16 concurrency benchmark
│   ├── probe_prefill.py        # cold prefill TTFT
│   ├── probe_quality.py        # 12-check feature/quality probe
│   ├── lean/                   # 297-item lean quality runner + data
│   └── results/                # measured JSON outputs
├── LICENSE                     # Apache-2.0 (recipe code)
└── NOTICE                      # upstream + data attribution
```

## Reproduce the benchmarks

```bash
python3 bench/probe_quality.py --out bench/results/quality-probe.json

python3 bench/probe_decode.py \
  --base http://127.0.0.1:30000/v1 --model mistral5-nano \
  --streams 1,2,4,8,16 --rounds 3 --max-tokens 256 --effort low \
  --warmup 1 --out bench/results/concurrency-fast.json

python3 bench/probe_prefill.py \
  --base http://127.0.0.1:30000/v1 --model mistral5-nano \
  --lengths 8192,32768 --rounds 1 --effort low \
  --out bench/results/prefill.json

# Lean quality A/B (start baseline with the rollback env first)
node bench/lean/run.mjs --base http://127.0.0.1:30000 --model mistral5-nano \
  --stack fast --conc 8 --out bench/results/lean-quality-fast.json
```

## Notes and limitations

- This recipe aggressively requantizes BF16/ MXFP8 projections to NVFP4
  weight-only at load time. SM121 has no native FP4 compute, so Marlin W4A16
  kernels are used; this saves memory bandwidth but is not the original
  checkpoint precision.
- The 12-item probe and 297-item lean suite are smoke/lean checks, not a full
  official quality evaluation. Treat the NVFP4 recipe as a speed/quality
  trade-off and validate on your workload.
- Loading is read-only against the original checkpoint; no offline conversion
  is applied.
- A cold first request can pay a Triton JIT compile penalty (`start.sh`
  performs a warmup request by default).
- On GB10 only one ~90 GiB model fits in unified memory at a time.
- Model weights and tokenizer are not redistributed in this repository. The
  model is governed by the Mistral 5 Ecosystem Open-Weight License; see the
  model card and `LICENSE`/`NOTICE`.
- Upstream references: vLLM `#75326`, vLLM `#75378`, and the
  Mistral NemoChonk vLLM fork. Recipe code is Apache-2.0.
