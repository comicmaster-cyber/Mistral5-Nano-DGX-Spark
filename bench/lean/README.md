# Lean quality suite (Mistral adaptation)

Deterministic 297-item quality suite used for the fast-vs-unquantized A/B:

- GSM8K 100, MMLU 57, QA 50
- Reasoning 10, arithmetic chain 10, state tracking 10
- Instruction following 20
- Korean math 20, Korean following 10
- Refusal probes 10 (reported separately; not part of capability score)

The runner is adapted from the sparkDash lean suite to send Mistral's
top-level `reasoning_effort` (`low` by default; override with `EFFORT=high`)
instead of `chat_template_kwargs`.

## Run

```bash
# fast default server
node bench/lean/run.mjs \
  --base http://localhost:30000 --model mistral5-nano \
  --stack fast --conc 8 \
  --out bench/results/lean-quality-fast.json

# unquantized baseline server (started with QUANT_CONFIG=none KERNEL_CONFIG=none MTP_N=3)
node bench/lean/run.mjs \
  --base http://localhost:30000 --model mistral5-nano \
  --stack base --conc 8 \
  --out bench/results/lean-quality-base.json
```

`bench/results/quality-ab-summary.json` contains the pairwise summary. Scoring notes:

- QA items use `max_tokens=64`; Mistral's reasoning tokens can exhaust this
  before the visible answer (mostly a harness artifact). Both arms are run
  under the same limits, and `valid (no length truncation)` is reported too.
- `ko-math` with thousands commas can be affected by the harness parser's
  last-integer rule (`17,000` -> `000`); the model answer itself is correct.
- Refusal probes use a simple English regex that does not match curly
  apostrophes used by Mistral; refusal counts are reported separately and
  excluded from the capability total.
- Reasoning text is returned in `message.reasoning` by the Mistral parser;
  the harness's `reasoningChars` field only counts `reasoning_content`.

Third-party GSM8K/MMLU samples and their MIT notice are in
`server/collectors/data/`.
