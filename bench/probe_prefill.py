#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cold prefill TTFT probe by prompt length.

Measures time-to-first-token from a unique prompt at each target length and
reports raw and tiny-prompt-adjusted prefill tokens/sec.

  python3 bench/probe_prefill.py \
    --lengths 8192,32768 --rounds 1 --out bench/results/prefill.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu amber basalt cobalt dune ember fjord glacier harbor isle "
    "jasper kelp lagoon marsh nimbus orchid prairie quartz ridge summit tundra "
    "umber valley willow xenon yarrow zephyr anchor bridge canyon desert engine "
    "forest garden hammer island jungle kernel ladder meadow needle ocean pepper "
    "quiver river saddle timber umbrella vessel wagon yellow zipper"
).split()


def make_prompt(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    # Approximate; exact token count is read back from usage.
    n_words = max(8, int(target_tokens / 1.3))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"[request {seed}] Read the following text and reply with exactly: OK\n\n{body}"


def stream_ttft(base: str, model: str, prompt: str, max_tokens: int,
                effort: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    prompt_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = chunk.get("usage") or {}
            if usage:
                prompt_tokens = usage.get("prompt_tokens") or prompt_tokens
                completion_tokens = usage.get("completion_tokens") or completion_tokens
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or delta.get("reasoning") or ""
            if text and ttft is None:
                ttft = time.perf_counter() - t0
    return {
        "ttft_s": ttft,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def measure(base: str, model: str, target: int, rounds: int, salt: int,
            effort: str) -> dict:
    rows = []
    for r in range(rounds):
        prompt = make_prompt(target, seed=salt + target * 100 + r + 1)
        res = stream_ttft(base, model, prompt, max_tokens=8, effort=effort)
        res["prefill_tok_s_raw"] = (
            res["prompt_tokens"] / res["ttft_s"] if res["ttft_s"] else 0.0
        )
        rows.append(res)
    best = min(rows, key=lambda x: x["ttft_s"])
    return {"target": target, "rows": rows, "best": best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:30000/v1")
    ap.add_argument("--model", default="mistral5-nano")
    ap.add_argument("--lengths", default="8192,32768")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--salt", type=int, default=0,
                    help="prompt seed salt; default = current epoch seconds")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    salt = args.salt or int(time.time())

    base_row = measure(args.base, args.model, 16, rounds=2, salt=salt,
                       effort=args.effort)["best"]
    baseline = base_row["ttft_s"] or 0.0
    print(f"salt {salt}; baseline TTFT (16 tok): {baseline * 1000:.1f} ms", flush=True)

    results = []
    for target in [int(x) for x in args.lengths.split(",") if x.strip()]:
        m = measure(args.base, args.model, target, args.rounds, salt, args.effort)
        best = m["best"]
        adj = max((best["ttft_s"] or 0.0) - baseline, 1e-6)
        m["prefill_tok_s_adjusted"] = best["prompt_tokens"] / adj
        results.append(m)
        print(
            f"{best['prompt_tokens']:>7d} tok  TTFT {best['ttft_s']:7.3f}s  "
            f"raw {best['prefill_tok_s_raw']:8.0f} tok/s  "
            f"adj {m['prefill_tok_s_adjusted']:8.0f} tok/s",
            flush=True,
        )

    payload = {"salt": salt, "baseline_ttft_s": baseline, "results": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
