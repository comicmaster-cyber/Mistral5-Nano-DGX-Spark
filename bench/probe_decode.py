#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode throughput probe for Mistral5-Nano-DGX-Spark.

Runs concurrent streaming/non-streaming chat completions at the requested
concurrency levels and records aggregate throughput, per-stream throughput and
median request latency.

  python3 bench/probe_decode.py \
    --streams 1,2,4,8,16 --rounds 3 --max-tokens 256 \
    --out bench/results/concurrency-fast.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request

PROMPT = (
    "Explain how a CPU cache hierarchy works, including L1/L2/L3, cache lines, "
    "associativity and write-back versus write-through. Be precise and concise."
)


def chat(base: str, model: str, prompt: str, max_tokens: int, effort: str,
         temperature: float = 0.0, timeout: int = 900) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, time.perf_counter() - t0


def warmup(base: str, model: str, max_tokens: int, effort: str, count: int) -> None:
    for i in range(count):
        _, dt = chat(base, model, f"[warmup {i}] {PROMPT}", max_tokens=max_tokens,
                     effort=effort)
        print(f"  warmup {i + 1}/{count}: {dt:.2f}s", flush=True)


def round_run(base: str, model: str, n: int, max_tokens: int, effort: str,
              rnd: int) -> dict:
    out: list[dict] = []
    errors: list[str] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        try:
            d, dt = chat(base, model, f"[probe {rnd}-{i}] {PROMPT}",
                         max_tokens=max_tokens, effort=effort)
            u = d.get("usage") or {}
            with lock:
                out.append({
                    "secs": dt,
                    "completion_tokens": u.get("completion_tokens") or 0,
                    "prompt_tokens": u.get("prompt_tokens") or 0,
                    "choice": d.get("choices", [{}])[0],
                })
        except Exception as exc:  # noqa: BLE001 - record failures
            with lock:
                errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    tokens = sum(x["completion_tokens"] for x in out)
    latencies = [x["secs"] for x in out]
    agg = tokens / wall if wall else 0.0
    print(
        f"  N={n} r{rnd} ok={len(out)}/{n} wall={wall:.2f}s tok={tokens} "
        f"agg={agg:.1f} tok/s per_stream={agg / n:.2f} tok/s "
        f"median_req={statistics.median(latencies):.2f}s errors={errors[:2]}",
        flush=True,
    )
    return {
        "n": n,
        "round": rnd,
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "agg_tok_s": round(agg, 2),
        "per_stream_tok_s": round(agg / n, 2) if n else 0.0,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "errors": errors[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:30000/v1")
    ap.add_argument("--model", default="mistral5-nano")
    ap.add_argument("--streams", default="1,2,4,8,16")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--warmup", type=int, default=1,
                    help="number of discarded warmup requests before measuring")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.smoke:
        d, dt = chat(args.base, args.model,
                     "What is 17*23? Answer with the number only.",
                     max_tokens=64, effort="low")
        print("SMOKE", json.dumps({
            "secs": round(dt, 2),
            "usage": d.get("usage"),
            "choice": d.get("choices", [{}])[0],
        }, ensure_ascii=False)[:1500])
        return

    if args.warmup > 0:
        warmup(args.base, args.model, args.max_tokens, args.effort, args.warmup)

    rows = []
    for n in [int(x) for x in args.streams.split(",") if x.strip()]:
        for rnd in range(args.rounds):
            rows.append(round_run(args.base, args.model, n, args.max_tokens,
                                  args.effort, rnd))

    payload = {
        "base": args.base,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "warmup": args.warmup,
        "rounds": rows,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
