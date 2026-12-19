#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic correctness / feature probe for Mistral5-Nano-DGX-Spark.

12 checks: arithmetic, Korean, code, EDA, exact instruction, 30K needle,
tool calling, strict JSON schema, and a tiny vision input.

  python3 bench/probe_quality.py --out bench/results/quality-probe.json
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
import zlib

CASES = [
    ("arith-100", "1+2+3+...+100 = ? Answer with the number only.", "5050"),
    ("arith-mul", "17 * 23 = ? Answer with the number only.", "391"),
    ("korean-capital", "대한민국의 수도는 어디인가요? 한 단어로 답하세요.", "서울"),
    ("korean-math",
     "사과 3개가 500원씩, 배 2개가 800원씩입니다. 총액은 몇 원인가요? 숫자만 답하세요.",
     "3100"),
    ("korean-translate", "Translate to English: 나는 어제 도서관에 갔다.", "library"),
    ("code-sum-sq",
     "What does print(sum(i**2 for i in range(1, 11))) output in Python? "
     "Answer with the number only.", "385"),
    ("eda-verilog",
     "In Verilog, what is the difference between a blocking (=) and a "
     "non-blocking (<=) assignment inside an always block? One sentence.",
     "blocking"),
    ("instruct-exact",
     "Reply with exactly this string and nothing else: OK-MISTRAL5-7",
     "OK-MISTRAL5-7"),
]

FILLER = ("Routine log line for the long-context probe; it carries no information. "
          * 30 + "\n")
TOKENS_PER_FILLER = 560


def post(base: str, body: dict, timeout: int = 900):
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), time.time() - t0, None
    except urllib.error.HTTPError as exc:
        return None, time.time() - t0, f"{exc.code} {exc.read()[:400]!r}"


def text_of(d: dict) -> tuple[str, str]:
    msg = ((d.get("choices") or [{}])[0].get("message") or {})
    return msg.get("content") or "", msg.get("reasoning") or ""


def png_red(w: int = 64, h: int = 64) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    raw = b"".join(b"\x00" + bytes([255, 0, 0]) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:30000/v1")
    ap.add_argument("--model", default="mistral5-nano")
    ap.add_argument("--needle-tokens", type=int, default=30000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base, model = args.base, args.model
    results: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"id": name, "ok": bool(ok), "detail": detail})
        print(("PASS" if ok else "FAIL"), name, repr(detail[:180]), flush=True)

    for name, prompt, expect in CASES:
        d, _, err = post(base, {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 400, "temperature": 0, "reasoning_effort": "low",
        })
        if err:
            record(name, False, err)
            continue
        content, _ = text_of(d)
        record(name, expect.lower() in content.lower(), content[:300])

    q = ("The vault access code is 4815162342.\n" +
         FILLER * max(1, args.needle_tokens // TOKENS_PER_FILLER) +
         "\nWhat is the vault access code? Answer with the digits only.")
    d, dt, err = post(base, {
        "model": model, "messages": [{"role": "user", "content": q}],
        "max_tokens": 64, "temperature": 0, "reasoning_effort": "low",
    })
    if err:
        record(f"needle-{args.needle_tokens // 1000}k", False, err)
    else:
        content, _ = text_of(d)
        ok = "4815162342" in content
        record(f"needle-{args.needle_tokens // 1000}k", ok,
               f"secs={dt:.2f} content={content[:200]}")

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    d, _, err = post(base, {
        "model": model,
        "messages": [{"role": "user",
                      "content": "Use get_weather to get the weather in Seoul. Call the tool."}],
        "tools": tools, "tool_choice": "auto", "max_tokens": 256,
        "temperature": 0, "reasoning_effort": "low",
    })
    if err:
        record("tool-call", False, err)
    else:
        msg = ((d.get("choices") or [{}])[0].get("message") or {})
        calls = msg.get("tool_calls") or []
        ok = bool(calls) and calls[0].get("function", {}).get("name") == "get_weather"
        record("tool-call", ok, json.dumps(calls, ensure_ascii=False)[:300])

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"], "additionalProperties": False,
    }
    d, _, err = post(base, {
        "model": model,
        "messages": [{"role": "user",
                      "content": "Return JSON for a person named Ada who is 36 years old."}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "person", "strict": True,
                                            "schema": schema}},
        "max_tokens": 128, "temperature": 0, "reasoning_effort": "low",
    })
    if err:
        record("json-schema", False, err)
    else:
        content, _ = text_of(d)
        try:
            obj = json.loads(content)
            ok = obj.get("name") == "Ada" and obj.get("age") == 36
        except Exception:
            ok = False
        record("json-schema", ok, content[:200])

    img = "data:image/png;base64," + base64.b64encode(png_red()).decode()
    d, dt, err = post(base, {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text",
                 "text": "What is the dominant color of this image? Answer with one word."},
                {"type": "image_url", "image_url": {"url": img}},
            ],
        }],
        "max_tokens": 64, "temperature": 0, "reasoning_effort": "low",
    })
    if err:
        record("vision", False, err)
    else:
        content, _ = text_of(d)
        record("vision", "red" in content.lower(),
               f"secs={dt:.2f} content={content[:200]}")

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    print(f"TOTAL {passed}/{total}", flush=True)
    payload = {"passed": passed, "total": total, "score": round(passed / total, 4),
               "items": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print("wrote", args.out, flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
