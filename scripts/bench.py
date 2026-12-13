"""Long-context speed test: prefill + decode tok/s at 10K / 128K / 256K tokens."""
from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"


def health() -> dict:
    with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
        return json.load(r)


def run(ntokens: int, cap: int, gen: int = 64) -> dict | None:
    if ntokens > cap:
        return {"tokens": ntokens, "skipped": f"exceeds hardware context cap {cap}"}
    prompt = ("context marker alpha beta gamma delta epsilon 0123456789 " * ((ntokens // 12) + 1))[: ntokens * 4]
    payload = json.dumps({
        "model": "local", "stream": True, "max_tokens": gen, "temperature": 0,
        "messages": [{"role": "user", "content": "Repeat the word OK until told to stop.\n" + prompt[-8000:]}],
    }).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if first is None and obj.get("choices", [{}])[0].get("delta", {}).get("content"):
                first = time.perf_counter()
            if obj.get("usage"):
                usage = obj["usage"]
    total = time.perf_counter() - t0
    out_tokens = usage.get("completion_tokens", gen)
    return {
        "tokens": ntokens,
        "prefill_s": round((first or t0) - t0, 2),
        "first_token_s": round(first - t0, 2) if first else None,
        "decode_s": round(total - (first or t0), 2),
        "generated": out_tokens,
        "decode_tok_s": round(out_tokens / max(total - (first or t0), 0.001), 1),
    }


def main() -> None:
    h = health()
    cap = h["context_size"]
    print(json.dumps({"hardware": h, "benchmarks": [run(n, cap) for n in (10000, 131072, 262144)]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
