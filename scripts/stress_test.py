"""Phase 4 stress tests: 5+ tool calls, think isolation, forced context rollover."""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current UTC time",
        "parameters": {"type": "object", "properties": {}},
    },
}, {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate arithmetic",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
}]


def post(path: str, payload: dict) -> tuple[dict, dict]:
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r), dict(r.headers)


def tool_chain() -> dict:
    messages = [{"role": "user", "content": "Perform these 6 tool calls in order, then summarize: "
                                            "calculator 2+3; calculator 10*2; calculator 100/4; "
                                            "calculator 7*6; calculator 9*9; get_time. "
                                            "Do not repeat any identical call."}]
    called = 0
    for step in range(8):
        resp, headers = post("/v1/chat/completions", {
            "model": "local", "messages": messages, "tools": TOOLS,
            "reasoning_effort": "low", "max_tokens": 512, "temperature": 0,
        })
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls", [])
        if not calls:
            return {"ok": called >= 5, "calls": called, "steps": step + 1,
                    "final": msg.get("content", "")[:300]}
        for c in calls:
            called += 1
            name = c["function"]["name"]
            result = "07:00:00Z" if name == "get_time" else "42"
            messages.append({"role": "assistant", "content": "", "tool_calls": [c]})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    return {"ok": called >= 5, "calls": called, "steps": 8, "final": ""}


def think_check() -> dict:
    resp, _ = post("/v1/chat/completions", {
        "model": "local", "reasoning_effort": "high", "max_tokens": 256,
        "messages": [{"role": "user", "content": "Think step by step: what is 12*12? Then answer."}],
    })
    msg = resp["choices"][0]["message"]
    return {"ok": "<think>" not in msg["content"] and bool(msg.get("reasoning_content")),
            "content_has_think": "<think>" in msg["content"],
            "reasoning_captured": bool(msg.get("reasoning_content"))}


def rollover_check() -> dict:
    # force a large payload; proxy compares against CONTEXT_SIZE*ROLLOVER_RATIO
    big = ("system architecture decision file tree hypothesis error check " * 6000)[:310000]
    resp, headers = post("/v1/chat/completions", {
        "model": "local", "max_tokens": 128, "temperature": 0,
        "messages": [{"role": "user", "content": "Summarize the current objective.\n" + big}],
    }, )
    hdr = headers.get("x-context-rollover") or headers.get("X-Context-Rollover")
    return {"ok": hdr == "1" or bool(resp.get("rollover")),
            "header": hdr, "rollover": bool(resp.get("rollover"))}


def main() -> None:
    results = {"tool_chain": tool_chain(), "think_isolation": think_check(),
               "forced_rollover": rollover_check()}
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("ALL_PASS=", all(v.get("ok") for v in results.values()))


if __name__ == "__main__":
    main()
