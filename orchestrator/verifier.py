"""Loop detection + task-completion verifier (LLM judge with deterministic fallback)."""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config import SETTINGS
from engine_client import EngineClient
from prompts import VERIFIER_SYSTEM
from store import StateStore

log = logging.getLogger("verifier")


def signature_of(calls: list[dict]) -> list[tuple[str, str]]:
    out = []
    for c in calls:
        fn = c.get("function", {})
        name = fn.get("name", "")
        args = fn.get("arguments", "")
        digest = hashlib.sha256(f"{name}|{args}".encode()).hexdigest()[:16]
        out.append((digest, f"{name}({str(args)[:120]})"))
    return out


async def detect_loop(session_id: str, calls: list[dict], store: StateStore) -> tuple[bool, str]:
    sigs = signature_of(calls)
    if not sigs:
        return False, ""
    await store.record_hashes(session_id, sigs)
    for digest, sig in sigs:
        n = await store.hash_repeats(session_id, digest)
        if n >= 3:
            msg = (
                f"LOOP DETECTED: action '{sig}' repeated {n} times in this session. "
                "STOP repeating it. Change strategy, raise reasoning to high/xhigh, "
                "or report the blocker explicitly."
            )
            log.warning(msg)
            return True, msg
    return False, ""


async def verify(goal: str, messages: list[dict], engine: EngineClient) -> dict[str, Any]:
    tail = "".join(f"[{m.get('role')}] {str(m.get('content', ''))[:2000]}\n" for m in messages[-12:])
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": VERIFIER_SYSTEM},
            {"role": "user", "content": f"GOAL:\n{goal}\n\nTRANSCRIPT TAIL:\n{tail}"},
        ],
        "temperature": 0,
        "max_tokens": 512,
        "stream": False,
    }
    try:
        resp = await engine.chat(payload)
        raw = resp["choices"][0]["message"].get("content", "")
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(raw[start:end + 1])
            if isinstance(obj.get("complete"), bool):
                return obj
    except Exception as exc:  # noqa: BLE001
        log.warning("verifier LLM failed: %s", exc)
    last = messages[-1] if messages else {}
    complete = last.get("role") == "assistant" and not last.get("tool_calls")
    return {
        "complete": complete,
        "evidence": ["deterministic fallback: final assistant message without pending tool calls"],
        "missing": [] if complete else ["no final answer produced"],
    }
