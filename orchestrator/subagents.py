"""Role-based subagent protocol: narrow system prompts, bounded budgets, explicit handoff."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import ROOT
from engine_client import EngineClient
from prompts import COGNITIVE_FRAME
from reasoning import parse_message

ROLES_PATH = ROOT / "config" / "subagents.json"


def roles() -> dict[str, Any]:
    try:
        return json.loads(ROLES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def system_prompt(role: str, task: dict | None = None) -> str:
    cfg = roles().get(role, {})
    parts = [COGNITIVE_FRAME, cfg.get("instructions", f"You are the {role} subagent.")]
    if task:
        parts.append("CURRENT TASK:\n" + json.dumps(task, ensure_ascii=False, indent=2))
    parts.append("HANDOFF FORMAT: end with a JSON object {\"status\":\"done|blocked\",\"summary\":str,\"evidence\":[str],\"next\":str}. No other trailing text.")
    return "\n\n".join(parts)


async def dispatch(role: str, goal: str, context: str, engine: EngineClient, task: dict | None = None) -> dict[str, Any]:
    cfg = roles().get(role, {})
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt(role, task)},
            {"role": "user", "content": f"GOAL: {goal}\n\nCONTEXT:\n{context}"},
        ],
        "temperature": cfg.get("temperature", 0.4),
        "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "max_tokens": cfg.get("max_tokens", 4096),
        "reasoning_effort": cfg.get("effort", "xhigh"),
        "stream": False,
    }
    resp = await engine.chat(payload)
    msg = resp["choices"][0]["message"]
    parsed = parse_message(str(msg.get("content", "")))
    handoff: dict[str, Any] = {"status": "unknown", "summary": parsed.content[-2000:], "evidence": [], "next": ""}
    raw = parsed.content
    start, end = raw.rfind("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start:end + 1])
            if "status" in obj:
                handoff = obj
        except json.JSONDecodeError:
            pass
    handoff["role"] = role
    handoff["reasoning"] = parsed.reasoning
    return handoff
