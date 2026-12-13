"""Deterministic context compaction + state checkpoint + KV-cache rollover."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from compaction_fallback import deterministic_checkpoint
from config import SETTINGS
from engine_client import EngineClient
from engine_manager import EngineManager
from prompts import SUMMARIZER_SYSTEM
from store import StateStore

log = logging.getLogger("compaction")

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - offline fallback
    _ENC = None


def estimate_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    text = json.dumps(messages, ensure_ascii=False)
    if tools:
        text += json.dumps(tools, ensure_ascii=False)
    if _ENC:
        return len(_ENC.encode(text))
    return len(text) // 4 + 1


def _ser(m: dict) -> str:
    content = m.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return f"[{m.get('role', '?')}] {content}\n"


async def build_checkpoint(
    messages: list[dict], engine: EngineClient, max_chars: int = 8000
) -> dict[str, Any]:
    transcript = "".join(_ser(m) for m in messages)
    transcript = transcript[-max_chars:]
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": SUMMARIZER_SYSTEM},
            {"role": "user", "content": "TRANSCRIPT (most recent steps):\n" + transcript},
        ],
        "temperature": 0,
        "max_tokens": SETTINGS.summarizer_max_tokens,
        "stream": False,
    }
    try:
        resp = await engine.chat(payload)
        raw = resp["choices"][0]["message"].get("content", "")
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            obj = json.loads(match.group(0))
            required = {
                "global_goal", "architecture_decisions", "file_tree", "active_hypotheses",
                "completed", "remaining", "critical_errors_to_avoid", "next_actions", "open_questions",
            }
            if required.issubset(obj):
                log.info("checkpoint produced by LLM")
                return obj
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM summarizer failed (%s); using deterministic checkpoint", exc)
    return deterministic_checkpoint(messages)


def _recent_steps(messages: list[dict], n: int, max_chars: int = 6000) -> list[dict]:
    """Last N exchanges, truncated so a giant message cannot re-trigger rollover."""
    out: list[dict] = []
    for msg in reversed(messages):
        item = dict(msg)
        content = item.get("content")
        if isinstance(content, str) and len(content) > max_chars:
            item["content"] = content[:max_chars] + "\n[... truncated by context rollover ...]"
        if isinstance(content, list):
            item["content"] = str(content)[:max_chars]
        out.append(item)
        if item.get("role") == "user" and len(out) >= n:
            break
    out.reverse()
    return out


def checkpoint_to_system(checkpoint: dict[str, Any]) -> str:
    return (
        "=== STATE CHECKPOINT (authoritative; compacted context) ===\n"
        + json.dumps(checkpoint, ensure_ascii=False, indent=2)
        + "\n=== END CHECKPOINT — resume from NEXT ACTIONS without redoing completed work ==="
    )


async def maybe_compact(
    payload: dict[str, Any],
    session_id: str,
    store: StateStore,
    engine: EngineClient,
    manager: EngineManager,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """If threshold crossed: snapshot -> checkpoint -> hard KV reset -> new system context."""
    messages: list[dict] = payload.get("messages", [])
    tools = payload.get("tools")
    used = estimate_tokens(messages, tools)
    ratio = used / SETTINGS.context_size
    if used < SETTINGS.rollover_tokens:
        return payload, None

    log.warning("context %d/%d (%.1f%%) -> ROLLOVER", used, SETTINGS.context_size, ratio * 100)
    checkpoint = await build_checkpoint(messages, engine)
    ref = await store.save_snapshot(session_id, used, checkpoint, messages)

    await manager.restart()  # atomic KV cache reset (process restart, fresh slots)

    recent = _recent_steps(messages, SETTINGS.keep_recent_steps)
    new_messages: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            new_messages.append(m)
            break
    new_messages.append({"role": "user", "content": checkpoint_to_system(checkpoint)})
    new_messages.extend(recent)

    new_payload = dict(payload)
    new_payload["messages"] = new_messages
    if "max_tokens" not in new_payload:
        new_payload["max_tokens"] = SETTINGS.max_tokens
    info = {
        "compacted": True,
        "tokens_before": used,
        "threshold": SETTINGS.rollover_tokens,
        "ratio": round(ratio, 3),
        "snapshot": ref,
        "checkpoint": checkpoint,
        "messages_after": len(new_messages),
    }
    return new_payload, info
