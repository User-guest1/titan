"""Deterministic checkpoint extraction (no model call, no hallucinated facts)."""
from __future__ import annotations

import re
from typing import Any

FILE_RE = re.compile(r"([A-Za-z0-9_\-./\\]+\.(?:py|ts|tsx|js|jsx|json|md|yaml|yml|rs|go|cpp|h|sql|sh|ps1))")


def deterministic_checkpoint(messages: list[dict]) -> dict[str, Any]:
    goal = ""
    decisions: list[str] = []
    completed: list[str] = []
    remaining: list[str] = []
    errors: list[str] = []
    files: dict[str, str] = {}
    hypotheses: list[str] = []
    next_actions: list[str] = []

    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        if role == "user" and not goal:
            goal = content[:1200]
        for path in FILE_RE.findall(content):
            files.setdefault(path.replace("\\", "/"), "modified")
        low = content.lower()
        for line in content.splitlines():
            s = line.strip(" -*#\t")
            if not s:
                continue
            if "decision" in s.lower() or "решение" in low:
                if len(decisions) < 12:
                    decisions.append(s[:300])
            if re.match(r"^(done|completed|✅|выполнено)", s, re.I):
                completed.append(s[:300])
            if re.match(r"^(todo|remaining|next|осталось|дальше)", s, re.I):
                remaining.append(s[:300])
            if "error" in s.lower() or "traceback" in low or "ошибка" in low:
                if len(errors) < 12:
                    errors.append(s[:300])
            if "hypothesis" in s.lower() or "гипотеза" in low:
                hypotheses.append(s[:300])
            if re.match(r"^(next action|следующий шаг)", s, re.I):
                next_actions.append(s[:300])

    if not remaining:
        remaining = ["Continue and verify the original goal; no explicit remaining steps found."]
    if not next_actions:
        next_actions = remaining[:3]

    return {
        "global_goal": goal or "Preserve and complete the original user task.",
        "architecture_decisions": decisions[:12],
        "file_tree": [{"path": p, "status": s, "note": ""} for p, s in list(files.items())[:40]],
        "active_hypotheses": hypotheses[:10],
        "completed": completed[:20],
        "remaining": remaining[:20],
        "critical_errors_to_avoid": errors[:12],
        "next_actions": next_actions[:8],
        "open_questions": [],
    }
