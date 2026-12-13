"""Strict OpenAI tool-call validation, text-tag repair, parallel local tool execution, MCP bridge."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from config import ROOT

ToolHandler = Callable[[dict], Awaitable[Any]]


def canonical_tool_call(name: str, args: Any, call_id: str | None = None, raw: str = "") -> dict:
    if not isinstance(args, dict):
        try:
            args = json.loads(args) if isinstance(args, str) else {}
        except (json.JSONDecodeError, TypeError):
            args = {}
    digest = hashlib.sha256(
        f"{name}|{json.dumps(args, sort_keys=True, ensure_ascii=False)}".encode()
    ).hexdigest()[:16]
    return {
        "id": call_id or f"call_{digest}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        "_hash": digest,
        "_raw": raw,
    }


def normalize_tool_calls(
    native: list[dict] | None, text_tools: list[dict], allowed: set[str]
) -> tuple[list[dict], list[str]]:
    """Return (valid calls, errors). Silently drops unknown/malformed calls."""
    out: list[dict] = []
    errors: list[str] = []
    seen: set[str] = set()
    for src in (native or []) + text_tools:
        fn = src.get("function", src) if isinstance(src, dict) else {}
        name = fn.get("name") or src.get("name")
        if not isinstance(name, str) or not name:
            errors.append("tool_call without name dropped")
            continue
        if allowed and name not in allowed:
            errors.append(f"unknown tool '{name}' dropped")
            continue
        args = fn.get("arguments", src.get("arguments", "{}"))
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError:
                errors.append(f"malformed JSON args for '{name}' — dropped")
                continue
        else:
            parsed = args
        call = canonical_tool_call(name, parsed, src.get("id"), json.dumps(src, ensure_ascii=False))
        if call["id"] in seen:
            call["id"] = f"{call['id']}_{len(seen)}"
        seen.add(call["id"])
        out.append(call)
    return out, errors


class LocalTools:
    """Small audited tool set usable by the stress tests and MCP-less setups."""

    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()
        self.handlers: dict[str, ToolHandler] = {
            "get_time": self._get_time,
            "calculator": self._calculator,
            "list_workspace": self._list_workspace,
            "read_workspace_file": self._read_file,
            "write_workspace_file": self._write_file,
        }

    def specs(self) -> list[dict]:
        return [
            {"type": "function", "function": {"name": "get_time", "description": "Current UTC time.", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "calculator", "description": "Evaluate a safe arithmetic expression.", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
            {"type": "function", "function": {"name": "list_workspace", "description": "List files under C:\\LocalLLM.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "read_workspace_file", "description": "Read a UTF-8 text file under C:\\LocalLLM.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "write_workspace_file", "description": "Write a UTF-8 text file under C:\\LocalLLM.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        ]

    @property
    def names(self) -> set[str]:
        return set(self.handlers)

    def _safe_path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not str(p).lower().startswith(str(self.root).lower() + "\\") and p != self.root:
            raise ValueError("path escapes workspace")
        return p

    async def _get_time(self, args: dict) -> Any:
        return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    async def _calculator(self, args: dict) -> Any:
        expr = str(args.get("expression", ""))
        allowed = set("0123456789+-*/(). ")
        if not expr or any(c not in allowed for c in expr):
            raise ValueError("expression contains unsupported characters")
        return {"result": eval(compile(expr, "<calc>", "eval"), {"__builtins__": {}}, {"math": math})}

    async def _list_workspace(self, args: dict) -> Any:
        p = self._safe_path(str(args.get("path", ".")))
        return {"entries": [str(x.relative_to(self.root)) for x in sorted(p.rglob("*"))][:200]}

    async def _read_file(self, args: dict) -> Any:
        p = self._safe_path(str(args.get("path", "")))
        return {"content": p.read_text(encoding="utf-8", errors="replace")[:20000]}

    async def _write_file(self, args: dict) -> Any:
        p = self._safe_path(str(args.get("path", "")))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return {"written": str(p.relative_to(self.root)), "bytes": p.stat().st_size}

    async def execute(self, calls: list[dict]) -> list[dict]:
        async def one(call: dict) -> dict:
            fn = call["function"]
            name = fn["name"]
            try:
                args = json.loads(fn["arguments"])
                result = await self.handlers[name](args)
                payload = json.dumps(result, ensure_ascii=False)
                ok = True
            except Exception as exc:  # noqa: BLE001 - surface errors to the model
                payload = json.dumps({"error": str(exc)}, ensure_ascii=False)
                ok = False
            return {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": name,
                "content": payload,
                "_ok": ok,
            }

        return await asyncio.gather(*(one(c) for c in calls))
