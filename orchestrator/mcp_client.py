"""Minimal MCP stdio client (JSON-RPC 2.0): initialize -> tools/list -> tools/call."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from tools import canonical_tool_call


class MCPClient:
    def __init__(self, command: list[str], env: dict[str, str] | None = None):
        self.command = command
        self.env = env
        self.proc: asyncio.subprocess.Process | None = None
        self._id = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=self.env,
        )
        await self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "local-bonsai-orchestrator", "version": "1.0.0"},
        })
        await self._notify("notifications/initialized", {})

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()

    async def _request(self, method: str, params: dict) -> Any:
        assert self.proc and self.proc.stdin and self.proc.stdout
        self._id += 1
        rid = self._id
        async with self._lock:
            self.proc.stdin.write(
                (json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n").encode()
            )
            await self.proc.stdin.drain()
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("MCP server closed stdout")
                msg = json.loads(line)
                if msg.get("id") == rid:
                    if "error" in msg:
                        raise RuntimeError(str(msg["error"]))
                    return msg.get("result")

    async def _notify(self, method: str, params: dict) -> None:
        assert self.proc and self.proc.stdin
        async with self._lock:
            self.proc.stdin.write(
                (json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n").encode()
            )
            await self.proc.stdin.drain()

    async def tool_specs(self) -> list[dict]:
        result = await self._request("tools/list", {})
        out = []
        for t in result.get("tools", []):
            out.append({"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            }})
        return out

    async def call(self, name: str, args: dict, call_id: str | None = None) -> dict:
        result = await self._request("tools/call", {"name": name, "arguments": args})
        content = "".join(
            b.get("text", "") for b in result.get("content", []) if b.get("type") == "text"
        )
        call = canonical_tool_call(name, args, call_id)
        return {"role": "tool", "tool_call_id": call["id"], "name": name, "content": content,
                "_ok": not result.get("isError", False)}
