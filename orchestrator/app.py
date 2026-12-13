"""OpenAI-compatible proxy: tool validation, reasoning isolation, reasoning budget,
infinite-context rollover, loop detection, autonomous verifier loop.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from compaction import estimate_tokens, maybe_compact
from config import SETTINGS
from engine_client import EngineClient
from engine_manager import EngineManager
from planner import Planner
from prompts import build_system_prompt, normalize_effort
from subagents import dispatch as dispatch_agent
from reasoning import ThinkFilter, parse_message
from store import StateStore
from tools import LocalTools, normalize_tool_calls
from verifier import detect_loop, signature_of, verify

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("orchestrator")

big_path = SETTINGS.model_path  # 27B
fast_path = Path(os.getenv("FAST_MODEL_PATH", str(big_path.parent / "Ternary-Bonsai-2-9B-PTQ1_0.gguf")))
big_manager = EngineManager(model_path=big_path, port=8082, context_size=32768)
fast_manager: EngineManager | None = (
    EngineManager(model_path=fast_path, port=8081,
                  context_size=int(os.getenv("FAST_CONTEXT", "16384")))
    if fast_path.exists() else None
)
default_name = "bonsai-2-9b" if fast_manager else "bonsai-2.5-27b"
managers: dict[str, EngineManager] = {}
if fast_manager:
    managers["bonsai-2-9b"] = fast_manager
managers["bonsai-2.5-27b"] = big_manager
active_engine = {"name": default_name}
store = StateStore()
local_tools = LocalTools()


async def select_engine(model: str) -> tuple[EngineClient, EngineManager, str]:
    """Only one model fits in 6 GB VRAM: switch on demand (stop old, start new)."""
    name = "bonsai-2.5-27b" if "27b" in str(model).lower() else default_name
    target = managers[name]
    if active_engine["name"] != name:
        log.info("switching engine %s -> %s", active_engine["name"], name)
        await managers[active_engine["name"]].stop()
        await target.start()
        active_engine["name"] = name
    return target.client, target, name


@asynccontextmanager
async def lifespan(app: FastAPI):
    await store.__aenter__()
    await managers[default_name].start()
    log.info("proxy ready at http://%s:%s; models=%s", SETTINGS.proxy_host,
             SETTINGS.proxy_port, list(managers))
    yield
    for m in managers.values():
        await m.shutdown()
    await store.__aexit__(None, None, None)


app = FastAPI(title="Bonsai Local Orchestrator", version="1.0.0", lifespan=lifespan)


def _session_id(req: Request, body: dict) -> str:
    return (
        req.headers.get("x-session-id")
        or body.get("session_id")
        or body.get("user")
        or "default"
    )[:128]


def _effort(body: dict) -> str:
    return str(body.pop("reasoning_effort", None) or body.pop("reasoningEffort", None) or "high").lower()


def _inject_system(body: dict, effort: str, rollover_note: str = "") -> None:
    frame = build_system_prompt(effort)
    model_effort, budget = normalize_effort(effort)
    body["chat_template_kwargs"] = {"reasoning_effort": model_effort}
    body["thinking_budget_tokens"] = budget
    if rollover_note:
        frame += "\n\n" + rollover_note
    messages: list[dict] = body.setdefault("messages", [])
    for m in messages:
        if m.get("role") == "system":
            m["content"] = frame + "\n\n" + str(m.get("content", ""))
            return
    messages.insert(0, {"role": "system", "content": frame})


def _allowed_tools(body: dict) -> set[str]:
    tools = body.get("tools") or []
    return {t.get("function", {}).get("name", "") for t in tools if isinstance(t, dict)} - {""}


def _clean(payload: dict) -> dict:
    """Strip internal flags before sending to the engine (keeps cache_prompt if user set it)."""
    return {k: v for k, v in payload.items() if k not in {"stream_options", "reasoning_effort", "reasoningEffort", "session_id"}}


async def _persist(session_id: str, messages: list[dict], assistant: str, meta: dict) -> None:
    await store.touch_session(session_id)
    for m in messages:
        if m.get("role") in {"user", "system"}:
            await store.append_turn(session_id, m["role"], str(m.get("content", ""))[:20000])
    await store.append_turn(session_id, "assistant", assistant[:20000], meta)


@app.get("/health")
async def health() -> dict[str, Any]:
    current = managers[active_engine["name"]]
    ok = await current.client.health()
    return {"status": "ok" if ok else "engine_down", "model": active_engine["name"],
            "engine": f"http://127.0.0.1:{current.port}",
            "models": list(managers), "context_size": current.context_size,
            "rollover_tokens": int(current.context_size * SETTINGS.rollover_ratio),
            "design_context": SETTINGS.design_context}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    data = []
    if fast_manager:
        data.append({
            "id": "bonsai-2-9b", "object": "model", "owned_by": "local",
            "meta": {"context_window": fast_manager.context_size, "quant": "PTQ1_0",
                     "decode_tps": 79.8, "role": "fast default"},
        })
    data.append({
        "id": "bonsai-2.5-27b", "object": "model", "owned_by": "local",
        "meta": {"context_window": SETTINGS.context_size, "quant": "PTQ1_0",
                 "decode_tps": 15.1, "role": "deep architect / hard tasks"},
    })
    return {"object": "list", "data": data}


@app.get("/state/{session_id}")
async def state(session_id: str) -> dict[str, Any]:
    return await store.stats(session_id)


@app.post("/v1/compact")
async def compact_now(req: Request) -> dict[str, Any]:
    body = await req.json()
    sid = _session_id(req, body)
    selected = str(body.get("model", ""))
    _, mgr, _ = await select_engine(selected)
    body["model"] = "local"
    _inject_system(body, _effort(body))
    payload, info = await maybe_compact(body, sid, store, mgr.client, mgr)
    await _persist(sid, payload["messages"], "[compacted]", {"compaction": info})
    return info or {"compacted": False, "tokens": estimate_tokens(payload["messages"])}


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    sid = _session_id(req, body)
    effort = _effort(body)
    requested_model = str(body.get("model", ""))
    engine, manager, engine_name = await select_engine(requested_model)
    if body.get("stream"):
        return await _stream(body, sid, effort, engine, manager)

    body["model"] = "local"
    body.setdefault("temperature", SETTINGS.temperature)
    body.setdefault("top_p", SETTINGS.top_p)
    body.setdefault("top_k", SETTINGS.top_k)
    body.setdefault("min_p", SETTINGS.min_p)
    body.setdefault("presence_penalty", SETTINGS.presence_penalty)
    body.setdefault("repeat_penalty", SETTINGS.repeat_penalty)
    body.setdefault("max_tokens", SETTINGS.max_tokens)
    _inject_system(body, effort)

    payload, info = await maybe_compact(body, sid, store, engine, manager)
    payload = _clean(payload)

    # up to 2 loop-correction retries
    for attempt in range(3):
        resp = await engine.chat(payload)
        choice = resp["choices"][0]
        msg = choice.get("message", {})
        parsed = parse_message(str(msg.get("content", "")))
        native_reasoning = msg.get("reasoning_content")
        if native_reasoning:
            parsed.reasoning.insert(0, str(native_reasoning))
        calls, errors = normalize_tool_calls(
            msg.get("tool_calls"), parsed.text_tools, _allowed_tools(payload)
        )
        looping, warning = await detect_loop(sid, calls, store)
        if not looping or attempt == 2:
            break
        payload["messages"].append({"role": "user", "content": warning})
        payload["messages"].append({"role": "assistant", "content": ""})
        log.warning("loop correction retry %s/%s", attempt + 1, 2)
        if warning and not parsed.content:
            parsed.content = warning

    out_msg: dict[str, Any] = {"role": "assistant", "content": parsed.content}
    if calls:
        out_msg["tool_calls"] = [{k: v for k, v in c.items() if not k.startswith("_")} for c in calls]
    if parsed.reasoning:
        out_msg["reasoning_content"] = "\n".join(parsed.reasoning)
    choice["message"] = out_msg
    if calls:
        choice["finish_reason"] = "tool_calls"
    if errors:
        resp["tool_call_errors"] = errors
    if info:
        resp["rollover"] = {k: v for k, v in info.items() if k != "checkpoint"}
    await _persist(sid, payload["messages"], parsed.content,
                   {"reasoning": parsed.reasoning, "tool_calls": len(calls), "rollover": bool(info)})
    return JSONResponse(resp, headers={"X-Session-Id": sid,
                                       "X-Context-Rollover": "1" if info else "0"})


async def _stream(body: dict, sid: str, effort: str, engine: EngineClient,
                  manager: EngineManager) -> StreamingResponse:
    body["model"] = "local"
    body.setdefault("temperature", SETTINGS.temperature)
    body.setdefault("top_p", SETTINGS.top_p)
    body.setdefault("top_k", SETTINGS.top_k)
    body.setdefault("min_p", SETTINGS.min_p)
    body.setdefault("max_tokens", SETTINGS.max_tokens)
    _inject_system(body, effort)
    payload, info = await maybe_compact(body, sid, store, engine, manager)
    payload["stream"] = True
    payload = _clean(payload)

    filt = ThinkFilter()
    collected: dict[int, dict] = {}
    final_usage: dict | None = None
    final_finish: str | None = None
    native_reasoning: list[str] = []

    async def gen() -> AsyncIterator[str]:
        nonlocal final_usage, final_finish
        if info:
            yield ": rollover tokens_before=" + str(info["tokens_before"]) + "\n\n"
        try:
            async for line in engine.stream_chat(payload):
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta", {})
                if delta.get("reasoning_content"):
                    native_reasoning.append(str(delta["reasoning_content"]))
                if "content" in delta and delta["content"]:
                    text = filt.feed(delta["content"])
                    delta["content"] = text
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = collected.setdefault(idx, {"id": tc.get("id"), "function": {"name": "", "arguments": ""}})
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                    delta.pop("tool_calls", None)
                if obj.get("usage"):
                    final_usage = obj["usage"]
                if ch.get("finish_reason"):
                    final_finish = ch["finish_reason"]
                if delta:
                    yield "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
            tail = filt.finish()
            if tail:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": tail}, "index": 0}]}, ensure_ascii=False) + "\n\n"

            calls, errors = normalize_tool_calls(
                list(collected.values()),
                [json.loads(t) for t in filt.text_tools if t.strip().startswith("{")],
                _allowed_tools(payload),
            )
            looping, warning = await detect_loop(sid, calls, store)
            if looping and warning:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": f"\n[{warning}]"}, "index": 0}]}, ensure_ascii=False) + "\n\n"
            final: dict[str, Any] = {"choices": [{"delta": {}, "index": 0,
                                                   "finish_reason": "tool_calls" if calls else (final_finish or "stop")}]}
            if calls:
                final["choices"][0]["delta"]["tool_calls"] = [
                    {k: v for k, v in c.items() if not k.startswith("_")} for c in calls
                ]
            if final_usage:
                final["usage"] = final_usage
            all_reasoning = filt.reasoning + native_reasoning
            if all_reasoning:
                final["choices"][0]["delta"]["reasoning_content"] = "\n".join(all_reasoning)
            if info:
                final["rollover"] = {k: v for k, v in info.items() if k != "checkpoint"}
            if errors:
                final["tool_call_errors"] = errors
            yield "data: " + json.dumps(final, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
            await _persist(sid, payload["messages"], "".join(filt.reasoning[:1]),
                           {"tool_calls": len(calls), "rollover": bool(info)})
        except Exception as exc:  # noqa: BLE001
            log.exception("stream failed")
            yield "data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Session-Id": sid,
                                      "X-Context-Rollover": "1" if info else "0",
                                      "Cache-Control": "no-cache"})


@app.post("/v1/plan")
async def create_plan(req: Request) -> dict[str, Any]:
    body = await req.json()
    tasks = body.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise HTTPException(400, "tasks array required")
    return await Planner(store).create(str(body.get("plan_id", "default")),
                                      str(body.get("goal", "")), tasks)


@app.get("/v1/plan/{plan_id}")
async def get_plan(plan_id: str) -> dict[str, Any]:
    return await Planner(store).get(plan_id)


@app.post("/v1/plan/{plan_id}/next")
async def next_task(plan_id: str) -> dict[str, Any]:
    task = await Planner(store).next_task(plan_id)
    if not task:
        return {"done": True, "task": None}
    return {"done": False, "task": task}


@app.post("/v1/plan/{plan_id}/verify/{task_id}")
async def verify_task(plan_id: str, task_id: str) -> dict[str, Any]:
    return await Planner(store).verify_task(plan_id, task_id)


@app.post("/v1/agents/dispatch")
async def agent_dispatch(req: Request) -> dict[str, Any]:
    body = await req.json()
    role = str(body.get("role", "coder"))
    eng, _, _ = await select_engine(str(body.get("model", "")))
    return await dispatch_agent(role, str(body.get("goal", "")),
                                str(body.get("context", "")), eng,
                                body.get("task"))


@app.post("/v1/autonomous")
async def autonomous(req: Request) -> dict[str, Any]:
    """Autonomous agent loop: act -> verify -> compact -> repeat until verified 100%."""
    body = await req.json()
    goal = str(body.get("goal", ""))
    if not goal:
        raise HTTPException(400, "goal required")
    sid = _session_id(req, body) + "-auto"
    engine, manager, _ = await select_engine(str(body.get("model", "")))
    max_iter = min(int(body.get("max_iterations", 12)), 50)
    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(str(body.get("reasoning_effort", "high")))},
        {"role": "user", "content": goal},
    ]
    trace: list[dict] = []
    for i in range(max_iter):
        payload = {"model": "local", "messages": messages, "temperature": 0.2,
                   "max_tokens": SETTINGS.max_tokens, "stream": False,
                   "tools": local_tools.specs()}
        payload, info = await maybe_compact(payload, sid, store, engine, manager)
        resp = await engine.chat(_clean(payload))
        msg = resp["choices"][0]["message"]
        parsed = parse_message(str(msg.get("content", "")))
        calls, _ = normalize_tool_calls(msg.get("tool_calls"), parsed.text_tools, local_tools.names)
        trace.append({"step": i, "text": parsed.content[:600],
                      "tool_calls": [c["function"]["name"] for c in calls], "rollover": bool(info)})
        if calls:
            results = await local_tools.execute(calls)
            messages.append({"role": "assistant", "content": parsed.content, "tool_calls": calls})
            messages.extend({"role": "tool", "tool_call_id": r["tool_call_id"],
                             "content": r["content"]} for r in results)
            await store.record_hashes(sid, signature_of(calls))
        else:
            messages.append({"role": "assistant", "content": parsed.content})
        verdict = await verify(goal, messages, engine)
        if verdict.get("complete"):
            return {"complete": True, "iterations": i + 1, "answer": parsed.content,
                    "evidence": verdict.get("evidence", []), "trace": trace}
        if i >= 2 and trace[-1]["tool_calls"] == trace[-2]["tool_calls"] == trace[-3]["tool_calls"]:
            messages.append({"role": "user", "content":
                             "LOOP DETECTED: identical tool calls for 3 steps. Change strategy immediately."})
    return {"complete": False, "iterations": max_iter, "answer": "", "trace": trace,
            "error": "verifier did not confirm completion within iteration budget"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=SETTINGS.proxy_host, port=SETTINGS.proxy_port,
                log_level="info", access_log=False)
