"""Task graph + acceptance-criteria verification for the autonomous loop."""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

from store import StateStore


@dataclass
class Task:
    id: str
    title: str
    acceptance: str
    verify_cmd: str = ""
    status: str = "pending"   # pending | running | verified | blocked
    owner: str = "coder"
    depends_on: str = ""
    attempts: int = 0
    note: str = ""


class Planner:
    def __init__(self, store: StateStore):
        self.store = store

    async def init(self) -> None:
        await self.store.db.execute("""
            CREATE TABLE IF NOT EXISTS plans (
                id TEXT PRIMARY KEY, goal TEXT NOT NULL, created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS plan_tasks (
                plan_id TEXT NOT NULL, task_id TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(plan_id, task_id)
            );
        """)
        await self.store.db.commit()

    async def create(self, plan_id: str, goal: str, tasks: list[dict]) -> dict[str, Any]:
        await self.init()
        await self.store.db.execute(
            "INSERT OR REPLACE INTO plans(id,goal,created_at) VALUES(?,?,?)",
            (plan_id, goal, time.time()),
        )
        for raw in tasks:
            t = Task(**{k: raw.get(k, v) for k, v in asdict(Task("", "")).items()})
            await self.store.db.execute(
                "INSERT OR REPLACE INTO plan_tasks VALUES(?,?,?)",
                (plan_id, t.id, json.dumps(asdict(t), ensure_ascii=False)),
            )
        await self.store.db.commit()
        return {"plan_id": plan_id, "goal": goal, "tasks": len(tasks)}

    async def get(self, plan_id: str) -> dict[str, Any]:
        await self.init()
        cur = await self.store.db.execute("SELECT goal FROM plans WHERE id=?", (plan_id,))
        row = await cur.fetchone()
        cur2 = await self.store.db.execute(
            "SELECT payload FROM plan_tasks WHERE plan_id=? ORDER BY task_id", (plan_id,)
        )
        tasks = [json.loads(r[0]) for r in await cur2.fetchall()]
        done = sum(1 for t in tasks if t["status"] == "verified")
        return {"plan_id": plan_id, "goal": row[0] if row else "", "tasks": tasks,
                "progress": f"{done}/{len(tasks)}"}

    async def next_task(self, plan_id: str) -> dict | None:
        plan = await self.get(plan_id)
        done_ids = {t["id"] for t in plan["tasks"] if t["status"] == "verified"}
        for t in plan["tasks"]:
            if t["status"] == "verified":
                continue
            deps = [d for d in t["depends_on"].split(",") if d.strip()]
            if all(d in done_ids for d in deps):
                return t
        return None

    async def verify_task(self, plan_id: str, task_id: str) -> dict[str, Any]:
        plan = await self.get(plan_id)
        task = next((t for t in plan["tasks"] if t["id"] == task_id), None)
        if not task:
            return {"error": "unknown task"}
        cmd = task.get("verify_cmd", "")
        if not cmd:
            task["status"] = "verified"
            await self._save(plan_id, task)
            return {"task_id": task_id, "verified": True, "evidence": "no verify_cmd; accepted by caller"}
        try:
            proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
            ok = proc.returncode == 0
            evidence = (proc.stdout + proc.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            ok, evidence = False, "verify_cmd timed out after 600s"
        task["attempts"] += 1
        task["status"] = "verified" if ok else "blocked"
        task["note"] = evidence
        await self._save(plan_id, task)
        return {"task_id": task_id, "verified": ok, "evidence": evidence}

    async def _save(self, plan_id: str, task: dict) -> None:
        await self.store.db.execute(
            "UPDATE plan_tasks SET payload=? WHERE plan_id=? AND task_id=?",
            (json.dumps(task, ensure_ascii=False), plan_id, task["id"]),
        )
        await self.store.db.commit()
