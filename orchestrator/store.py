"""Async SQLite state store: sessions, snapshots, full transcripts, loop hashes."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

from config import SETTINGS

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    goal TEXT NOT NULL DEFAULT '',
    rollovers INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    tokens_est INTEGER NOT NULL,
    checkpoint TEXT NOT NULL,
    transcript_ref TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS action_hashes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    hash TEXT NOT NULL,
    signature TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS hashes_session ON action_hashes(session_id, hash);
"""


class StateStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or SETTINGS.db_path
        self._db: aiosqlite.Connection | None = None
        self.transcripts_dir = SETTINGS.transcripts_dir
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self) -> "StateStore":
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA)
        await self._db.commit()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._db:
            await self._db.close()

    @property
    def db(self) -> aiosqlite.Connection:
        assert self._db is not None, "StateStore not opened"
        return self._db

    async def touch_session(self, session_id: str, goal: str = "") -> None:
        now = time.time()
        await self.db.execute(
            "INSERT INTO sessions(session_id,created_at,updated_at,goal) VALUES(?,?,?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at,"
            "goal=CASE WHEN excluded.goal<>'' THEN excluded.goal ELSE sessions.goal END",
            (session_id, now, now, goal),
        )
        await self.db.commit()

    async def append_turn(self, session_id: str, role: str, content: str, meta: dict | None = None) -> None:
        await self.db.execute(
            "INSERT INTO turns(session_id,ts,role,content,meta) VALUES(?,?,?,?,?)",
            (session_id, time.time(), role, content, json.dumps(meta or {}, ensure_ascii=False)),
        )
        await self.db.commit()

    async def record_hashes(self, session_id: str, items: list[tuple[str, str]]) -> None:
        now = time.time()
        await self.db.executemany(
            "INSERT INTO action_hashes(session_id,ts,hash,signature) VALUES(?,?,?,?)",
            [(session_id, now, h, sig) for h, sig in items],
        )
        await self.db.commit()

    async def hash_repeats(self, session_id: str, digest: str) -> int:
        cur = await self.db.execute(
            "SELECT COUNT(*) AS n FROM action_hashes WHERE session_id=? AND hash=?",
            (session_id, digest),
        )
        row = await cur.fetchone()
        return int(row["n"]) if row else 0

    async def save_snapshot(
        self, session_id: str, tokens_est: int, checkpoint: dict, transcript: list[dict]
    ) -> str:
        ts = time.time()
        ref = self.transcripts_dir / f"{session_id}_{int(ts)}.jsonl"
        with ref.open("w", encoding="utf-8") as fh:
            for msg in transcript:
                fh.write(json.dumps(msg, ensure_ascii=False) + "\n")
        await self.db.execute(
            "INSERT INTO snapshots(session_id,ts,tokens_est,checkpoint,transcript_ref) VALUES(?,?,?,?,?)",
            (session_id, ts, tokens_est, json.dumps(checkpoint, ensure_ascii=False), str(ref)),
        )
        await self.db.execute(
            "UPDATE sessions SET rollovers=rollovers+1, updated_at=? WHERE session_id=?", (ts, session_id)
        )
        await self.db.commit()
        return str(ref)

    async def stats(self, session_id: str) -> dict:
        cur = await self.db.execute(
            "SELECT rollovers,goal,created_at,updated_at FROM sessions WHERE session_id=?", (session_id,)
        )
        row = await cur.fetchone()
        cur2 = await self.db.execute(
            "SELECT COUNT(*) AS n FROM turns WHERE session_id=?", (session_id,)
        )
        n = await cur2.fetchone()
        return {
            "session_id": session_id,
            "rollovers": int(row["rollovers"]) if row else 0,
            "goal": row["goal"] if row else "",
            "turns": int(n["n"]) if n else 0,
        }
