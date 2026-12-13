"""Supervise a llama-server child process; restart = atomic KV-cache reset."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from config import SETTINGS
from engine_client import EngineClient

log = logging.getLogger("engine-manager")


class EngineManager:
    def __init__(
        self,
        model_path: Path | None = None,
        port: int | None = None,
        context_size: int | None = None,
        mtp: bool | None = None,
    ) -> None:
        self.model_path = model_path or SETTINGS.model_path
        self.port = port or SETTINGS.engine_port
        self.context_size = context_size or SETTINGS.context_size
        self.mtp = SETTINGS.mtp if mtp is None else mtp
        self.proc: asyncio.subprocess.Process | None = None
        self.log_path = Path(__file__).resolve().parent / f"engine_{self.port}.log"
        self._fh = None
        self._lock = asyncio.Lock()
        self.client = EngineClient(base_url=f"http://127.0.0.1:{self.port}")
        self.cmd = self._build_command()

    def _build_command(self) -> list[str]:
        cmd = [
            str(SETTINGS.engine_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.context_size),
            "-ngl", "99",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
            "--parallel", "1",
            "--jinja",
            "--no-webui",
            "--api-key", SETTINGS.api_key,
        ]
        if self.mtp:
            cmd.extend([
                "--spec-type", "draft-mtp",
                "--spec-draft-n-min", "0",
                "--spec-draft-n-max", "3",
                "--spec-draft-p-min", "0.1",
            ])
        cmd.extend(SETTINGS.extra_engine_args)
        return cmd

    async def start(self) -> None:
        async with self._lock:
            await self._spawn()
            await self._wait_health(240.0)

    async def _spawn(self) -> None:
        if self.proc and self.proc.returncode is None:
            return
        self._fh = self.log_path.open("ab", buffering=0)
        creation = 0
        if hasattr(asyncio, "CREATE_NEW_PROCESS_GROUP"):
            creation |= asyncio.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        if hasattr(asyncio, "CREATE_NO_WINDOW"):
            creation |= asyncio.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            stdout=self._fh,
            stderr=asyncio.subprocess.STDOUT,
            creationflags=creation,
        )
        log.info("engine port=%s pid=%s", self.port, self.proc.pid)

    async def _wait_health(self, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            if await self.client.health():
                log.info("engine port=%s healthy", self.port)
                return
            await asyncio.sleep(0.5)
        raise RuntimeError(f"engine port={self.port} not healthy in {timeout}s; see {self.log_path}")

    async def stop(self) -> None:
        async with self._lock:
            if self.proc and self.proc.returncode is None:
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 20.0)
                except asyncio.TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
            if self._fh:
                self._fh.close()
                self._fh = None
            self.proc = None

    async def restart(self) -> None:
        log.info("rollover: restarting engine port=%s (KV cache reset)", self.port)
        await self.stop()
        await self.start()

    async def shutdown(self) -> None:
        await self.stop()
        await self.client.close()

    def tail_log(self, lines: int = 60) -> str:
        if not self.log_path.exists():
            return ""
        data = self.log_path.read_bytes()[-200_000:].decode("utf-8", "replace")
        return "\n".join(data.splitlines()[-lines:])
