"""Configuration for the local inference engine + agent orchestrator."""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # paths
    engine_bin: Path = Path(os.getenv("ENGINE_BIN", str(ROOT / "engine" / "bin" / "llama-server.exe")))
    # Measured on this RTX 4050 Laptop: MTP drafting REGRESSES decode (15 -> 5.9 tok/s),
    # so the fastest default is the plain GGUF with no speculative head. MTP stays opt-in.
    model_path: Path = Path(os.getenv("MODEL_PATH", str(ROOT / "engine" / "models" / "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")))
    mtp: bool = os.getenv("MTP", "0").lower() in {"1", "true", "yes", "on"}
    db_path: Path = Path(os.getenv("STATE_DB", str(ROOT / "orchestrator" / "state.db")))
    transcripts_dir: Path = Path(os.getenv("TRANSCRIPTS_DIR", str(ROOT / "orchestrator" / "transcripts")))

    # networking
    engine_host: str = os.getenv("ENGINE_HOST", "127.0.0.1")
    engine_port: int = _env_int("ENGINE_PORT", 8081)
    proxy_host: str = os.getenv("PROXY_HOST", "127.0.0.1")
    proxy_port: int = _env_int("PROXY_PORT", 8080)
    api_key: str = os.getenv("LOCAL_API_KEY", "local-sk-bonsai")

    # context sizing: design target 262144, hardware cap configured conservatively
    design_context: int = _env_int("DESIGN_CONTEXT", 262144)
    context_size: int = _env_int("CONTEXT_SIZE", 32768)
    rollover_ratio: float = _env_float("ROLLOVER_RATIO", 0.85)
    keep_recent_steps: int = _env_int("KEEP_RECENT_STEPS", 6)
    summarizer_max_tokens: int = _env_int("SUMMARIZER_MAX_TOKENS", 512)

    # generation defaults (Bonsai 2.5 / Qwen3.8 family)
    # Thinking-mode values from PrismML Bonsai 2.5 spec (instruct: 0.7/0.80)
    temperature: float = _env_float("DEFAULT_TEMPERATURE", 1.0)
    top_p: float = _env_float("DEFAULT_TOP_P", 0.95)
    top_k: int = _env_int("DEFAULT_TOP_K", 20)
    min_p: float = _env_float("DEFAULT_MIN_P", 0.0)
    presence_penalty: float = _env_float("DEFAULT_PRESENCE_PENALTY", 0.0)
    repeat_penalty: float = _env_float("DEFAULT_REPEAT_PENALTY", 1.0)
    max_tokens: int = _env_int("DEFAULT_MAX_TOKENS", 8192)

    # engine extras, e.g. "--mtp 1 --flash-attn on"
    extra_engine_args: tuple[str, ...] = field(
        default_factory=lambda: tuple(shlex.split(os.getenv("EXTRA_ENGINE_ARGS", "")))
    )

    @property
    def engine_base_url(self) -> str:
        return f"http://{self.engine_host}:{self.engine_port}"

    @property
    def rollover_tokens(self) -> int:
        return int(self.context_size * self.rollover_ratio)

    def engine_command(self) -> list[str]:
        cmd = [
            str(self.engine_bin),
            "-m", str(self.model_path),
            "--host", self.engine_host,
            "--port", str(self.engine_port),
            "-c", str(self.context_size),
            "-ngl", "99",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
            "--parallel", "1",
            "--jinja",
            "--no-webui",
            "--api-key", self.api_key,
        ]
        if self.mtp:
            cmd.extend([
                "--spec-type", "draft-mtp",
                "--spec-draft-n-min", "0",
                "--spec-draft-n-max", "3",
                "--spec-draft-p-min", "0.1",
            ])
        cmd.extend(self.extra_engine_args)
        return cmd


SETTINGS = Settings()
