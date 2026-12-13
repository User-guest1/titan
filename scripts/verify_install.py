"""Preflight: binaries, weights, exact CLI flags, proxy health."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path("C:/LocalLLM")
sys.path.insert(0, str(ROOT / "orchestrator"))
from config import SETTINGS  # noqa: E402

REQUIRED_FLAGS = [
    "--spec-type", "--spec-draft-n-max", "--spec-draft-p-min", "--cache-type-k",
    "--cache-type-v", "--flash-attn", "--parallel", "--jinja", "--api-key",
]


def main() -> None:
    report: dict[str, object] = {}
    exe = SETTINGS.engine_bin
    report["engine_bin"] = {"path": str(exe), "exists": exe.exists(),
                            "size_mb": round(exe.stat().st_size / 1e6, 1) if exe.exists() else 0}
    report["model"] = {"path": str(SETTINGS.model_path), "exists": SETTINGS.model_path.exists(),
                       "size_gb": round(SETTINGS.model_path.stat().st_size / 1e9, 2)
                       if SETTINGS.model_path.exists() else 0}
    if exe.exists():
        v = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30)
        report["version"] = (v.stdout + v.stderr).strip()[:600]
        h = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=30)
        help_text = h.stdout + h.stderr
        report["flags"] = {f: f in help_text for f in REQUIRED_FLAGS}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            report["proxy"] = json.load(r)
    except Exception as exc:  # noqa: BLE001
        report["proxy"] = {"error": str(exc)}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
