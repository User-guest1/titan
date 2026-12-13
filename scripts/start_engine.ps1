$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "=== Bonsai Local Engine (PTQ1_0 + MTP) ==="
Write-Host "Proxy : http://127.0.0.1:8080/v1"
Write-Host "Health: http://127.0.0.1:8080/health"

# Hardware-safe defaults. Override via environment before launching:
#   $env:CONTEXT_SIZE = "8192"        # forced rollover stress test
#   $env:EXTRA_ENGINE_ARGS = "--mtp 1"  # exact MTP flag from llama-server --help
if (-not $env:EXTRA_ENGINE_ARGS) { $env:EXTRA_ENGINE_ARGS = "" }
if (-not $env:CONTEXT_SIZE) { $env:CONTEXT_SIZE = "32768" }
if (-not $env:ROLLOVER_RATIO) { $env:ROLLOVER_RATIO = "0.85" }

python -m uvicorn orchestrator.app:app --host 127.0.0.1 --port 8080 --log-level info
