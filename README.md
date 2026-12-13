# Local Bonsai Inference Engine + Agent Orchestrator

OpenAI-compatible inference proxy over PrismML's llama.cpp fork (PTQ1_0 ternary weights), with
strict tool-call handling, reasoning isolation, infinite-context rollover and an autonomous
verify loop.

## Layout

```
engine/bin/          llama-server.exe + ggml DLLs (PrismML fork)
engine/models/       Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf (MTP draft head)
orchestrator/        FastAPI proxy, state store, compaction, tools, MCP, verifier
config/opencode.json OpenCode provider config (copy to project root)
scripts/             start + benchmark + stress tests
```

## Run

```powershell
Set-Location C:\LocalLLM
.\scripts\start_engine.ps1
# health: http://127.0.0.1:8080/health
```

Copy `config/opencode.json` into the project root that you open with OpenCode (or into
`%APPDATA%\opencode\opencode.json` for global use). Config reload is live; no restart needed.

## Key env vars

| Var | Default | Meaning |
|---|---|---|
| `CONTEXT_SIZE` | `32768` | Hardware-safe context cap (design target is 262144) |
| `ROLLOVER_RATIO` | `0.85` | Compaction trigger |
| `MTP` | `1` | Enables `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1` |
| `MODEL_PATH` | `...-PTQ1_0-mtp.gguf` | Use the MTP GGUF; plain one disables speculation |
| `EXTRA_ENGINE_ARGS` | `""` | Extra flags, e.g. `--cache-reuse 256 --ctx-checkpoints 8` |
| `LOCAL_API_KEY` | `local-sk-bonsai` | Bearer token for both proxy and engine |

Sampling (thinking mode, per PrismML spec): `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
presence_penalty=0.0, repetition_penalty=1.0`. `reasoning_effort`: model natively supports only
`xhigh` and `medium`; `high` maps to `xhigh`, `low/off` map to `medium` with a token budget.

## Endpoints

- `GET /v1/models`, `GET /health`, `GET /state/{session_id}`
- `POST /v1/chat/completions` (stream + native tool_calls; extra field `reasoning_content`)
- `POST /v1/compact` — manual checkpoint + KV reset
- `POST /v1/autonomous` — act → verify → compact loop until verified complete

## Tests

```powershell
python scripts/bench.py          # 10K / 128K / 256K prefill+decode
python scripts/stress_test.py    # 5+ tool calls, <think> isolation, forced rollover
# forced rollover test:
$env:CONTEXT_SIZE = "8192"; .\scripts\start_engine.ps1
```

## Abliteration audit (Go/No-Go: NO-GO)

Directional ablation computes a refusal direction `r` in FP activation space and updates weights
`W ← W − (W·r̂)r̂`. Bonsai stores language weights as ternary `{−1,0,+1}` with one FP16 scale per
128 weights. The projection produces per-weight deltas far below one quantization step; rounding
back to the ternary alphabet erases them, while dequantizing/re-quantizing the full model destroys
calibration. Therefore no directional ablation is applied — it is mathematically incompatible with
this format. Refusal management stays at the system-prompt level (`prompts.py`), with zero weight
changes. No A/B benchmark is run because there is no candidate patch to validate.

A/B protocol if a future FP16/Q8 candidate is ever tested: SWE-bench Verified, Terminal-Bench 2.1,
BFCL v3/v4, τ³-Bench — pass gate is ≥99% of baseline on all four, plus zero regression on the
5-step tool-chain test in `scripts/stress_test.py`.

## Titan — single-binary CLI (Rust)

```powershell
cargo build --release --manifest-path C:\LocalLLM\titan\Cargo.toml
titan install          # copies titan.exe to %LOCALAPPDATA%\Titan\bin and adds it to PATH
# in a NEW terminal, from ANY directory:
titan                  # engine + proxy + tray icon
titan chat             # terminal chat with the model
titan connect          # writes opencode.json in the current directory
titan status | titan stop
```

Rust role: zero-copy SSE proxy, strict tag stripping, engine supervisor, tray icon, terminal REPL.
Inference kernels remain the proven PrismML llama.cpp CUDA kernels — a from-scratch Rust attention
engine would not beat them within this time budget and cannot load PTQ1_0 ternary weights.

## Task planning / sub-agents

See `PLAN.md`, `config/subagents.json`, `orchestrator/planner.py`, and `/v1/plan`, `/v1/agents/dispatch`.

## Honest SLA note

**Measured on this machine (RTX 4050 Laptop 6 GB, driver 610.78):**

| Config | Prefill | Decode |
|---|---|---|
| Plain PTQ1_0, no MTP, KV q8_0, `-fa on` | ~37 tok/s | **15.1 tok/s** |
| MTP GGUF, `--spec-type draft-mtp`, n-max 3 | ~34 tok/s | **2.6 tok/s** (regression) |
| MTP GGUF, n-max 1, p-min 0.5 | ~20 tok/s | **11.4 tok/s** (regression) |
| Plain PTQ1_0, llama-cli, KV f16 | ~23 tok/s | **15.0 tok/s** |

MTP **hurts** on this GPU (draft overhead exceeds accepted-token savings), so it is OFF by default.
80+ tok/s and honest 256K are **not achieved**: decode is ~15 tok/s and prefill at 256K would take
~2 hours. Rollover cap is 32768 (trigger 27852). No weight abliteration is applied.
