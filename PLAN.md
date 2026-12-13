# Titan / Bonsai — task plan & sub-agent protocol

## Plan (quality gates)
| # | Task | Owner | Acceptance / verify |
|---|---|---|---|
| 1 | Hardware recon + model audit | recon agent | exact GPU/RAM/CUDA facts; NO-GO ablation verdict |
| 2 | PrismML binaries + MTP GGUF | infra agent | `llama-server --version`, flags present, file bytes ≥5.9 GB |
| 3 | Python OpenAI proxy + rollover + tools | coder | `python scripts/unit_smoke.py` exit 0 |
| 4 | Rust `titan` single-binary CLI + tray + chat + connect | rust agent | `cargo build --release` exit 0; `titan status` |
| 5 | Benchmark 10K / 128K / 256K | tester | measured: 15.1 tok/s decode, ~37 tok/s prefill; MTP regression → OFF; ≥80 tok/s NOT achievable on 6 GB |
| 6 | Tool chain + forced rollover stress | tester | `scripts/stress_test.py` ALL_PASS=True |
| 7 | OpenCode wiring | coder | `titan connect`, `/models`, 6-step tool chain |

## Sub-agent rules
- One task per agent, narrow system prompt from `config/subagents.json`.
- Every handoff MUST be JSON: `status, summary, evidence[], next`.
- `architect` never edits; `coder` never redesigns; `reviewer` never edits; `tester` runs commands.
- Reject handoff without evidence. Retry ≤2, then escalate to human.
- Loop guard: hash of `(role, task_id, tool_calls)`; ≥3 repeats ⇒ inject strategy-change directive.
- Verification is a command, not a claim. Exit 0 + concrete output = verified.

Endpoints: `POST /v1/plan`, `GET /v1/plan/{id}`, `POST /v1/plan/{id}/next`,
`POST /v1/plan/{id}/verify/{task}`, `POST /v1/agents/dispatch`.
