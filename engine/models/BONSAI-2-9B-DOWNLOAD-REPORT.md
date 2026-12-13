# Smaller-model acquisition report (RTX 4050 Laptop 6 GB)

Scope: files only in `C:\LocalLLM\engine\models\`. No server started, no benchmarks run.

## Acquired (primary)

- **File:** `C:\LocalLLM\engine\models\Ternary-Bonsai-2-9B-PTQ1_0.gguf`
- **Repo:** `prism-ml/Ternary-Bonsai-2-9B-gguf`
- **Source URL:** https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-PTQ1_0.gguf
- **Expected bytes:** 1,997,486,976 (1.86 GiB / 2.00 GB)
- **SHA256:** `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b` (from upstream `SHA256SUMS`)
- **Quantization / packing:** `PTQ1_0` — dense ternary trits, ~1.78 bits/weight, group size 128 with FP16 group scales, blockwise Hadamard rotation folded into weights. Smallest of the three GGUF packings; fastest decode on NVIDIA in PrismML's own measurements.
- **Model / architecture:** Ternary Bonsai 2 9B, derived from **Qwen3.5-9B** (architecture unchanged). ~8.95B language params, 32 blocks, hidden 4096, separate embedding + LM head, hybrid attention (24 linear-attention : 8 full-attention layers), SwiGLU MLP, RoPE, RMSNorm. Vision tower ~0.46B params (not included in the GGUF; separate mmproj file).
- **Context:** 262,144 tokens native (use a smaller `-c` in practice; 6 GB leaves limited KV budget).
- **License:** Apache 2.0.
- **Runtime requirement:** **PrismML llama.cpp fork required.** `PTQ1_0` is *not* in upstream llama.cpp (PR ggml-org/llama.cpp#29672 still open as of this report). Upstream refuses it as an unknown type. Latest PrismML release noted in docs: `prism-b12128-d7b2896` (Windows x64 CUDA 12.4 / 13.3 builds available).

## Acquired (upstream-compatible fallback)

- **File:** `C:\LocalLLM\engine\models\Ternary-Bonsai-2-9B-Q2_0.gguf`
- **Expected bytes:** 2,556,640,128 (2.38 GiB / 2.56 GB)
- **SHA256:** `1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d`
- **Quantization:** upstream `Q2_0` type, ~2.28 bits/weight. Same ternary weights, different storage layout.
- **Runtime requirement:** **stock llama.cpp `b11556` or newer** works (Bonsai 2 Hadamard support merged in upstream PR #29600, Oct 2026) — but older upstream builds load the file and emit gibberish. Also works on PrismML binaries. Upstream decode is slower than PrismML's kernels on the 27B (109 vs 150 tok/s on H200).

## Sampling recommendation (Bonsai 2 9B)

Thinking mode (default):
`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.0 --repeat-penalty 1.0 --repeat-last-n 64`

Non-thinking mode:
`--temp 0.7 --top-p 0.80 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1.0 --repeat-last-n 64`

- Presence penalty must be passed explicitly; there is no GGUF metadata key for it.
- Allow >= 8192 output tokens with thinking on (simple prompts can use 3000+ thinking tokens).
- Avoid greedy decoding (`temp 0`) with thinking on.
- For agents/tools, plain system message "You are a helpful assistant"; tools come through standard OpenAI-compatible `tools` array.
- Suggested launch flags: `-ngl 99 -fa on -c 32768`.
- Optional quantized KV cache on CUDA: `--cache-type-k q8_0 --cache-type-v q8_0`.

## MTP note

An MTP draft-head variant exists: `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf`, 2,675,410,720 bytes, SHA256 `c79fcdfaf6b7bf47089b50dadcfd11f9ce7d3e96adf3bbefde7912e5ef69e22b`. It uses the `PQ2_0` packing (PrismML-only) and needs `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0`. **Not downloaded:** local measurement says MTP regresses on this GPU, and plain PTQ1_0 is preferred. (A DFlash2 block drafter also exists but is slower on general chat.)

## Bonsai 2.5 9B

Does not exist. Bonsai 2.5 is only the 27B flagship; the 9B is "Bonsai 2 9B" (Qwen3.5-9B base).

## Fallback candidate 2: Qwen3.8-14B-Instruct GGUF — rejected

No official/unsloth `Qwen3.8-14B-Instruct-GGUF` repo exists. The only community quant is `mradermacher/Qwen3.8-14B-Instruct-Turbo-GGUF` (a pruned/distilled "Turbo" derivative) plus an imatrix `-i1-GGUF` repo. Exact sizes:

| Quant | Bytes | Fits 6 GB w/ ~500 MB KV (<=5.6 GB)? |
| - | -: | - |
| Q4_K_M | 9,158,235,968 | No |
| Q4_K_S | 8,687,851,328 | No |
| Q3_K_L | 7,972,495,168 | No |
| Q3_K_M | 7,457,382,208 | No |
| Q3_K_S | 6,837,083,968 | No |
| IQ3_M | 7,090,544,736 | No |
| IQ3_XXS | 6,308,864,096 | No |
| Q2_K | 6,091,376,448 | No (5.67 GiB, no KV room) |
| Q2_K_S | 5,859,706,976 | No (exceeds 5.6 GB target) |
| IQ2_M | 5,717,975,136 | Borderline, exceeds 5.6 GB target |
| IQ2_S | 5,397,135,456 | Yes — largest that meets <=5.6 GB, but 2-bit quality loss |
| IQ2_XS | 5,196,410,976 | Yes |
| IQ2_XXS | 4,867,706,976 | Yes |

Rationale: Qwen3.8-14B quants that fit are all 2-bit; Bonsai 9B PTQ1_0 is ~1.9 GiB, leaves roughly 4 GiB for KV cache at 262K context, and its ternary+Hadamard packing retains more quality per bit. Bonsai is therefore the better fit for 50-80 tok/s plus coding/agents on 6 GB.

## Verification status

- `Ternary-Bonsai-2-9B-PTQ1_0.gguf`: **VERIFIED** — 1,997,486,976 bytes (exact match), SHA256 `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b` matches upstream `SHA256SUMS`. Renamed from `.part` to final path.
- `Ternary-Bonsai-2-9B-Q2_0.gguf`: **VERIFIED** — 2,556,640,128 bytes (exact match), SHA256 `1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d` matches upstream `SHA256SUMS`. Renamed from `.part` to final path.

No server started, no benchmarks run.
