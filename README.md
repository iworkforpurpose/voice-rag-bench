# voice-rag-bench

A domain-agnostic, real-time multilingual Voice RAG benchmarking platform (English, Devanagari Hindi, Romanized Hinglish) sharing one hybrid retrieval, guardrail, and telemetry engine ([packages/rag_core](packages/rag_core/)) across LiveKit Agents and Pipecat. Built around a 16-document admissions pack with live WebRTC DataChannel citations, per-hop latency instrumentation, and reproducible offline and API benchmarks.

[Live Playground](https://voice-rag-bench.vercel.app) · [Benchmarks](https://voice-rag-bench.vercel.app/benchmarks) · [100-Q Eval Explorer](https://voice-rag-bench.vercel.app/evals) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

![voice-rag-bench live playground, citations, telemetry waterfall, benchmarks, and evals walkthrough](docs/assets/demo-preview.gif)

## Key Results

- **Hybrid Retrieval ([docs/eval_latest.json](docs/eval_latest.json), 100 queries, `top_k=5`)**: 98.8% Recall@5, 100.0% HitRate@5, and 0.963 MRR at 4.5 ms p50 (6.3 ms p95), with 100.0% archived-document filtering precision (0 leaks) and 100.0% prompt-injection detection.
- **Grounded Generation (`--mode full`, `gemini-3.5-flash-lite`)**: 98.5% faithfulness, 96.3% answer correctness, 100.0% refusal accuracy (15/15), 98.0% script compliance, and 100.0% spoken conciseness.
- **Measured Latency Cuts ([docs/benchmarks.json](docs/benchmarks.json))**: Pre-turn context injection cuts combined LLM TTFT p50 by 679 ms (-41.8%, 944 ms vs 1,622 ms) over two-hop tool calling on matched English pairs, and switching default TTS from `eleven_v4` to `eleven_v4_turbo` cuts streaming TTFB p50 by 697 ms (338 ms vs 1,035 ms) at 25% lower TTS cost.
- **Post-ASR Retrieval Resilience**: Across 15 bilingual audio clips transcribed with Deepgram Nova-3 Multi (13 domain keyterms + smart formatting), multilingual MiniLM embeddings preserve 100.0% Post-ASR Recall@5 (0.0 recall drop vs clean text, 0.967 MRR) while reducing Hindi WER from 19.4% to 17.5%.
- **Modeled Stack Cost**: $0.088/min blended ($0.0877/min, or $87.70 per 1,000 min/mo) for Deepgram Nova-3 Multi + Gemini Flash + ElevenLabs `eleven_v4_turbo`, computed deterministically from published vendor rates.

## Architecture

![voice-rag-bench System Architecture](docs/architecture/system-diagram.svg)

- **Voice Pipeline**: Browser WebRTC audio streams via LiveKit Cloud (`ap-south`) into [agent/src/agent.py](agent/src/agent.py) through `BVC()` noise cancellation, Silero VAD, Deepgram Nova-3 (`language="multi"`, `smart_format=True`, 13 domain keyterms), pre-turn hybrid RAG, `gemini-3.5-flash-lite` (`thinking_level="minimal"`), and ElevenLabs `eleven_v4_turbo` with streaming TTS sanitization and a `MAX_SESSION_SECONDS=180` cap.
- **WebRTC DataChannel Sideband**: Grounded `rag.citations` chunks and per-hop `rag.telemetry` records publish asynchronously over reliable DataChannels, keeping Markdown tables, scores, and URLs out of spoken audio while updating the live UI panels.
- **Pipecat Framework Parity**: [services/pipecat_parity/runner.py](services/pipecat_parity/runner.py) runs Pipecat's `PipelineWorker` over the exact same `packages/rag_core` retriever, injection gate, voice formatter, and telemetry schema to isolate orchestration from core RAG logic without claiming unmeasured orchestrator latency deltas.

```text
├── packages/rag_core/             # Hybrid dense+BM25 RRF retriever, chunker, guardrails, telemetry
├── data/packs/pacific_crest_uni/  # 16 Markdown knowledge-pack documents with YAML frontmatter
├── agent/                         # LiveKit Agents voice runtime and unit tests
├── services/pipecat_parity/       # Thin Pipecat parity runner sharing packages/rag_core
├── web/                           # Next.js 15 app (/, /benchmarks, /evals, /api/token)
└── eval/ & docs/                  # 100-Q eval, live API ablations, SVG/GIF, JSON reports
```

## What Broke & What Changed

- **Tool-Calling Two-Hop Latency Tax & Preemptive Generation Trade-Off**: In tool-calling mode, Gemini spent 746 ms p50 deciding to invoke `search_knowledge_base` before retrieval and an 860 ms p50 second-pass answer TTFT (1,622 ms combined p50). Moving retrieval into the pre-turn hook (with a text/debugger fallback) drops combined TTFT to 944 ms p50 (-679 ms / -41.8%). On `livekit-agents==1.9.7`, `preemptive_generation` is explicitly disabled in both modes because speculative generations start before pre-turn context injection, invalidating injected context at end-of-turn and risking duplicate `rag.citations` events.
- **Live Streaming TTFB Caught an 841 ms TTS Bottleneck**: Benchmarking live persistent-TLS streams showed `eleven_v4` averaged 1,035 ms p50 TTFB (1,310 ms p95, +841 ms over `eleven_flash_v2_5`) at $0.096/min TTS cost. Switching default TTS to `eleven_v4_turbo` keeps the same `/v1/text-to-dialogue/stream` endpoint while cutting TTFB to 338 ms p50 (455 ms p95)—saving 697 ms p50 (-854 ms p95) and 25% TTS cost ($0.072/min).
- **LiveKit Cloud 3.9 / 4 GiB Idle Memory Spike**: `AgentServer` defaults production idle workers to the host vCPU count (`prod_default=12` on Cloud), prewarming 12 ONNX + Silero VAD workers and driving idle memory to 3.9 / 4 GiB. Pinning `num_idle_processes=1`, restricting ONNX Runtime to a single prewarm thread, and calling `gc.collect()` in [agent/src/agent.py](agent/src/agent.py) lowered idle memory to 2.02 GiB.
- **`TurnTelemetryTracker` `speech_id` Corruption**: Non-answer utterances sent via `session.say()` (startup greetings, tool-call bridge phrases, timeout notices) previously emitted TTS metrics that finalized and wiped active turn accumulators, leaving `rag.telemetry` with zeroed EOT, RAG, and LLM timings. [agent/src/telemetry_bridge.py](agent/src/telemetry_bridge.py) now buckets metrics by `speech_id`, explicitly ignores non-answer speech handles, and discards orphan TTS events.
- **Four Multilingual Retrieval & STT Fixes Caught by Eval**:
  - *MiniLM 128-token truncation (`q073`)*: `paraphrase-multilingual-MiniLM-L12-v2` silently truncated long policy chunks, missing tail scholarship exclusions. Fixed with overlapping max-pooled embedding windows (500-char threshold, 90-word windows, 60-word stride).
  - *RRF `doc_repeat_decay` (`0.85 -> 0.90`)*: Raising decay to 0.90 (with a 2-chunk per-doc cap) stopped premature cross-document chunk eviction on multi-hop Indian-CGPA, fee, and scholarship queries, lifting `--mode full` correctness from 90.7% to 96.3%.
  - *21 NFC Devanagari stopwords*: Off-topic Hindi queries previously cleared the BM25 confidence threshold on common function words (`की`, `हैं`, `पर`, `क्या`). Filtering 21 NFC-normalized Devanagari stopwords during tokenization restored 100.0% Hindi refusal accuracy.
  - *Deepgram `smart_format=True` and keyterms*: Production Deepgram STT previously left `smart_format` at the SDK default (`False`) and omitted `CGPA` and `AUD` from the 13 domain keyterms; enabling both lifted Hindi domain-term recognition from 66.7% to 77.8% and cut Hindi WER from 19.4% to 17.5%.
- **Why Tavus Video Avatars Were Removed**: In commit `5c3f2b6`, Tavus CVI ($0.350/min) accounted for 76%–80% of blended per-minute COGS versus $0.088/min voice-only, crowded mobile viewports needed for live citations and the latency HUD, and added zero retrieval or grounding gain.

## 100-Question Bilingual Evaluation

Executed with [eval/run_eval.py](eval/run_eval.py) in `--mode full` (`top_k=5`, `paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF, 4.5 ms p50 / 6.3 ms p95 retrieval, saved in [docs/eval_latest.json](docs/eval_latest.json)):

| Slice | N (Ans / Ref) | Recall@5 | HitRate@5 | MRR | Archived Prec. | Full Refusal | Faithfulness | Correctness | Script / Concise |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | 100 (85 / 15) | 98.8% | 100.0% | 0.963 | 100.0% | 100.0% | 98.5% | 96.3% | 98.0% / 100.0% |
| English (`en`) | 60 (51 / 9) | 98.5% | 100.0% | 0.980 | 100.0% | 100.0% | 99.3% | 97.8% | 100.0% / 100.0% |
| Hindi (`hi`) | 25 (22 / 3) | 98.9% | 100.0% | 0.977 | 100.0% | 100.0% | 95.6% | 91.5% | 96.0% / 100.0% |
| Hinglish (`hinglish`) | 15 (12 / 3) | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | 100.0% | 98.7% | 93.3% / 100.0% |

- **Self-judge fallback**: Evaluation used `judge_model="gemini-3.5-flash-lite"` because Gemini Free-Tier caps non-lite reasoning models at 20 requests/day (`--judge-model` overrides this when paid quota is available).
- **Residual failures**: `q085` (Hindi off-topic refusal drifted into Urdu script, 0.50 faithfulness/correctness), `q091` (Hinglish admissions mixed one Devanagari word `"घटकर"`), `q058` (MBBS/Dentistry bypassed the deterministic retrieval refusal gate though Gemini refused accurately in full mode), and partial cross-doc/visa recall or numeric synthesis errors (`q033` 0.50 recall, `q048` 0.75 recall / 0.60 correctness, `q082` 0.75 recall / 0.67 correctness, `q046` 0.66 correctness, `q080` 0.30 correctness).

## Measured Ablations & Unit Economics

All latency and ASR metrics below come from live API execution via [eval/run_audio_bench.py](eval/run_audio_bench.py) in `--mode measured` ([docs/benchmarks.json](docs/benchmarks.json), `schema_version: "2.0"`) with zero synthetic fallbacks.

### Ablation A — Pre-Turn vs. Tool-Call RAG (`gemini-3.5-flash-lite`, Matched `n=6` EN Pairs)

Mid-run Gemini Free-Tier quota exhaustion (`HTTP 429`, 500 RPD) capped full completions at 9/15 `pre_turn` (with rate-limit throttling on the tail) and 6/15 `tool_call` (6/6 invoked `search_knowledge_base`: 746 ms p50 tool decision + 20 ms p50 RAG + 860 ms p50 answer TTFT). Uncompleted queries record `null` latencies.

| Cohort (`n=6` Matched EN Pairs) | Combined TTFT p50 | Combined TTFT p95 | Combined TTFT Mean |
| :--- | ---: | ---: | ---: |
| `pre_turn` (Single-Hop) | 944 ms | 1,330 ms | 993 ms |
| `tool_call` (Two-Hop) | 1,622 ms | 1,836 ms | 1,642 ms |
| **Savings (`tool_call - pre_turn`)** | **-679 ms (-41.8%)** | **-506 ms (-27.6%)** | **-649 ms (-39.5%)** |

### Ablation B — ElevenLabs Streaming TTS TTFB (`n=10`, Alexandra Voice, `mp3_22050_32`)

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs. Flash | Total Synth p50 | TTS $/min |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eleven_flash_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 194 ms | 204 ms | Baseline | 333 ms | $0.072 |
| `eleven_turbo_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 316 ms | 384 ms | +123 ms | 336 ms | $0.072 |
| `eleven_v4_turbo` (default) | `POST /v1/text-to-dialogue/stream` | 338 ms | 455 ms | +144 ms | 1,484 ms | $0.072 |
| `eleven_v4` | `POST /v1/text-to-dialogue/stream` | 1,035 ms | 1,310 ms | +841 ms | 3,753 ms | $0.096 |

### Ablation C — Deepgram Nova-3 Multi STT & Post-ASR Retrieval (`n=15` Clips: 6 EN, 5 HI, 4 Hinglish)

| Variant (`REST /v1/listen`, `smart_format=true`) | STT p50 / p95 | Norm. WER | Hindi WER | Norm. CER | Domain Terms | Clean -> Post-ASR Recall@5 | Post-ASR MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `without_keyterms` | 826 / 1,104 ms | 29.8% | 19.4% | 24.9% | 53.3% (16/30) | 100.0% -> 100.0% | 0.967 |
| `with_keyterms` (13 terms) | 813 / 1,455 ms | 29.4% | 17.5% | 24.4% | 56.7% (17/30) | 100.0% -> 100.0% | 0.967 |

Hinglish raw WER (~60%: 59.1% -> 60.2%) is largely a script mismatch because ground-truth queries are stored in Romanized Latin while Nova-3 `language=multi` emits spoken Hindi words and digits in Devanagari; multilingual MiniLM embeddings absorb the script difference so Post-ASR Recall@5 stays 100.0%.

### Monthly Unit Economics (Modeled from Published Vendor Pricing Only)

Computed deterministically in [packages/rag_core/src/rag_core/telemetry.py](packages/rag_core/src/rag_core/telemetry.py) assuming 3.0 turns/min, 1,200 input tokens/turn, 120 output tokens/turn, 320 TTS chars/turn, and $0.010/min runtime (LiveKit Cloud or Pipecat Cloud). These figures contain zero measured or extrapolated latency numbers.

| Voice Stack | Blended $/min | 1,000 min/mo | 10,000 min/mo |
| :--- | ---: | ---: | ---: |
| Deepgram Nova-3 Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo` | $0.0877 | $87.70 | $877.04 |
| Deepgram Flux Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo` | $0.0890 | $89.00 | $890.04 |
| Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4` | $0.1117 | $111.70 | $1,117.04 |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4` | $0.1130 | $113.00 | $1,130.04 |

## Try It Live (30-Second Script)

Open [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app), start a voice call, and run three turns:

1. **2027 Fees Archive Filter**: `"What are the 2027 annual and total tuition fees in AUD for MSc in Data Science and AI?"` — speaks A$46,500 annual / A$93,000 two-year total in 2–3 plain sentences and streams `pcu-02-msc-data-science-ai` (2027) on `rag.citations` without leaking archived 2026 fees.
2. **Hinglish Multi-Doc Join**: `"Mumbai University 7.8 CGPA pe MSc Data Science ki 2027 fees aur scholarship kitni milegi?"` — joins Indian grade conversion (`pcu-09`), merit scholarship tiers (`pcu-08`), and 2027 tuition (`pcu-02` / `pcu-06`), replying in Hinglish with updated citations and non-zero `rag.telemetry`.
3. **Barge-In + PR Refusal Trap**: Interrupt mid-reply (`min_words=2` endpointing), then ask `"Can Pacific Crest University guarantee Australian Permanent Residency (PR) after graduating?"` — agent stops immediately, refuses PR or visa guarantees, and points to official admissions or MARA-registered migration agents.

## Security & Local Setup

- **Token & Rate-Limit Guard**: [web/app/api/token/route.ts](web/app/api/token/route.ts) issues 5-minute JWTs (`TTL=300s`) pinned to configured `AGENT_NAME` room dispatch (rejecting unauthorized agent or deployment overrides with HTTP 400). [web/lib/token-guard.ts](web/lib/token-guard.ts) extracts client IP from trusted Vercel edge headers (`x-vercel-forwarded-for`, `x-real-ip`, right-most `x-forwarded-for`) and runs distributed Upstash Redis sliding-window rate limiting (`10 req / 10 min`, with rollback on rejected retries) in Vercel Production, falling back to an in-memory map in local development. The voice worker enforces `MAX_SESSION_SECONDS=180`.

```bash
# 1. Configure local secrets
cp .env.example .env.local
cp web/.env.example web/.env.local
# Populate LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, DEEPGRAM_API_KEY, GEMINI_API_KEY, ELEVEN_API_KEY

# 2. Run all 5 test suites & checks (39 rag_core + 26 agent + 3 pipecat_parity + 18 eval + 6 web = 92 tests; Node 24 required for web)
(cd packages/rag_core && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run mypy src && uv run pytest -v)
(cd agent && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run pytest -v)
(cd services/pipecat_parity && uv sync --locked && uv run ruff check . && uv run pytest -v && uv run python runner.py --dry-run)
uv run --project packages/rag_core pytest eval/ -v
(cd web && pnpm install --frozen-lockfile && pnpm lint && pnpm test && pnpm build)

# 3. Run non-destructive local eval & benchmark checks (writes to /tmp so committed docs/ reports stay untouched)
xmllint --noout docs/architecture/system-diagram.svg
uv run --project packages/rag_core python eval/run_eval.py --mode retrieval-only --min-recall 0.90 --min-refusal 0.90 --output /tmp/eval_check.json
uv run --project packages/rag_core python eval/run_audio_bench.py --mode offline --output /tmp/benchmarks_check.json

# 4. Run services locally
(cd agent && uv run src/agent.py dev)
(cd web && pnpm dev)
```
