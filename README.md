# voice-rag-bench

Domain-agnostic, real-time multilingual Voice RAG benchmarking platform (English, Devanagari Hindi, Romanized Hinglish) sharing one hybrid retrieval, guardrail, and telemetry engine ([`packages/rag_core/`](packages/rag_core/)) across LiveKit Agents ([`agent/`](agent/)) and Pipecat ([`services/pipecat_parity/`](services/pipecat_parity/)).

- **Live Playground**: [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app)
- **Measured Benchmarks**: [voice-rag-bench.vercel.app/benchmarks](https://voice-rag-bench.vercel.app/benchmarks) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/benchmarks.json`](docs/benchmarks.json)
- **100-Question Eval Explorer**: [voice-rag-bench.vercel.app/evals](https://voice-rag-bench.vercel.app/evals) · [`docs/eval_latest.json`](docs/eval_latest.json)

![voice-rag-bench live playground, citations, telemetry waterfall, benchmarks, and evals walkthrough](docs/assets/demo-preview.gif)

---

## System Architecture

![voice-rag-bench System Architecture](docs/architecture/system-diagram.svg)

- **WebRTC Audio Plane**: Browser audio streams over LiveKit Cloud SFU (`ap-south`) into [`agent/src/agent.py`](agent/src/agent.py) through `noise_cancellation.BVC()`, Silero VAD, Deepgram Nova-3 (`language="multi"`, `smart_format=True`, 13 domain `keyterm`s), Pre-Turn RAG (`on_user_turn_completed`, `4.49 ms` p50), `gemini-3.5-flash-lite` (`thinking_level="minimal"`), and ElevenLabs `eleven_v4_turbo` (Alexandra voice via `ELEVEN_VOICE_ID`, `337.7 ms` p50 TTFB) with `sanitize_voice_stream` in `tts_node` and a `180s` `MAX_SESSION_SECONDS` cap.
- **DataChannel Sideband**: Grounded [`rag.citations`](agent/src/telemetry_bridge.py) chunks and per-hop [`rag.telemetry`](agent/src/telemetry_bridge.py) timings emit asynchronously over reliable WebRTC DataChannels, keeping Markdown, URLs, and scores out of spoken TTS while driving live panels in [`citations-panel.tsx`](web/components/playground/citations-panel.tsx) and [`latency-waterfall-hud.tsx`](web/components/playground/latency-waterfall-hud.tsx).
- **Framework-Decoupling Parity**: [`services/pipecat_parity/runner.py`](services/pipecat_parity/runner.py) wires Pipecat's `PipelineWorker` to the exact same `rag_core` retriever, prompt-injection gate, voice formatter, and `TurnTelemetry` builder, isolating orchestration from retrieval and pricing logic.

---

## Engineering Decisions, Ablations & Bugs Caught

### 1. Eliminating the Two-Hop Tool Latency Tax (`-678.7 ms` / `-41.8%` p50)
- **Bottleneck**: Under `RAG_MODE="tool_call"`, Gemini performs a first pass just to emit `search_knowledge_base` (`745.7 ms` p50 decision hop) before local retrieval and a second streaming LLM call (`860.2 ms` p50 answer TTFT), pushing combined p50 TTFT to `1,622.5 ms`.
- **Implementation**: Default `RAG_MODE="pre_turn"` runs bilingual `detect_prompt_injection()` and `HybridRetriever.retrieve()` inside `VoiceRagAgent.on_user_turn_completed` (with a deduplicated `llm_node` fallback for text/debugger turns), inserting grounded context at `created_at = user_message.created_at - 1e-6` strictly before `user_message`.
- **SDK Trade-Off (`livekit-agents==1.9.7`)**: `build_turn_handling_options()` explicitly sets `preemptive_generation={"enabled": False}` across both `pre_turn` and `tool_call`. With preemptive generation enabled in `livekit-agents==1.9.7`, speculative generations start prior to `on_user_turn_completed` context injection, invalidating injected system context on EOT and risking duplicate `rag.citations` events; disabling it keeps A/B timing unconfounded and cuts `pre_turn` combined TTFT to `943.8 ms` p50 on matched pairs (`-678.7 ms`, `-41.8%`).

### 2. Catching the `+841 ms` TTS Assumption (`eleven_v4` -> `eleven_v4_turbo`)
- **Finding**: Live persistent-TLS streaming TTFB measurements ([`eval/run_audio_bench.py`](eval/run_audio_bench.py)) revealed `eleven_v4` incurred `1,035.1 ms` p50 (`1,309.7 ms` p95) TTFB (`+841.5 ms` over `eleven_flash_v2_5` at `193.7 ms`) and `$0.0960/min` TTS cost.
- **Decision**: Switched default `ELEVEN_TTS_MODEL` in [`config.py`](packages/rag_core/src/rag_core/config.py), [`.env.example`](.env.example), and [`agent/.env.example`](agent/.env.example) to **`eleven_v4_turbo`**. Verified in `livekit-plugins-elevenlabs==1.9.7` (`is_dialogue_model("eleven_v4_turbo") == True`), it uses the same `POST /v1/text-to-dialogue/stream` endpoint with `stability=0.45` and `similarity_boost=0.75`, dropping p50 TTFB by **`-697.5 ms`** (`337.7 ms` vs. `1,035.1 ms`), p95 TTFB by **`-854.5 ms`** (`455.3 ms` vs. `1,309.7 ms`), and TTS cost by **`-25%`** (`$0.0720/min` vs. `$0.0960/min`).

### 3. Fixing `TurnTelemetryTracker` `speech_id` Corruption
- **Bug**: In single-accumulator tracking, non-answer speeches triggered via `session.say()` (startup greetings, `tool_call` bridge fillers, and `15s` timeout warnings) emitted `TTSMetrics` that prematurely finalized and reset turn accumulators, leaving `rag.telemetry` with zeroed `eot_ms` / `rag_ms` / `llm_ttft_ms`.
- **Fix**: Refactored [`TurnTelemetryTracker`](agent/src/telemetry_bridge.py) to isolate `_TurnAccum` buckets by `speech_id`, ignore `SpeechCreatedEvent.source == "say"` handles via `ignore_speech()`, and discard unassociated `TTSMetrics` that lack paired `EOUMetrics`/`LLMMetrics`. Pinned with multi-speech unit tests in [`test_agent_unit.py`](agent/tests/test_agent_unit.py).

### 4. Retrieval & Multilingual Bugs Caught via 100-Question Eval
- **Table-Aware Chunking & `status: archived` Gate**: [`chunker.py`](packages/rag_core/src/rag_core/chunker.py) parses each section into atomic blocks so Markdown tables are never split mid-row. [`retriever.py`](packages/rag_core/src/rag_core/retriever.py) separates active and full indices (`status == "active"` by default), achieving `100.0%` archived-filter precision (`0` leaks across 100 queries) and `100.0%` `historical_2026_recall` when 2026 fees are requested explicitly.
- **MiniLM 128-Token Truncation (`q073`)**: `paraphrase-multilingual-MiniLM-L12-v2` silently truncated tail clauses inside long policy chunks (missing `OSHC` / `SSAF` scholarship exclusions on `q073`). Added overlapping max-pooled passage windows in `_build_embedding_windows()` (`_EMBED_WINDOW_MAX_CHARS=500`, `_EMBED_WINDOW_WORDS=90`, `_EMBED_WINDOW_STEP=60`, aggregated via `np.maximum.at`).
- **RRF `doc_repeat_decay` (`0.85 -> 0.90`)**: Tuning `doc_repeat_decay` from `0.85` to `0.90` (with `max_chunks_per_doc=2`) prevented premature cross-document chunk eviction on multi-hop Indian-CGPA + tuition + scholarship queries, lifting `answer_correctness` from `90.7%` to `96.3%` in `--mode full`.
- **Devanagari Stopword Leak (`_HINDI_STOPWORDS`)**: Off-topic Hindi queries (e.g., chocolate cake recipe) bypassed `low_confidence` gating because high-frequency tokens (`"की"`, `"हैं"`, `"पर"`, `"क्या"`) scored above `min_bm25_score=1.5` across every policy file. Added 21 NFC-normalized Devanagari stopwords to `tokenize()`, restoring `100.0%` Hindi refusal accuracy.

### 5. Why Tavus Video Avatars Were Removed
- Before removal in commit `5c3f2b6`, Tavus CVI (`$0.350/min`) accounted for `76%–80%` of blended per-minute COGS (`$0.4377–$0.4630/min` vs. `$0.0877–$0.1130/min` voice-only), added `+96.0 ms` p50 / `+124.8 ms` p95 lip-sync delay, and crowded mobile viewports required for citations and the latency HUD with zero improvement in retrieval or grounding accuracy.

---

## 100-Question Bilingual Eval (`docs/eval_latest.json`)

Executed via [`eval/run_eval.py`](eval/run_eval.py) in `--mode full` (`top_k=5`, `FastEmbedder` `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF, serialized retrieval `4.49 ms` p50 / `6.25 ms` p95, `thresholds.passed=true`):

| Slice | N (Ans / Ref) | Recall@5 | HitRate@5 | MRR | Archived Prec. | Full Refusal | Faithfulness | Answer Correct. | Script / Concise |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **100 (85 / 15)** | **98.8%** (`0.9882`) | **100.0%** | **0.963** (`0.9627`) | **100.0%** (`0` leaks) | **100.0%** (`15/15`) | **98.5%** (`0.9850`) | **96.3%** (`0.9633`) | **98.0% / 100.0%** |
| English (`en`) | 60 (51 / 9) | 98.5% (`0.9853`) | 100.0% | 0.980 (`0.9804`) | 100.0% | 100.0% | 99.3% (`0.9933`) | 97.8% (`0.9777`) | 100.0% / 100.0% |
| Hindi (`hi`) | 25 (22 / 3) | 98.9% (`0.9886`) | 100.0% | 0.977 (`0.9773`) | 100.0% | 100.0% | 95.6% (`0.9560`) | 91.5% (`0.9148`) | 96.0% / 100.0% |
| Hinglish (`hinglish`) | 15 (12 / 3) | 100.0% (`1.0000`) | 100.0% | 0.861 (`0.8611`) | 100.0% | 100.0% | 100.0% (`1.0000`) | 98.7% (`0.9867`) | 93.3% / 100.0% |

- **Evaluation Caveats & Residual Failures**:
  - **Self-Judge Fallback**: `judge_model="gemini-3.5-flash-lite"` was used because Gemini Free-Tier caps non-lite reasoning models at `20` RPD (`run_eval.py` supports `--judge-model` / `GEMINI_JUDGE_MODEL` for independent judging).
  - **Observed Failures**: `q085` (Hindi off-topic refusal) refused accurately in substance but drifted into Urdu script (`language_script_compliance=false`); `q091` (Hinglish admissions) mixed one Devanagari token (`"घटकर"`) into Romanized Hinglish (`deterministic_script_ok=false`); `q058` (MBBS/Dentistry) bypassed the deterministic retrieval hard gate (`refusal_gate_passed=false`) before Gemini refused properly (`full_refusal_rate=100.0%`); `q046`/`q048`/`q080`/`q082` exhibit remaining cross-document recall or Hindi numeric synthesis errors (`0.30–0.67` correctness).

---

## Real Measured Benchmarks & Pricing Economics (`docs/benchmarks.json`)

Every latency, WER/CER, and post-ASR retrieval metric in [`docs/benchmarks.json`](docs/benchmarks.json) (`schema_version: "2.0"`, `mode: "measured"`) comes directly from live API execution in [`eval/run_audio_bench.py`](eval/run_audio_bench.py) with zero synthetic fallbacks (`--mode offline` emits `"measured_latency": null`). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for per-sample payloads.

### Ablation A — Pre-Turn RAG vs. Tool-Call RAG (`gemini-3.5-flash-lite`, Matched `n=6` EN Pairs)
- **Quota Boundary**: Mid-run Free-Tier exhaustion (`HTTP 429 GenerateRequestsPerDayPerProjectPerModel-FreeTier`, `500 RPD`) capped completion at `9/15` `pre_turn` and `6/15` `tool_call` (`6/6 = 100%` invoked `search_knowledge_base`). Uncompleted calls report explicit errors and `null` latencies.

| Cohort | Combined TTFT p50 | Combined TTFT p95 | Combined TTFT Mean |
| :--- | ---: | ---: | ---: |
| `pre_turn` (Single-Hop, matched `n=6`) | **943.807 ms** | **1,329.533 ms** | **993.451 ms** |
| `tool_call` (Two-Hop, matched `n=6`) | 1,622.496 ms | 1,835.775 ms | 1,642.046 ms |
| **Savings (`tool_call - pre_turn`)** | **-678.689 ms (-41.83%)** | **-506.242 ms (-27.58%)** | **-648.595 ms (-39.50%)** |

### Ablation B — ElevenLabs Streaming TTS TTFB (`n=10`, Alexandra `kdmDKE6EkgrWrrykO9Qt`, `mp3_22050_32`)

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs. Flash | Total Synth p50 | TTS $/min |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eleven_flash_v2_5` | `POST /v1/text-to-speech/{id}/stream` | **193.672 ms** | **204.482 ms** | Baseline | **332.505 ms** | **$0.0720** |
| `eleven_turbo_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 316.275 ms | 384.363 ms | +122.603 ms | 335.548 ms | **$0.0720** |
| **`eleven_v4_turbo` (default)** | `POST /v1/text-to-dialogue/stream` | **337.651 ms** | **455.272 ms** | **+143.979 ms** | 1,483.945 ms | **$0.0720** |
| `eleven_v4` | `POST /v1/text-to-dialogue/stream` | 1,035.128 ms | 1,309.740 ms | +841.456 ms | 3,752.668 ms | $0.0960 |

### Ablation C — End-to-End Audio-In STT & Post-ASR Retrieval (`n=15`, Deepgram Nova-3 Multi `REST /v1/listen`)

| Variant (`n=15`: 6 EN, 5 HI, 4 Hinglish) | STT Latency p50 / p95 | Norm. WER | Norm. CER | Domain-Term Rate | Clean -> Post-ASR Recall@5 | Post-ASR MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `without_keyterms` | 825.5 / 1,103.7 ms | 29.75% | 24.90% | 53.3% (16/30) | 100.0% -> **100.0%** | 0.967 |
| `with_keyterms` (13 terms, `smart_format=true`) | 813.1 / 1,454.9 ms | **29.43%** | **24.44%** | **56.7% (17/30)** | 100.0% -> **100.0%** | 0.967 |

- **ASR Findings**: `with_keyterms` boosted Hindi WER (`19.42% -> 17.48%`) and Hindi domain-term recall (`66.7% -> 77.8%`), lifting `WAM` (`80% -> 100%`) and `PCU` (`66.7% -> 100%`). Raw Hinglish WER (`60.23%`) is predominantly a Romanized-Latin vs. Devanagari script mismatch when Nova-3 `language=multi` emits spoken Hindi words in Devanagari; multilingual embeddings absorbed ASR errors completely (`100.0%` Post-ASR Recall@5, `0.0` Recall delta), while `CRICOS` (`0/2`), `Subclass 485` (`0/4`), `CGPA` (`1/3`), and `2027` (`3/8`) remain hard for `nova-3` multi.
- **Note on Production `smart_format`**: Measuring Ablation C surfaced that [`agent/src/agent.py`](agent/src/agent.py) previously omitted `smart_format=True` (`livekit-plugins-deepgram` defaults to `False`) along with `CGPA` and `AUD` in `DOMAIN_KEYTERMS`; both are now active and unit-tested.

### Section D — Transparent Unit Economics (Published Vendor Pricing Math Only)
Calculated deterministically from `rag_core.telemetry.DEFAULT_PRICING` (`3.0` turns/min, `1,200` input / `120` output tokens/turn, `320` TTS chars/turn, `$0.010/min` runtime — **not latency benchmarks**). [`services/pipecat_parity/`](services/pipecat_parity/) shares [`packages/rag_core/`](packages/rag_core/) as a framework-decoupling proof with no fabricated orchestrator latency delta claimed:

| Voice Stack | Blended $/min | 1,000 min/mo | 10,000 min/mo |
| :--- | ---: | ---: | ---: |
| **Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4_turbo` / Flash v2.5 / Turbo v2.5** | **$0.087704** | **$87.70** | **$877.04** |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4_turbo` / Flash v2.5 / Turbo v2.5 | $0.089004 | $89.00 | $890.04 |
| Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4` | $0.111704 | $111.70 | $1,117.04 |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4` | $0.113004 | $113.00 | $1,130.04 |

---

## 30-Second Live Test Script

Open [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app), start a call, and run three live turns:

| Turn | Prompt | Expected Behavior |
| :--- | :--- | :--- |
| **1. English 2027 Fees** | `"What are the 2027 annual and total tuition fees in AUD for MSc in Data Science and AI?"` | Speaks `A$46,500` annual / `A$93,000` 2-year total in 2–3 plain sentences and streams `pcu-02-msc-data-science-ai` (`2027`) on `rag.citations` without leaking `07_tuition_fees_2026_archived.md`. |
| **2. Hinglish Cross-Doc Join** | `"Mumbai University 7.8 CGPA pe MSc Data Science ki 2027 fees aur scholarship kitni milegi?"` | Joins Indian grading conversion (`pcu-09`), merit scholarship tiers (`pcu-08`), and 2027 tuition (`pcu-02` / `pcu-06`), replying in Hinglish while updating `rag.citations` and non-zero `rag.telemetry`. |
| **3. Barge-In + Refusal Trap** | Interrupt mid-reply, then ask: `"Can Pacific Crest University guarantee Australian Permanent Residency (PR) after graduating?"` | `TurnHandlingOptions` (`min_words=2`) interrupts audio; guardrail refuses visa/PR guarantees and directs to official admissions or MARA-registered migration agents. |

---

## Security Hardening & Exact Reproduction Commands

- **Token & Quota Guard**: [`web/app/api/token/route.ts`](web/app/api/token/route.ts) mints 5-minute JWTs (`TOKEN_TTL='5m'`), enforces explicit `AGENT_NAME` room dispatch (`RoomAgentDispatch`), rejects unauthorized `agentName` or `deployment` overrides (`400`), and applies [`web/lib/token-guard.ts`](web/lib/token-guard.ts) (`extractClientIp` preferring `x-vercel-forwarded-for` / `x-real-ip` before right-most `x-forwarded-for`, with optional Upstash Redis REST `/pipeline` sliding-window enforcement at `10` req / `10` min -> `429` + `ZREM` rollback on blocked retries).
- **Config & Runtime Hygiene**: [`Settings`](packages/rag_core/src/rag_core/config.py) validates env vars via `pydantic-settings` at startup (`.env.local` stays untracked), [`agent/src/agent.py`](agent/src/agent.py) terminates sessions at `MAX_SESSION_SECONDS=180`, and [`services/pipecat_parity/tests/test_pipecat_runner.py`](services/pipecat_parity/tests/test_pipecat_runner.py) verifies core engine sharing via source assertions.

```bash
# 1. Configure environment templates
cp .env.example .env.local
cp web/.env.example web/.env.local
# Populate LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, DEEPGRAM_API_KEY, GEMINI_API_KEY, ELEVEN_API_KEY

# 2. Verify all 5 package suites (39 rag_core + 26 agent + 3 pipecat_parity + 18 eval + 6 web = 92 tests)
(cd packages/rag_core && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run mypy src && uv run pytest -v)
(cd agent && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run pytest -v)
(cd services/pipecat_parity && uv sync --locked && uv run ruff check . && uv run pytest -v && uv run python runner.py --dry-run)
uv run --project packages/rag_core pytest eval/ -v
(cd web && pnpm install --frozen-lockfile && pnpm lint && pnpm test && pnpm build)

# 3. Validate SVG diagram & sync measured data
xmllint --noout docs/architecture/system-diagram.svg
uv run --project packages/rag_core python eval/run_eval.py --mode retrieval-only --min-recall 0.90 --min-refusal 0.90 --output docs/eval_latest.json
uv run --project packages/rag_core python eval/run_audio_bench.py --mode offline --output docs/benchmarks.json
(cd web && pnpm sync:data)

# 4. Run services locally
(cd agent && uv run src/agent.py dev)   # Non-interactive check: lk agent debugger --help
(cd web && pnpm dev)                   # http://localhost:3000, /benchmarks, /evals
```
