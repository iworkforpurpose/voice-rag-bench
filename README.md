<div align="center">

# voice-rag-bench

Real-time multilingual Voice RAG benchmarking platform across LiveKit Agents and Pipecat.

[![CI](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml)
[![Weekly Eval](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml)
[![Live Playground](https://img.shields.io/badge/Live_Playground-voice--rag--bench.vercel.app-000000?style=flat-square&logo=vercel&logoColor=white)](https://voice-rag-bench.vercel.app)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-%2Fbenchmarks-0A84FF?style=flat-square)](https://voice-rag-bench.vercel.app/benchmarks)
[![100-Q Eval Explorer](https://img.shields.io/badge/100Q_Eval-%2Fevals-10B981?style=flat-square)](https://voice-rag-bench.vercel.app/evals)
[![Decision Memo](https://img.shields.io/badge/Report-docs%2FBENCHMARKS.md-475569?style=flat-square)](docs/BENCHMARKS.md)

[Architecture Overview](#architecture-overview) | [Production Cost & Latency Engineering](#production-cost--latency-engineering) | [Measured Retrieval, Audio Ablations & Unit Economics](#measured-retrieval-audio-ablations--unit-economics) | [Production Runtime & Verification](#production-runtime--verification) | [Repo Map](#repo-map) | [Limitations](#limitations)

</div>

---

`voice-rag-bench` benchmarks real-time multilingual Voice RAG across **English**, **Devanagari Hindi**, and **Romanized Hinglish** on a shared domain-agnostic core ([`packages/rag_core/`](packages/rag_core/)) imported by both the LiveKit Cloud worker (`1.9.7`, [`agent/src/agent.py`](agent/src/agent.py)) and the Pipecat parity runner (`1.19.0`, [`services/pipecat_parity/runner.py`](services/pipecat_parity/runner.py)), backed by a 16-document admissions knowledge pack ([`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/)). Live deployment on commit [`a93339c`](https://github.com/iworkforpurpose/voice-rag-bench/commit/a93339c): [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app/).

![voice-rag-bench Swiss Lab Instrument Workbench](docs/assets/ui-workbench.png)

---

## Architecture Overview

![voice-rag-bench System Architecture](docs/architecture/system-diagram.svg)

1. **Shared Hybrid Retrieval & Guardrails ([`packages/rag_core/`](packages/rag_core/))**: Combines `FastEmbedder` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) with BM25 and Reciprocal Rank Fusion (`k=60`, `4.49 ms` p50 retrieval), table-aware Markdown chunking ([`chunker.py`](packages/rag_core/src/rag_core/chunker.py)), default exclusion of `status: archived` documents (2026 tuition schedules), and multilingual prompt-injection / low-confidence gates ([`guardrails.py`](packages/rag_core/src/rag_core/guardrails.py)).
2. **Pre-Turn Speculative RAG & LiveKit Worker ([`agent/src/agent.py`](agent/src/agent.py))**: Runs on LiveKit Cloud (`ap-south`) with `noise_cancellation.BVC()`, prewarmed Silero VAD (`0.35s` min endpointing, 2-word barge-in, `preemptive_generation` disabled), Deepgram Nova-3 Multi (`language=multi`, `smart_format=true`, 13 domain keyterms), Gemini 3.5 Flash-Lite (`thinking_level="minimal"`), ElevenLabs `eleven_v4_turbo` (Alexandra, `POST /v1/text-to-dialogue/stream`), `180s` session timeout guard, and WebRTC DataChannel sideband publishing (`rag.citations` and `rag.telemetry` via [`agent/src/telemetry_bridge.py`](agent/src/telemetry_bridge.py)).
3. **Pipecat Parity Harness ([`services/pipecat_parity/runner.py`](services/pipecat_parity/runner.py))**: Wires Pipecat `PipelineWorker` and `RagGuardrailProcessor` directly to `packages/rag_core` with zero duplicated retrieval, guardrail, or telemetry logic (framework-decoupling proof; `orchestrator_latency_delta_measured: false`).
4. **Swiss Lab Next.js Frontend ([`web/`](web/))**: Rebuilt on commit `a93339c` as a light-first 12-column workbench (`/`), ablations and unit-economics dashboard (`/benchmarks`), and 100-question eval explorer (`/evals`), with an always-visible header usage capsule (`<LiveUsageCapsule />` via [`web/app/api/stats/route.ts`](web/app/api/stats/route.ts)) reporting active LiveKit voice callers and unique users who completed a real turn (`SCARD vrb:stats:talked_users`). In production, [`web/app/api/token/route.ts`](web/app/api/token/route.ts) mints 5-minute LiveKit JWTs pinned to `AGENT_NAME` (embedding an HMAC-SHA256 `user_hash` from an `HttpOnly` caller cookie) and enforces a `10 req / 10 min` trusted-IP sliding window via Upstash Redis REST `/pipeline` (falling back to an in-memory window locally).

---

## Production Cost & Latency Engineering

Three production optimizations landed on `main` after the baseline voice pipeline stabilized, reducing TTS credit burn, cold startup overhead, and repeated FAQ latency across worker processes:

1. **Compact Digits + Server-Side Normalization (`ELEVEN_TEXT_NORMALIZATION="on"`)**:
   - Updating `build_system_instructions` in [`agent/src/agent.py`](agent/src/agent.py) to emit compact numeric forms (`A$46,500`, `7.8 CGPA`, `2027`, `15%`) instead of spelled-out words while enabling ElevenLabs `apply_text_normalization="on"` reduced ElevenLabs billed credits by **32.6%** across tested numeric replies (**38.7%** on Hinglish `q096`) at `+97.4 ms` mean WebSocket TTFB and improved Hinglish numeric prosody.
2. **Pre-Synthesized Static Audio & Idle Away Guard ([`agent/src/static_audio.py`](agent/src/static_audio.py), `AwayShutdownController`)**:
   - `15` pre-synthesized MP3 clips (`237.3 KiB` total across `923` phrase characters in [`agent/assets/audio/`](agent/assets/audio/)) stream directly via `session.say(..., audio=audio_frames_from_file(...))` for the startup greeting (`146` chars), 10 language-matched bridge phrases (EN/HI/Hinglish), away check-in (`70` chars), timeout warning (`104` chars), timeout closing (`118` chars), and HTTP 429 fallback (`126` chars). This saves **146-368** TTS characters per call and eliminates the startup LLM greeting call.
   - `user_away_timeout=35.0s` plus a `15.0s` grace countdown (`AWAY_SHUTDOWN_GRACE_SECONDS`) plays the static check-in and shuts down abandoned browser tabs (`session.shutdown()`).
3. **Entity-Locked Cross-Session Semantic Audio Cache (`UpstashRedisCacheBackend`)**:
   - **Process Isolation Finding**: LiveKit `AgentServer` defaults to `JobExecutorType.PROCESS`, spawning an isolated OS subprocess per room that exits on hangup. Consequently, an in-process `prewarm()` RAM LRU yields **0% cross-user cache hits**. Moving persistence to slot-bucketed Upstash Redis (`vrb:scache:v1:<sha256>`) shares verified audio across separate job PIDs (`max_bucket_entries=4`, `7`-day TTL, `~29.7 KiB` Ogg/Opus `24 kbps` mono per 10s clip via [`agent/src/audio_codec.py`](agent/src/audio_codec.py), persistent TLS keep-alive `_KeepAliveJsonClient`, strict `750 ms` fail-open GET timeout, and async background SET writes).
   - **Five Guardrail Layers ([`packages/rag_core/src/rag_core/semantic_cache.py`](packages/rag_core/src/rag_core/semantic_cache.py))**:
     1. Knowledge-base SHA-256 hash (`compute_kb_hash`) plus `status: archived` partition.
     2. Language-script (`en`, `hi`, `hinglish`), `voice_id`, and `tts_model` partition.
     3. Canonical slot lock (`extract_query_slots` over [`entity_aliases.json`](data/packs/pacific_crest_uni/entity_aliases.json) and dynamic chunk vocabulary) requiring exact parity on normalized numbers, entities, and OOV tokens plus `>= 0.92` cosine similarity (`FastEmbedder`).
     4. Short-query (`< 4` words), referential follow-up (`it`, `that`, `uska`), and prompt-injection bypass.
     5. Per-session repeat exclusion (`_served_cache_ids`) so repeated lookups within one session fall back cleanly.
   - **40-Pair Adversarial Benchmark ([`eval/bench_semantic_cache.py`](eval/bench_semantic_cache.py))**: **19/20 (95.0%)** true paraphrase hit rate, **0/20 (0.0%)** false positive rate across year swaps (`2026` vs `2027`), CGPA swaps (`6.5`/`7.4` vs `7.8`), program swaps, OOV institutions/programs, script swaps, short queries, pronoun follow-ups, and prompt injections, at **6.27 ms** p50 lookup latency.

### Live Production Cross-Process Cache Measurements

Measured in production on LiveKit Cloud (`ap-south`) across separate OS job subprocesses (`PID 1038` -> `PID 1341` and `PID 127`):

| Scenario | Cache Status | RAG / Lookup | LLM TTFT | TTS TTFB / Opus Decode | E2E Latency | Est. Turn Cost | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Cold miss (2027 query) | `cache_hit: false` | 16.9 ms | 918.2 ms | 263.0 ms | 1,198.0 ms | $0.0079 | Grounded generation + async Ogg/Opus PUT |
| Cross-session hit (`us-east-1` baseline) | `cache_hit: true` | 400.3 ms | 0.0 ms | 6.0 ms | 406.3 ms | $0 LLM/TTS | Cross-region GET to Virginia primary |
| **Cross-session hit (`ap-south-1` Mumbai replica, warm keep-alive)** | **`cache_hit: true`** | **19.3 ms** | **0.0 ms** | **2.4 ms** | **21.8 ms** | **$0 LLM/TTS** | **20.7x faster remote lookup vs `us-east-1`; 219.9 ms on cold TLS first turn** |
| Hard negative (`2026` vs `2027`, same session) | `cache_hit: false` | Hybrid RAG | Grounded | Live TTS | 1,259.6 ms | Standard | Returned `Archived 2026` doc; zero cross-year leakage |

---

## Measured Retrieval, Audio Ablations & Unit Economics

| `/benchmarks` View | `/evals` View |
|---|---|
| ![voice-rag-bench Benchmarks Workbench](docs/assets/ui-benchmarks.png) | ![voice-rag-bench 100-Q Evals Explorer](docs/assets/ui-evals.png) |

### 100-Question Bilingual Evaluation ([`docs/eval_latest.json`](docs/eval_latest.json), `--mode full`)

Run via [`eval/run_eval.py`](eval/run_eval.py) (`top_k=5`, `paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF, `4.49 ms` p50 / `6.25 ms` p95 retrieval):

| Slice | N (Ans / Ref) | Recall@5 | HitRate@5 | MRR | Archived Prec. | Full Refusal | Faithfulness | Correctness | Script / Concise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | **100 (85 / 15)** | **98.8%** | **100.0%** | **0.963** | **100.0%** | **100.0%** | **98.5%** | **96.3%** | **98.0% / 100.0%** |
| English | 60 (51 / 9) | 98.5% | 100.0% | 0.980 | 100.0% | 100.0% | 99.3% | 97.8% | 100.0% / 100.0% |
| Hindi | 25 (22 / 3) | 98.9% | 100.0% | 0.977 | 100.0% | 100.0% | 95.6% | 91.5% | 96.0% / 100.0% |
| Hinglish | 15 (12 / 3) | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | 100.0% | 98.7% | 93.3% / 100.0% |

Note: Both generation and LLM judging used `gemini-3.5-flash-lite` because Gemini Free-Tier caps non-lite models at `20` requests/day (`--judge-model` overrides this on paid quota). Residual errors: `q085` (Hindi refusal drifted into Urdu script, `0.50` faithfulness/correctness), `q091` (Hinglish mixed one Devanagari token), `q058` (MBBS/Dentistry cleared the deterministic refusal gate before Gemini refused accurately), and partial cross-doc/visa misses (`q033` `0.50` recall, `q048` `0.75` recall / `0.60` correctness, `q082` `0.75` recall / `0.67` correctness, `q046` `0.66` correctness, `q080` `0.30` correctness).

### Ablation A: Pre-Turn vs Tool-Call RAG ([`docs/benchmarks.json`](docs/benchmarks.json), `gemini-3.5-flash-lite`, `n=6` Matched EN Pairs)

| Cohort (`n=6` Matched EN Pairs) | Combined TTFT p50 | Combined TTFT p95 | Combined TTFT Mean |
|---|---:|---:|---:|
| **Pre-Turn (Single-Hop)** | **943.8 ms** | **1,329.5 ms** | **993.5 ms** |
| Tool-Call (Two-Hop) | 1,622.5 ms | 1,835.8 ms | 1,642.0 ms |
| **Savings (`tool_call - pre_turn`)** | **-678.7 ms (-41.8%)** | **-506.2 ms (-27.6%)** | **-648.6 ms (-39.5%)** |

Free-Tier daily quota exhaustion (`HTTP 429`, `500` RPD) capped full runs at `9/15` pre-turn and `6/15` tool-call (`6/6` invoked `search_knowledge_base`: `745.7 ms` p50 decision + `19.5 ms` p50 RAG + `860.2 ms` p50 answer TTFT). Failed queries record explicit errors and `null` latencies.

### Ablation B: ElevenLabs Streaming TTS TTFB (`n=10`, Alexandra Voice, `mp3_22050_32`)

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs Flash | Total Synth p50 | TTS $/min |
|---|---|---:|---:|---:|---:|---:|
| `eleven_flash_v2_5` | `POST /v1/text-to-speech/{id}/stream` | **193.7 ms** | **204.5 ms** | Baseline | **332.5 ms** | **$0.0384** |
| `eleven_turbo_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 316.3 ms | 384.4 ms | +122.6 ms | 335.5 ms | **$0.0384** |
| **`eleven_v4_turbo` (default)** | `POST /v1/text-to-dialogue/stream` | **337.7 ms** | **455.3 ms** | **+144.0 ms** | 1,483.9 ms | **$0.0384** |
| `eleven_v4` | `POST /v1/text-to-dialogue/stream` | 1,035.1 ms | 1,309.7 ms | +841.5 ms | 3,752.7 ms | $0.0768 |

### Ablation C: Deepgram Nova-3 Multi STT & Post-ASR Retrieval (`n=15` Clips: 6 EN, 5 HI, 4 Hinglish)

| Variant (`REST /v1/listen`, `smart_format=true`) | STT p50 / p95 | Norm. WER | Hindi WER | Norm. CER | Domain Terms | Clean -> Post-ASR Recall@5 | Post-ASR MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without keyterms | 825.5 / 1,103.7 ms | 29.8% | 19.4% | 24.9% | 53.3% (16/30) | 100.0% -> **100.0%** | 0.967 |
| **With 13 keyterms** | **813.1 / 1,454.9 ms** | **29.4%** | **17.5%** | **24.4%** | **56.7% (17/30)** | **100.0% -> 100.0%** | **0.967** |

<details>
<summary>Per-language Ablation C breakdown and cross-script retrieval sample (q096)</summary>

| Language (`n`) | WER (No KT -> With 13 KT) | CER (No KT -> With 13 KT) | Domain Terms (No KT -> With 13 KT) | Clean -> Post-ASR Recall@5 |
|---|---:|---:|---:|---:|
| `en` (`6`) | 17.6% -> 17.6% | 16.0% -> 16.2% | 6/13 (46.2%) -> 6/13 (46.2%) | 100.0% -> 100.0% |
| `hi` (`5`) | 19.4% -> **17.5%** | 20.2% -> **18.1%** | 6/9 (66.7%) -> **7/9 (77.8%)** | 100.0% -> 100.0% |
| `hinglish` (`4`) | 59.1% -> 60.2% | 42.9% -> 43.4% | 4/8 (50.0%) -> 4/8 (50.0%) | 100.0% -> 100.0% |

```text
Ground-truth Hinglish query (q096, Romanized Latin):
Monash nahi, PCU mein MSc Data Science ki 2027 fees aur Mumbai University 7.8 CGPA pe scholarship kitni milegi?

Deepgram Nova-3 Multi transcript (language=multi, 13 keyterms + smart_format=true):
मोनाश नहीं, PCU में MSC data science की 2,027 fees और Mumbai university, 78 सीजीपीए पर scholarship कितनी मिलेगी?

Result: Raw WER = 52.6% (Latin vs Devanagari script mismatch) | Post-ASR Recall@5 = 100.0% | Post-ASR MRR = 1.000
```

</details>

### Modeled Unit Economics (Published Pricing Baseline vs Cached FAQ Impact)

Computed deterministically in [`packages/rag_core/src/rag_core/telemetry.py`](packages/rag_core/src/rag_core/telemetry.py) (`3.0` turns/min, `1,200` input tokens/turn, `120` output tokens/turn, `320` TTS chars/turn; Deepgram Nova-3 Multi `$0.0092/min`, Deepgram Flux Multi `$0.0078/min`, Gemini Flash `$0.30` / 1M input and `$2.50` / 1M output, ElevenLabs Flash/Turbo v2.5/`v4_turbo` `$0.040` / 1k chars, ElevenLabs `v4` `$0.080` / 1k chars, LiveKit Cloud / Pipecat Cloud `$0.010/min`; zero latency claims):

| Voice Stack (Uncached Turn Baseline) | Blended $/min | 1,000 min/mo | 10,000 min/mo |
|---|---:|---:|---:|
| **Deepgram Flux Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo`** | **$0.05818** | **$58.18** | **$581.80** |
| **Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4_turbo` (production default)** | **$0.05958** | **$59.58** | **$595.80** |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4` | $0.09658 | $96.58 | $965.80 |
| Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4` | $0.09798 | $97.98 | $979.80 |

Cached FAQ impact on production turns: every `SemanticAudioCache` hit drops LLM and TTS turn charges to **$0.00** (billing only STT + runtime on voice queries, or runtime only on typed turns), while static audio clips avoid `146-368` live TTS chars per call and compact-digit normalization cuts remaining numeric reply TTS credits by **32.6%**.

---

## Production Runtime & Verification

- **LiveKit Cloud (`ap-south`) Memory Footprint**: `AgentServer` defaults production idle processes to host vCPU count (`12` on LiveKit Cloud), which pushed baseline memory to `3.9 / 4 GB`. Pinning `num_idle_processes=1`, `PREWARM_ONNX_THREADS=1`, and `gc.collect()` holds idle container memory at **2.0 / 4 GB**, active calls at **2.9 / 4 GB**, and warmed job subprocess baseline at **~1,137 MB PSS**.
- **Test Suites & CI**: **143 tests across 5 suites** (`52` `rag_core` + `44` `agent` + `3` `pipecat_parity` + `19` `eval` + `25` `web`), verified across 5 GitHub Actions jobs in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

```bash
# 1. Configure local secrets
cp .env.example .env.local
cp web/.env.example web/.env.local
# Populate LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, DEEPGRAM_API_KEY, GEMINI_API_KEY, ELEVEN_API_KEY
# Optional: UPSTASH_REDIS_REST_URL, UPSTASH_REDIS_REST_TOKEN (defaults to in-memory LRU if unset)

# 2. Run all 5 test suites & static checks (143 tests total; Node 24+ required for web)
(cd packages/rag_core && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run mypy src && uv run pytest -v)
(cd agent && uv sync --locked && uv run ruff format --check . && uv run ruff check . && uv run pytest -v)
(cd services/pipecat_parity && uv sync --locked && uv run ruff check . && uv run pytest -v && uv run python runner.py --dry-run)
uv run --project packages/rag_core pytest eval/ -v
(cd web && pnpm install --frozen-lockfile && pnpm lint && pnpm test && pnpm build)

# 3. Run non-destructive semantic cache, eval, and audio benchmark checks (/tmp outputs keep docs/ reports untouched)
xmllint --noout docs/architecture/system-diagram.svg
uv run --project packages/rag_core python eval/bench_semantic_cache.py
uv run --project packages/rag_core python eval/run_eval.py --mode retrieval-only --min-recall 0.90 --min-refusal 0.90 --output /tmp/eval_check.json
uv run --project packages/rag_core python eval/run_audio_bench.py --mode offline --output /tmp/benchmarks_check.json

# 4. Run services locally
(cd agent && uv run src/agent.py dev)
(cd web && pnpm dev)
```

---

## Repo Map

- [`packages/rag_core/`](packages/rag_core/): Domain-agnostic RAG engine (`chunker.py`, `retriever.py`, `guardrails.py`, `semantic_cache.py`, `upstash_http.py`, `usage_stats.py`, `voice_formatter.py`, `telemetry.py`, `config.py`) + `52` pytest tests
- [`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/): `16` Markdown admissions documents with YAML frontmatter (`15` active `2027`, `1` archived `2026`) + [`entity_aliases.json`](data/packs/pacific_crest_uni/entity_aliases.json)
- [`agent/`](agent/): LiveKit Agents `1.9.7` worker (`agent.py`, `static_audio.py`, `audio_codec.py`, `telemetry_bridge.py`, `assets/audio/` 15 static clips) + `44` unit tests
- [`services/pipecat_parity/`](services/pipecat_parity/): Thin Pipecat `1.19.0` parity runner (`runner.py`) + `3` dry-run/source tests
- [`web/`](web/): Next.js 15 Swiss Lab app (`/`, `/benchmarks`, `/evals`, `/api/stats`, `/api/token`, `/api/health`) + `25` Node tests
- [`eval/`](eval/): 100-question bilingual dataset (`questions_100.jsonl`), `run_eval.py`, `run_audio_bench.py`, `bench_semantic_cache.py` + `19` unit tests
- [`docs/`](docs/): [`BENCHMARKS.md`](docs/BENCHMARKS.md), [`benchmarks.json`](docs/benchmarks.json), [`eval_latest.json`](docs/eval_latest.json), [`system-diagram.svg`](docs/architecture/system-diagram.svg), [`ui-workbench.png`](docs/assets/ui-workbench.png), [`ui-benchmarks.png`](docs/assets/ui-benchmarks.png), [`ui-evals.png`](docs/assets/ui-evals.png)
- [`.github/workflows/`](.github/workflows/): [`ci.yml`](.github/workflows/ci.yml) (5 CI jobs) & [`weekly-eval.yml`](.github/workflows/weekly-eval.yml) (scheduled + manual 100-Q eval)

---

## Limitations

- **Single-model Free-Tier eval judging**: [`docs/eval_latest.json`](docs/eval_latest.json) used `gemini-3.5-flash-lite` as both generator and judge because Gemini Free-Tier caps non-lite models at `20` requests/day; pass `--judge-model` with paid quota to separate generator and judge.
- **Ablation A sample cap**: Free-Tier `500` RPD exhaustion limited matched pre-turn vs tool-call latency comparisons to `n=6` English pairs (`9/15` pre-turn, `6/15` tool-call).
- **Nova-3 `multi` domain-term and script limits**: Even with `13` keyterms and `smart_format=true`, Deepgram Nova-3 `language=multi` missed `CRICOS` (`0/2`), `Subclass 485` (`0/4`), and `2027` (`3/8`) in audio tests and mixed Latin/Devanagari tokens on Hinglish clips (`q095`, `q096`).
- **Residual semantic cache / gate edge cases**: Paraphrase `pos05` (`"charge"` vs `"premium"` on 4-duration OSHC query) scored below the `0.92` cosine threshold in `eval/bench_semantic_cache.py` and failed safely to a full RAG turn (`95.0%` hit rate, `0.0%` FP); in `eval_latest.json`, `q058` (MBBS/Dentistry) cleared the deterministic low-confidence gate before Gemini refused accurately, and `q085` / `q091` showed occasional cross-script token drift.
