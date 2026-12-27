<div align="center">

# voice-rag-bench — Multilingual Voice RAG Engineering Lab Report

*Pre-turn hybrid retrieval, streaming TTS/STT ablations, bilingual guardrails, and live WebRTC voice evaluation across LiveKit Agents and Pipecat.*

<p>
  <img src="https://img.shields.io/badge/LiveKit_Agents-1.9.7-000000?style=for-the-badge" alt="LiveKit Agents 1.9.7" />
  <img src="https://img.shields.io/badge/Pipecat-1.19.0_Parity-0A84FF?style=for-the-badge" alt="Pipecat 1.19.0 Parity" />
  <img src="https://img.shields.io/badge/LLM-Gemini_3.5_Flash--Lite-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Gemini 3.5 Flash-Lite" />
  <img src="https://img.shields.io/badge/TTS-ElevenLabs_v4_Turbo-111827?style=for-the-badge" alt="ElevenLabs v4 Turbo" />
  <img src="https://img.shields.io/badge/Eval-100Q_Bilingual-10B981?style=for-the-badge" alt="100Q Bilingual Eval" />
  <img src="https://img.shields.io/badge/Stack_Cost-%240.088%2Fmin-FF6B35?style=for-the-badge" alt="Stack Cost $0.088/min" />
</p>

[![CI](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml)
[![Weekly Eval](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml)
[![Live Playground](https://img.shields.io/badge/Live_Playground-voice--rag--bench.vercel.app-000000?style=flat-square&logo=vercel&logoColor=white)](https://voice-rag-bench.vercel.app)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-%2Fbenchmarks-0A84FF?style=flat-square)](https://voice-rag-bench.vercel.app/benchmarks)
[![100-Q Eval Explorer](https://img.shields.io/badge/100Q_Eval-%2Fevals-10B981?style=flat-square)](https://voice-rag-bench.vercel.app/evals)
[![Decision Memo](https://img.shields.io/badge/Report-docs%2FBENCHMARKS.md-475569?style=flat-square)](docs/BENCHMARKS.md)

[Headline Results](#headline-results) • [Architecture & Guardrails](#architecture-and-guardrails) • [Key Findings](#key-findings) • [Experiment Tables](#experiment-tables) • [Try It Live](#try-it-live) • [Reproduce](#reproduce) • [Repo Map](#repo-map) • [Limitations](#limitations)

</div>

---

Domain-agnostic, real-time multilingual Voice RAG benchmarking platform (**English**, **Devanagari Hindi**, and **Romanized Hinglish**) sharing a single hybrid retrieval, guardrail, and telemetry engine ([`packages/rag_core/`](packages/rag_core/)) across **LiveKit Agents** (`1.9.7`) and **Pipecat** (`1.19.0`) over a 16-document admissions pack ([`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/)).

## Headline Results

| Configuration | Combined TTFT p50 | TTS TTFB p50 | Clean / Post-ASR Recall@5 | 100-Q Correctness | Modeled Cost |
|---|---:|---:|---:|---:|---:|
| Tool-Call + `eleven_v4` (initial baseline) | 1,622 ms | 1,035 ms | 98.8% / 100.0% | 96.3% | $0.112/min |
| Pre-Turn + `eleven_v4` (single-hop RAG) | 944 ms | 1,035 ms | 98.8% / 100.0% | 96.3% | $0.112/min |
| **Pre-Turn + `eleven_v4_turbo` (production default)** | **944 ms** | **338 ms** | **98.8% / 100.0%** | **96.3%** | **$0.088/min** |

> [!IMPORTANT]
> Across live API ablations and the 100-question bilingual eval, injecting RAG pre-turn cut combined LLM TTFT p50 by **-679 ms (-41.8%)** on matched English pairs, switching default TTS from `eleven_v4` to `eleven_v4_turbo` cut streaming TTFB p50 by **-697 ms** and TTS cost by **-25%** (`$0.0877/min` blended), multilingual MiniLM embeddings held **100.0% Post-ASR Recall@5** (`0.0` drop vs. clean text) on noisy Deepgram Nova-3 Multi audio, and archived 2026 fee filtering achieved **100.0% precision** (`0` leaks).

*(100-Q Eval = [`docs/eval_latest.json`](docs/eval_latest.json): `100` queries [`85` answerable, `15` refusal], `top_k=5`, `4.5 ms` p50 retrieval. Live API Ablations = [`docs/benchmarks.json`](docs/benchmarks.json) [`schema_version: "2.0"`] with zero synthetic fallbacks.)*

### Live Voice RAG Walkthrough

![voice-rag-bench live playground, citations, telemetry waterfall, benchmarks, and evals walkthrough](docs/assets/demo-preview.gif)

---

## Architecture and Guardrails

![voice-rag-bench System Architecture](docs/architecture/system-diagram.svg)

### Runtime & Defense-in-Depth Pipeline

1. **Input-Boundary Guard & Pre-Turn Hybrid RAG ([`guardrails.py`](packages/rag_core/src/rag_core/guardrails.py), [`retriever.py`](packages/rag_core/src/rag_core/retriever.py))** — Runs bilingual prompt-injection detection (`100.0%` accuracy across `en`/`hi`/`hinglish`) and hybrid dense (`paraphrase-multilingual-MiniLM-L12-v2`) + BM25 RRF retrieval (`4.5 ms` p50 / `6.3 ms` p95), automatically filtering `status: archived` 2026 documents (`100.0%` precision) unless historical pricing is explicitly requested.
2. **WebRTC Voice Runtime ([`agent/src/agent.py`](agent/src/agent.py))** — Streams browser audio over LiveKit Cloud (`ap-south`) through `BVC()` noise cancellation, Silero VAD (`0.35s` min endpointing, `2`-word barge-in), Deepgram Nova-3 (`language="multi"`, `smart_format=True`, 13 domain keyterms), `gemini-3.5-flash-lite` (`thinking_level="minimal"`), ElevenLabs `eleven_v4_turbo` with streaming Markdown/URL sanitization, and a `MAX_SESSION_SECONDS=180` session timeout guard.
3. **DataChannel Telemetry Sideband ([`agent/src/telemetry_bridge.py`](agent/src/telemetry_bridge.py))** — Publishes grounded `rag.citations` chunks and per-hop `rag.telemetry` records over reliable WebRTC DataChannels, keeping Markdown tables, scores, and URLs out of spoken audio while updating the live UI panels.
4. **Pipecat Parity & Edge Token Guard ([`runner.py`](services/pipecat_parity/runner.py), [`route.ts`](web/app/api/token/route.ts), [`token-guard.ts`](web/lib/token-guard.ts))** — Wires Pipecat `PipelineWorker` to the exact same `packages/rag_core/` engine (proving framework decoupling with zero unmeasured orchestrator latency delta claimed). Next.js `/api/token` mints 5-minute JWTs pinned to `AGENT_NAME`, extracts trusted edge IPs (`x-vercel-forwarded-for`, `x-real-ip`, right-most `x-forwarded-for`), and enforces `10 req / 10 min` sliding-window limits via Upstash Redis in Vercel Production (in-memory fallback in local dev).

---

## Key Findings

1. **Pre-turn context injection cuts combined TTFT by 679 ms (-41.8%) and exposes a `preemptive_generation` race**
   - Under tool-calling RAG, Gemini spent `746 ms` p50 emitting `search_knowledge_base` before local retrieval and an `860 ms` p50 second-pass answer TTFT (`1,622 ms` combined p50).
   - Moving retrieval into the pre-turn hook (with a text/debugger fallback) inserts grounded context strictly before the user message and cuts combined TTFT to `944 ms` p50 (`-679 ms` / `-41.8%` on matched English pairs).
   - On `livekit-agents==1.9.7`, `preemptive_generation` is explicitly disabled in both modes because speculative generations start before pre-turn context injection, invalidating injected context at end-of-turn and risking duplicate `rag.citations` events.

2. **Live TLS streaming exposed an 841 ms TTFB tax on `eleven_v4`**
   - Persistent-TLS streaming measurements showed `eleven_v4` averaged `1,035 ms` p50 TTFB (`1,310 ms` p95, `+841 ms` over `eleven_flash_v2_5` at `194 ms`) and `$0.096/min` TTS cost.
   - Switching the default `ELEVEN_TTS_MODEL` to `eleven_v4_turbo` keeps the same `/v1/text-to-dialogue/stream` endpoint while dropping TTFB to `338 ms` p50 (`455 ms` p95) — saving **697 ms p50** (`-854 ms` p95) and **-25% TTS cost** (`$0.072/min`).

3. **LiveKit Cloud `3.9 / 4 GiB` idle memory bug (`prod_default=12` workers)**
   - `AgentServer` defaults `num_idle_processes` in production to host vCPU count (`prod_default=12` on LiveKit Cloud), prewarming 12 ONNX + Silero VAD workers and driving idle memory to `3.9 / 4 GiB`.
   - Pinning `num_idle_processes=1`, restricting ONNX Runtime to a single prewarm thread, and calling `gc.collect()` in [`agent/src/agent.py`](agent/src/agent.py) reduced idle memory to **`2.02 GiB`**.

4. **`TurnTelemetryTracker` `speech_id` corruption from non-answer speeches**
   - Startup greetings, tool-call bridge phrases, and timeout warnings sent via `session.say()` previously emitted TTS metrics that finalized and wiped shared turn accumulators, leaving `rag.telemetry` with zeroed EOT, RAG, and LLM timings.
   - [`agent/src/telemetry_bridge.py`](agent/src/telemetry_bridge.py) isolates turn accumulators by `speech_id`, explicitly excludes non-answer speech handles, and discards orphan TTS events.

5. **Four multilingual retrieval and STT bugs caught by the 100-question eval**
   - *MiniLM 128-token truncation (`q073`)*: `paraphrase-multilingual-MiniLM-L12-v2` truncated long policy chunks, missing tail scholarship exclusions. Fixed via overlapping max-pooled embedding windows (500-char threshold, 90-word windows, 60-word stride).
   - *RRF `doc_repeat_decay` (`0.85 -> 0.90`)*: Raising decay to `0.90` (with a 2-chunk per-doc cap) prevented premature cross-doc chunk eviction on multi-hop Indian-CGPA, fee, and scholarship queries, lifting `--mode full` correctness from `90.7%` to `96.3%`.
   - *21 NFC Devanagari stopwords*: Off-topic Hindi queries cleared the BM25 confidence threshold on frequent function words (`की`, `हैं`, `पर`, `क्या`). Filtering 21 NFC-normalized Devanagari stopwords during tokenization restored `100.0%` Hindi refusal accuracy.
   - *Deepgram `smart_format=True` + keyterms*: Production Deepgram STT previously defaulted `smart_format` to `False` and omitted `CGPA` and `AUD` from the 13 domain keyterms; enabling both lifted Hindi domain-term recall from `66.7%` to `77.8%` and cut Hindi WER from `19.4%` to `17.5%`.

6. **Why Tavus video avatars were removed (`5c3f2b6`)**
   - Tavus CVI (`$0.350/min`) accounted for **76%–80%** of blended per-minute COGS versus `$0.088/min` voice-only, crowded mobile viewports needed for live citations and the latency HUD, and added zero retrieval or grounding improvement.

### Real Cross-Script Retrieval Example from Saved Outputs ([`docs/benchmarks.json`](docs/benchmarks.json) clip `q096`)

```text
-- Ground-truth Hinglish query (Romanized Latin in eval/questions_100.jsonl):
Monash nahi, PCU mein MSc Data Science ki 2027 fees aur Mumbai University 7.8 CGPA pe scholarship kitni milegi?

-- Deepgram Nova-3 Multi transcript (language=multi, with 13 keyterms + smart_format=true):
मोनाश नहीं, PCU में MSC data science की 2,027 fees और Mumbai university, 78 सीजीपीए पर scholarship कितनी मिलेगी?

-- Result:
Raw WER = 52.6% (Latin vs. Devanagari script mismatch + "2,027" + "78 सीजीपीए")
Post-ASR Recall@5 = 100.0% | Post-ASR MRR = 1.000 (all 4 target docs retrieved: pcu-02, pcu-09, pcu-08, pcu-06)
```

---

## Experiment Tables

### 100-Question Bilingual Evaluation ([`docs/eval_latest.json`](docs/eval_latest.json), `--mode full`)

Executed with [`eval/run_eval.py`](eval/run_eval.py) (`top_k=5`, `paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF, `4.5 ms` p50 / `6.3 ms` p95 retrieval latency):

| Slice | N (Ans / Ref) | Recall@5 | HitRate@5 | MRR | Archived Prec. | Full Refusal | Faithfulness | Correctness | Script / Concise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | **100 (85 / 15)** | **98.8%** | **100.0%** | **0.963** | **100.0%** | **100.0%** | **98.5%** | **96.3%** | **98.0% / 100.0%** |
| English (`en`) | 60 (51 / 9) | 98.5% | 100.0% | 0.980 | 100.0% | 100.0% | 99.3% | 97.8% | 100.0% / 100.0% |
| Hindi (`hi`) | 25 (22 / 3) | 98.9% | 100.0% | 0.977 | 100.0% | 100.0% | 95.6% | 91.5% | 96.0% / 100.0% |
| Hinglish (`hinglish`) | 15 (12 / 3) | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | 100.0% | 98.7% | 93.3% / 100.0% |

> [!NOTE]
> Evaluation used `judge_model="gemini-3.5-flash-lite"` because Gemini Free-Tier caps non-lite reasoning models at `20` requests/day (`--judge-model` overrides this when paid quota is available). Residual failures: `q085` (Hindi refusal drifted into Urdu script, `0.50` faithfulness/correctness), `q091` (Hinglish admissions mixed one Devanagari token `"घटकर"`), `q058` (MBBS/Dentistry bypassed the deterministic refusal gate though Gemini refused accurately), and partial cross-doc/visa misses (`q033` `0.50` recall, `q048` `0.75` recall / `0.60` correctness, `q082` `0.75` recall / `0.67` correctness, `q046` `0.66` correctness, `q080` `0.30` correctness).

### Ablation A — Pre-Turn vs. Tool-Call RAG (`gemini-3.5-flash-lite`, Matched `n=6` EN Pairs)

| Cohort (`n=6` Matched EN Pairs) | Combined TTFT p50 | Combined TTFT p95 | Combined TTFT Mean |
|---|---:|---:|---:|
| **`pre_turn` (Single-Hop)** | **944 ms** | **1,330 ms** | **993 ms** |
| `tool_call` (Two-Hop) | 1,622 ms | 1,836 ms | 1,642 ms |
| **Savings (`tool_call - pre_turn`)** | **-679 ms (-41.8%)** | **-506 ms (-27.6%)** | **-649 ms (-39.5%)** |

> [!NOTE]
> Mid-run Gemini Free-Tier quota exhaustion (`HTTP 429`, `500` RPD) capped full completions at `9/15` `pre_turn` (with rate-limit tail throttling) and `6/15` `tool_call` (`6/6` invoked `search_knowledge_base`: `746 ms` p50 tool decision + `20 ms` p50 RAG + `860 ms` p50 answer TTFT). Uncompleted runs record explicit errors and `null` latencies.

### Ablation B — ElevenLabs Streaming TTS TTFB (`n=10`, Alexandra Voice, `mp3_22050_32`)

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs. Flash | Total Synth p50 | TTS $/min |
|---|---|---:|---:|---:|---:|---:|
| `eleven_flash_v2_5` | `POST /v1/text-to-speech/{id}/stream` | **194 ms** | **204 ms** | Baseline | **333 ms** | **$0.072** |
| `eleven_turbo_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 316 ms | 384 ms | +123 ms | 336 ms | **$0.072** |
| **`eleven_v4_turbo` (default)** | `POST /v1/text-to-dialogue/stream` | **338 ms** | **455 ms** | **+144 ms** | 1,484 ms | **$0.072** |
| `eleven_v4` | `POST /v1/text-to-dialogue/stream` | 1,035 ms | 1,310 ms | +841 ms | 3,753 ms | $0.096 |

### Ablation C — Deepgram Nova-3 Multi STT & Post-ASR Retrieval (`n=15` Clips: 6 EN, 5 HI, 4 Hinglish)

| Variant (`REST /v1/listen`, `smart_format=true`) | STT p50 / p95 | Norm. WER | Hindi WER | Norm. CER | Domain Terms | Clean -> Post-ASR Recall@5 | Post-ASR MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `without_keyterms` | 826 / 1,104 ms | 29.8% | 19.4% | 24.9% | 53.3% (16/30) | 100.0% -> **100.0%** | 0.967 |
| **`with_keyterms` (13 terms)** | **813 / 1,455 ms** | **29.4%** | **17.5%** | **24.4%** | **56.7% (17/30)** | **100.0% -> 100.0%** | **0.967** |

<details>
<summary>Expand per-language Ablation C STT & Post-ASR retrieval breakdown (`en`, `hi`, `hinglish`)</summary>

| Language (`n`) | WER (No KT -> With 13 KT) | CER (No KT -> With 13 KT) | Domain Terms (No KT -> With 13 KT) | Clean -> Post-ASR Recall@5 |
|---|---:|---:|---:|---:|
| `en` (`6`) | 17.6% -> 17.6% | 16.0% -> 16.2% | 6/13 (46.2%) -> 6/13 (46.2%) | 100.0% -> 100.0% |
| `hi` (`5`) | 19.4% -> **17.5%** | 20.2% -> **18.1%** | 6/9 (66.7%) -> **7/9 (77.8%)** | 100.0% -> 100.0% |
| `hinglish` (`4`) | 59.1% -> 60.2% | 42.9% -> 43.4% | 4/8 (50.0%) -> 4/8 (50.0%) | 100.0% -> 100.0% |

Hinglish raw WER (`~60%`) reflects a Latin-vs-Devanagari script difference (Romanized ground truth vs. Nova-3 `language=multi` Devanagari output); multilingual MiniLM embeddings preserve `100.0%` Post-ASR Recall@5.

</details>

### Modeled Monthly Unit Economics (Published Vendor Pricing Only)

Computed deterministically in [`packages/rag_core/src/rag_core/telemetry.py`](packages/rag_core/src/rag_core/telemetry.py) (`3.0` turns/min, `1,200` input / `120` output tokens/turn, `320` TTS chars/turn, `$0.010/min` runtime for LiveKit Cloud or Pipecat Cloud; zero measured or extrapolated latency figures):

| Voice Stack | Blended $/min | 1,000 min/mo | 10,000 min/mo |
|---|---:|---:|---:|
| **Deepgram Nova-3 Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo`** | **$0.0877** | **$87.70** | **$877.04** |
| Deepgram Flux Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo` | $0.0890 | $89.00 | $890.04 |
| Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4` | $0.1117 | $111.70 | $1,117.04 |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4` | $0.1130 | $113.00 | $1,130.04 |

---

## Try It Live

Open [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app), start a voice call, and run three live turns:

1. **2027 Fees Archive Filter**: `"What are the 2027 annual and total tuition fees in AUD for MSc in Data Science and AI?"` — speaks A$46,500 annual / A$93,000 two-year total in 2–3 plain sentences and streams `pcu-02-msc-data-science-ai` (`2027`) on `rag.citations` without leaking archived 2026 fees.
2. **Hinglish Multi-Doc Join**: `"Mumbai University 7.8 CGPA pe MSc Data Science ki 2027 fees aur scholarship kitni milegi?"` — joins Indian grade conversion (`pcu-09`), merit scholarship tiers (`pcu-08`), and 2027 tuition (`pcu-02` / `pcu-06`), replying in Hinglish while updating `rag.citations` and non-zero `rag.telemetry`.
3. **Barge-In + PR Refusal Trap**: Interrupt mid-reply (`min_words=2` endpointing), then ask `"Can Pacific Crest University guarantee Australian Permanent Residency (PR) after graduating?"` — agent stops immediately, refuses PR or visa guarantees, and refers to official admissions or MARA-registered migration agents.

---

## Reproduce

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

---

## Repo Map

- [`packages/rag_core/`](packages/rag_core/) — Domain-agnostic engine ([`chunker.py`](packages/rag_core/src/rag_core/chunker.py), [`retriever.py`](packages/rag_core/src/rag_core/retriever.py), [`guardrails.py`](packages/rag_core/src/rag_core/guardrails.py), [`voice_formatter.py`](packages/rag_core/src/rag_core/voice_formatter.py), [`telemetry.py`](packages/rag_core/src/rag_core/telemetry.py), [`config.py`](packages/rag_core/src/rag_core/config.py)) + `39` pytest tests
- [`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/) — `16` Markdown admissions documents with YAML frontmatter (15 active `2027`, 1 archived `2026`)
- [`agent/`](agent/) — LiveKit Agents `1.9.7` runtime ([`agent.py`](agent/src/agent.py), [`telemetry_bridge.py`](agent/src/telemetry_bridge.py)) + `26` unit tests ([`test_agent_unit.py`](agent/tests/test_agent_unit.py))
- [`services/pipecat_parity/`](services/pipecat_parity/) — Thin Pipecat `1.19.0` parity runner ([`runner.py`](services/pipecat_parity/runner.py)) + `3` dry-run/source tests ([`test_pipecat_runner.py`](services/pipecat_parity/tests/test_pipecat_runner.py))
- `web/` — Next.js 15 app ([`/`](web/app/page.tsx), [`/benchmarks`](web/app/benchmarks/page.tsx), [`/evals`](web/app/evals/page.tsx), [`/api/token`](web/app/api/token/route.ts), [`/api/health`](web/app/api/health/route.ts), [`token-guard.ts`](web/lib/token-guard.ts)) + `6` Node tests
- `eval/`
  - [`questions_100.jsonl`](eval/questions_100.jsonl) — 100-question bilingual dataset (`60` EN, `25` HI, `15` Hinglish; `85` answerable, `15` refusal)
  - [`run_eval.py`](eval/run_eval.py) & [`run_audio_bench.py`](eval/run_audio_bench.py) — Eval & live API ablation runners + `18` unit tests ([`test_run_eval.py`](eval/test_run_eval.py), [`test_run_audio_bench.py`](eval/test_run_audio_bench.py))
- `docs/` — [`BENCHMARKS.md`](docs/BENCHMARKS.md), [`benchmarks.json`](docs/benchmarks.json), [`eval_latest.json`](docs/eval_latest.json), [`system-diagram.svg`](docs/architecture/system-diagram.svg), [`demo-preview.gif`](docs/assets/demo-preview.gif)
- [`.github/workflows/`](.github/workflows/) — [`ci.yml`](.github/workflows/ci.yml) (5 CI jobs) & [`weekly-eval.yml`](.github/workflows/weekly-eval.yml) (scheduled + manual 100-Q eval)

---

## Limitations

- **Single-model Free-Tier eval judging**: [`docs/eval_latest.json`](docs/eval_latest.json) used `gemini-3.5-flash-lite` as both generator and judge because Gemini Free-Tier caps non-lite reasoning models at `20` requests/day; running with a paid-tier `--judge-model` avoids self-judging bias.
- **Ablation A sample cap**: Free-Tier `500` RPD exhaustion limited matched `pre_turn` vs. `tool_call` latency comparisons to `n=6` English pairs (`9/15` `pre_turn`, `6/15` `tool_call`).
- **Nova-3 `multi` domain-term and script limits**: Even with `13` keyterms and `smart_format=true`, Deepgram Nova-3 `language=multi` missed `CRICOS` (`0/2`), `Subclass 485` (`0/4`), and `2027` (`3/8`) in audio tests and mixed Latin/Devanagari tokens on Hinglish clips (`q095`, `q096`).
- **Residual gate and script edge cases**: `q058` (MBBS/Dentistry) cleared the deterministic low-confidence gate before Gemini refused properly, and `q085` (Hindi refusal) / `q091` (Hinglish) showed occasional cross-script token drift.
