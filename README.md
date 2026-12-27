<div align="center">

# voice-rag-bench

*Real-time multilingual Voice RAG benchmarking platform across LiveKit Agents and Pipecat.*

[![CI](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/ci.yml)
[![Weekly Eval](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml/badge.svg)](https://github.com/iworkforpurpose/voice-rag-bench/actions/workflows/weekly-eval.yml)
[![Live Playground](https://img.shields.io/badge/Live_Playground-voice--rag--bench.vercel.app-000000?style=flat-square&logo=vercel&logoColor=white)](https://voice-rag-bench.vercel.app)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-%2Fbenchmarks-0A84FF?style=flat-square)](https://voice-rag-bench.vercel.app/benchmarks)
[![100-Q Eval Explorer](https://img.shields.io/badge/100Q_Eval-%2Fevals-10B981?style=flat-square)](https://voice-rag-bench.vercel.app/evals)
[![Decision Memo](https://img.shields.io/badge/Report-docs%2FBENCHMARKS.md-475569?style=flat-square)](docs/BENCHMARKS.md)

[Results](#results) | [Architecture](#architecture) | [Engineering Notes](#engineering-notes) | [Experiments](#experiments) | [Try It Live](#try-it-live) | [Reproduce](#reproduce) | [Repo Map](#repo-map) | [Limitations](#limitations)

</div>

---

`voice-rag-bench` benchmarks real-time multilingual Voice RAG across **English**, **Devanagari Hindi**, and **Romanized Hinglish**. Both the LiveKit voice agent (`1.9.7`) and the Pipecat parity runner (`1.19.0`) import a single domain-agnostic retrieval, guardrail, formatting, and telemetry engine ([`packages/rag_core/`](packages/rag_core/)) backed by a 16-document admissions knowledge pack ([`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/)).

## Results

| Configuration | Combined TTFT p50 | TTS TTFB p50 | Clean / Post-ASR Recall@5 | 100-Q Correctness | Modeled Cost |
|---|---:|---:|---:|---:|---:|
| Tool-call RAG + `eleven_v4` (initial baseline) | 1,622 ms | 1,035 ms | 98.8% / 100.0% | 96.3% | $0.098/min |
| Pre-turn RAG + `eleven_v4` | 944 ms | 1,035 ms | 98.8% / 100.0% | 96.3% | $0.098/min |
| **Pre-turn RAG + `eleven_v4_turbo` (production default)** | **944 ms** | **338 ms** | **98.8% / 100.0%** | **96.3%** | **$0.060/min** |

Key takeaways from the saved evaluation ([`docs/eval_latest.json`](docs/eval_latest.json)) and live-API ablations ([`docs/benchmarks.json`](docs/benchmarks.json)):

- Injecting retrieved chunks before the LLM call cuts combined TTFT p50 by **679 ms (-41.8%)** on matched English pairs compared to two-hop tool calling (`944 ms` vs `1,622 ms`).
- Switching the default TTS model from `eleven_v4` to `eleven_v4_turbo` keeps the same `/v1/text-to-dialogue/stream` endpoint while cutting streaming TTFB p50 by **697 ms** (`338 ms` vs `1,035 ms`) and TTS cost by **50%** (`$0.0384/min` vs `$0.0768/min`, `$0.0596/min` blended with Deepgram Nova-3 Multi).
- Across 100 bilingual questions (`85` answerable, `15` refusal), hybrid dense + BM25 RRF retrieval achieves **98.8% Recall@5** in **4.5 ms p50** (`6.3 ms p95`), **100.0% archived 2026 document filtering** (`0` leaks), and **96.3% end-to-end answer correctness**.
- On 15 spoken queries transcribed by Deepgram Nova-3 Multi (`language=multi`), multilingual MiniLM embeddings hold **100.0% Post-ASR Recall@5** (`0.0` recall drop vs clean text).

![voice-rag-bench live playground, citations, telemetry waterfall, benchmarks, and evals walkthrough](docs/assets/demo-preview.gif)

---

## Architecture

![voice-rag-bench System Architecture](docs/architecture/system-diagram.svg)

1. **Input Guard & Hybrid Retrieval ([`packages/rag_core/`](packages/rag_core/))**: Runs multilingual prompt-injection detection (`100.0%` gate accuracy across English, Hindi, and Hinglish) and hybrid dense (`paraphrase-multilingual-MiniLM-L12-v2`) + BM25 RRF search. Documents marked `status: archived` (2026 tuition schedules) are excluded by default unless historical pricing is explicitly requested.
2. **LiveKit Voice Worker ([`agent/src/agent.py`](agent/src/agent.py))**: Streams audio over LiveKit Cloud (`ap-south`) using BVC noise cancellation, Silero VAD (`0.35s` min endpointing, 2-word barge-in), Deepgram Nova-3 Multi (`smart_format=true`, 13 domain keyterms), Gemini 3.5 Flash-Lite (`minimal` thinking), ElevenLabs `eleven_v4_turbo` with streaming Markdown/URL stripping, and a `180s` session timeout guard.
3. **WebRTC DataChannel Sideband ([`agent/src/telemetry_bridge.py`](agent/src/telemetry_bridge.py))**: Publishes structured citations (`rag.citations`) and per-turn latency/cost records (`rag.telemetry`) out-of-band so spoken replies stay concise and free of Markdown, tables, and URLs.
4. **Pipecat Parity & Edge Token Guard ([`services/pipecat_parity/runner.py`](services/pipecat_parity/runner.py), [`web/app/api/token/route.ts`](web/app/api/token/route.ts))**: Wires Pipecat `PipelineWorker` to the same `rag_core` modules without duplicating retrieval, guardrail, or telemetry logic (no unmeasured orchestrator latency delta is claimed). In Vercel production, `/api/token` mints 5-minute JWTs pinned to the configured agent and enforces a `10 req / 10 min` per-IP sliding window backed by Upstash Redis REST `/pipeline` (falling back to an in-memory window locally when Upstash env vars are unset).

---

## Engineering Notes

1. **Pre-turn context injection and disabling `preemptive_generation`**: Under tool-call RAG, Gemini spent `746 ms` p50 deciding to invoke the search tool before a `860 ms` p50 answer pass (`1,622 ms` combined p50). Pre-turn retrieval inserts context directly before the user message (`944 ms` combined p50) and also runs as a fallback inside `llm_node` for typed chat turns (`lk.chat`). `preemptive_generation` is disabled in both modes because speculative generations start before pre-turn retrieval completes, invalidating injected context and risking duplicate citation events.
2. **ElevenLabs streaming latency vs dialogue prosody**: Persistent-TLS streaming measurements across 10 bilingual turns showed `eleven_v4` averaged `1,035 ms` p50 TTFB (`1,310 ms` p95), `+841 ms` slower than `eleven_flash_v2_5` (`194 ms` p50). Moving the default to `eleven_v4_turbo` kept dialogue prosody and 129-language support while dropping TTFB to `338 ms` p50 (`455 ms` p95).
3. **LiveKit Cloud idle memory reduction (`3.9 GiB -> 2.02 GiB`)**: `AgentServer` defaults production idle processes to host vCPU count (`12` on LiveKit Cloud), prewarming 12 copies of the ONNX embedder and Silero VAD and pushing idle memory to `3.9 / 4 GiB`. Pinning `num_idle_processes=1`, limiting prewarm ONNX threads to `1`, and running `gc.collect()` reduced idle memory to `2.02 GiB`.
4. **Telemetry isolation by speech handle and typed turns**: Greetings, filler phrases, and timeout notices use `session.say()` and previously finalized shared turn accumulators prematurely. Keying accumulators by `speech_id`, ignoring non-answer speech handles, and omitting STT charges on typed `lk.chat` turns (where zero STT audio is processed) prevents zeroed hops and false STT billing.
5. **Multilingual retrieval and ASR fixes from the 100-question eval**:
   - Overlapping max-pooled embedding windows (`90`-word windows, `60`-word stride past `500` chars) fixed MiniLM 128-token truncation on long policy chunks (`q073`).
   - Raising RRF document repeat decay (`0.85 -> 0.90`, max 2 chunks per document) prevented dropping secondary fee/scholarship rows on multi-doc queries, lifting full-mode correctness from `90.7%` to `96.3%`.
   - Filtering 21 NFC-normalized Devanagari stopwords kept off-topic Hindi queries from passing the BM25 confidence threshold (`100.0%` Hindi refusal accuracy).
   - Enabling `smart_format=true` and adding `CGPA` and `AUD` to the 13 Deepgram keyterms lifted Hindi domain-term recognition from `66.7%` to `77.8%` and cut Hindi WER from `19.4%` to `17.5%`.
6. **Removing Tavus video avatars (`5c3f2b6`)**: Tavus CVI (`$0.350/min` alone) dominated blended per-minute COGS over voice-only (`$0.058-$0.098/min`), crowded mobile viewports needed for live citations and the latency HUD, and added zero retrieval or grounding accuracy.

### Cross-Script Retrieval Sample ([`docs/benchmarks.json`](docs/benchmarks.json), `q096`)

```text
Ground-truth Hinglish query (Romanized Latin in eval/questions_100.jsonl):
Monash nahi, PCU mein MSc Data Science ki 2027 fees aur Mumbai University 7.8 CGPA pe scholarship kitni milegi?

Deepgram Nova-3 Multi transcript (language=multi, 13 keyterms + smart_format=true):
मोनाश नहीं, PCU में MSC data science की 2,027 fees और Mumbai university, 78 सीजीपीए पर scholarship कितनी मिलेगी?

Result:
Raw WER = 52.6% (Latin vs Devanagari script mismatch + "2,027" + "78 सीजीपीए")
Post-ASR Recall@5 = 100.0% | Post-ASR MRR = 1.000 (all 4 target docs retrieved: pcu-02, pcu-09, pcu-08, pcu-06)
```

---

## Experiments

### 100-Question Bilingual Evaluation ([`docs/eval_latest.json`](docs/eval_latest.json), `--mode full`)

Run via [`eval/run_eval.py`](eval/run_eval.py) (`top_k=5`, `paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF, `4.5 ms` p50 / `6.3 ms` p95 retrieval):

| Slice | N (Ans / Ref) | Recall@5 | HitRate@5 | MRR | Archived Prec. | Full Refusal | Faithfulness | Correctness | Script / Concise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | **100 (85 / 15)** | **98.8%** | **100.0%** | **0.963** | **100.0%** | **100.0%** | **98.5%** | **96.3%** | **98.0% / 100.0%** |
| English | 60 (51 / 9) | 98.5% | 100.0% | 0.980 | 100.0% | 100.0% | 99.3% | 97.8% | 100.0% / 100.0% |
| Hindi | 25 (22 / 3) | 98.9% | 100.0% | 0.977 | 100.0% | 100.0% | 95.6% | 91.5% | 96.0% / 100.0% |
| Hinglish | 15 (12 / 3) | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | 100.0% | 98.7% | 93.3% / 100.0% |

Note: Both generation and LLM judging used `gemini-3.5-flash-lite` because Gemini Free-Tier caps non-lite models at `20` requests/day (`--judge-model` overrides this on paid quota). Residual errors: `q085` (Hindi refusal drifted into Urdu script, `0.50` faithfulness/correctness), `q091` (Hinglish mixed one Devanagari token), `q058` (MBBS/Dentistry cleared the deterministic refusal gate before Gemini refused accurately), and partial cross-doc/visa misses (`q033` `0.50` recall, `q048` `0.75` recall / `0.60` correctness, `q082` `0.75` recall / `0.67` correctness, `q046` `0.66` correctness, `q080` `0.30` correctness).

### Ablation A: Pre-Turn vs Tool-Call RAG (`gemini-3.5-flash-lite`, `n=6` Matched EN Pairs)

| Cohort (`n=6` Matched EN Pairs) | Combined TTFT p50 | Combined TTFT p95 | Combined TTFT Mean |
|---|---:|---:|---:|
| **Pre-Turn (Single-Hop)** | **944 ms** | **1,330 ms** | **993 ms** |
| Tool-Call (Two-Hop) | 1,622 ms | 1,836 ms | 1,642 ms |
| **Savings (`tool_call - pre_turn`)** | **-679 ms (-41.8%)** | **-506 ms (-27.6%)** | **-649 ms (-39.5%)** |

Free-Tier daily quota exhaustion (`HTTP 429`, `500` RPD) capped full runs at `9/15` pre-turn and `6/15` tool-call (`6/6` invoked `search_knowledge_base`: `746 ms` p50 decision + `20 ms` p50 RAG + `860 ms` p50 answer TTFT). Failed queries record explicit errors and `null` latencies.

### Ablation B: ElevenLabs Streaming TTS TTFB (`n=10`, Alexandra Voice, `mp3_22050_32`)

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs Flash | Total Synth p50 | TTS $/min |
|---|---|---:|---:|---:|---:|---:|
| `eleven_flash_v2_5` | `POST /v1/text-to-speech/{id}/stream` | **194 ms** | **204 ms** | Baseline | **333 ms** | **$0.0384** |
| `eleven_turbo_v2_5` | `POST /v1/text-to-speech/{id}/stream` | 316 ms | 384 ms | +123 ms | 336 ms | **$0.0384** |
| **`eleven_v4_turbo` (default)** | `POST /v1/text-to-dialogue/stream` | **338 ms** | **455 ms** | **+144 ms** | 1,484 ms | **$0.0384** |
| `eleven_v4` | `POST /v1/text-to-dialogue/stream` | 1,035 ms | 1,310 ms | +841 ms | 3,753 ms | $0.0768 |

### Ablation C: Deepgram Nova-3 Multi STT & Post-ASR Retrieval (`n=15` Clips: 6 EN, 5 HI, 4 Hinglish)

| Variant (`REST /v1/listen`, `smart_format=true`) | STT p50 / p95 | Norm. WER | Hindi WER | Norm. CER | Domain Terms | Clean -> Post-ASR Recall@5 | Post-ASR MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without keyterms | 826 / 1,104 ms | 29.8% | 19.4% | 24.9% | 53.3% (16/30) | 100.0% -> **100.0%** | 0.967 |
| **With 13 keyterms** | **813 / 1,455 ms** | **29.4%** | **17.5%** | **24.4%** | **56.7% (17/30)** | **100.0% -> 100.0%** | **0.967** |

<details>
<summary>Per-language Ablation C STT & Post-ASR retrieval breakdown (en, hi, hinglish)</summary>

| Language (`n`) | WER (No KT -> With 13 KT) | CER (No KT -> With 13 KT) | Domain Terms (No KT -> With 13 KT) | Clean -> Post-ASR Recall@5 |
|---|---:|---:|---:|---:|
| `en` (`6`) | 17.6% -> 17.6% | 16.0% -> 16.2% | 6/13 (46.2%) -> 6/13 (46.2%) | 100.0% -> 100.0% |
| `hi` (`5`) | 19.4% -> **17.5%** | 20.2% -> **18.1%** | 6/9 (66.7%) -> **7/9 (77.8%)** | 100.0% -> 100.0% |
| `hinglish` (`4`) | 59.1% -> 60.2% | 42.9% -> 43.4% | 4/8 (50.0%) -> 4/8 (50.0%) | 100.0% -> 100.0% |

Hinglish raw WER (~60%) reflects a Romanized-vs-Devanagari script difference (Latin ground truth vs Nova-3 `language=multi` Devanagari output); MiniLM embeddings hold `100.0%` Post-ASR Recall@5.

</details>

### Modeled Unit Economics (Published December 2026 Vendor Rates Only)

Computed deterministically in [`packages/rag_core/src/rag_core/telemetry.py`](packages/rag_core/src/rag_core/telemetry.py) (`3.0` turns/min, `1,200` input tokens/turn, `120` output tokens/turn, `320` TTS chars/turn; Deepgram Nova-3 Multi `$0.0092/min`, Deepgram Flux Multi `$0.0078/min`, Gemini Flash `$0.30` / 1M input and `$2.50` / 1M output, ElevenLabs Flash/Turbo v2.5/`v4_turbo` `$0.040` / 1k chars, ElevenLabs `v4` `$0.080` / 1k chars, LiveKit Cloud / Pipecat Cloud `$0.010/min`; zero latency claims):

| Voice Stack | Blended $/min | 1,000 min/mo | 10,000 min/mo |
|---|---:|---:|---:|
| **Deepgram Flux Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo`** | **$0.0582** | **$58.18** | **$581.80** |
| Deepgram Nova-3 Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / `eleven_v4_turbo` | $0.0596 | $59.58 | $595.80 |
| Deepgram Flux Multi + Gemini Flash + `eleven_v4` | $0.0966 | $96.58 | $965.80 |
| Deepgram Nova-3 Multi + Gemini Flash + `eleven_v4` | $0.0980 | $97.98 | $979.80 |

---

## Try It Live

Open [voice-rag-bench.vercel.app](https://voice-rag-bench.vercel.app), queue a prompt or start a voice call, and check three behaviors:

1. **2027 Fees Archive Filter**: Ask `"What are the 2027 annual and total tuition fees in AUD for MSc in Data Science and AI?"` (or queue the first card before connecting). The agent speaks A$46,500 annual / A$93,000 total in 2-3 plain sentences and streams `pcu-02-msc-data-science-ai` (`2027`) on `rag.citations` without leaking archived 2026 fees.
2. **Hinglish Multi-Doc Join**: Ask `"Mumbai University 7.8 CGPA pe MSc Data Science ki 2027 fees aur scholarship kitni milegi?"`. The retriever joins grade conversion (`pcu-09`), merit scholarship tiers (`pcu-08`), and 2027 tuition (`pcu-02` / `pcu-06`), replying in Hinglish while updating `rag.citations` and `rag.telemetry`.
3. **Barge-In + PR Refusal Trap**: Interrupt mid-reply (`min_words=2` endpointing) or type in the live transcript chat box once the agent connects, then ask `"Can Pacific Crest University guarantee Australian Permanent Residency (PR) after graduating?"`. The agent declines PR or visa guarantees and refers to official admissions or MARA-registered migration agents.

---

## Reproduce

```bash
# 1. Configure local secrets
cp .env.example .env.local
cp web/.env.example web/.env.local
# Populate LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, DEEPGRAM_API_KEY, GEMINI_API_KEY, ELEVEN_API_KEY

# 2. Run all 5 test suites & checks (39 rag_core + 27 agent + 3 pipecat_parity + 18 eval + 11 web = 98 tests; Node 24+ required for web)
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

- [`packages/rag_core/`](packages/rag_core/): Domain-agnostic RAG engine (`chunker.py`, `retriever.py`, `guardrails.py`, `voice_formatter.py`, `telemetry.py`, `config.py`) + `39` pytest tests
- [`data/packs/pacific_crest_uni/`](data/packs/pacific_crest_uni/): `16` Markdown admissions documents with YAML frontmatter (15 active `2027`, 1 archived `2026`)
- [`agent/`](agent/): LiveKit Agents `1.9.7` runtime (`agent.py`, `telemetry_bridge.py`) + `27` unit tests
- [`services/pipecat_parity/`](services/pipecat_parity/): Thin Pipecat `1.19.0` parity runner (`runner.py`) + `3` dry-run/source tests
- [`web/`](web/): Next.js 15 app (`/`, `/benchmarks`, `/evals`, `/api/token`, `/api/health`) + `11` Node tests
- [`eval/`](eval/): 100-question bilingual dataset (`questions_100.jsonl`), `run_eval.py`, `run_audio_bench.py` + `18` unit tests
- [`docs/`](docs/): [`BENCHMARKS.md`](docs/BENCHMARKS.md), [`benchmarks.json`](docs/benchmarks.json), [`eval_latest.json`](docs/eval_latest.json), [`system-diagram.svg`](docs/architecture/system-diagram.svg), [`demo-preview.gif`](docs/assets/demo-preview.gif)
- [`.github/workflows/`](.github/workflows/): [`ci.yml`](.github/workflows/ci.yml) (5 CI jobs) & [`weekly-eval.yml`](.github/workflows/weekly-eval.yml) (scheduled + manual 100-Q eval)

---

## Limitations

- **Single-model Free-Tier eval judging**: [`docs/eval_latest.json`](docs/eval_latest.json) used `gemini-3.5-flash-lite` as both generator and judge because Gemini Free-Tier caps non-lite models at `20` requests/day; pass `--judge-model` with paid quota to separate generator and judge.
- **Ablation A sample cap**: Free-Tier `500` RPD exhaustion limited matched pre-turn vs tool-call latency comparisons to `n=6` English pairs (`9/15` pre-turn, `6/15` tool-call).
- **Nova-3 `multi` domain-term and script limits**: Even with `13` keyterms and `smart_format=true`, Deepgram Nova-3 `language=multi` missed `CRICOS` (`0/2`), `Subclass 485` (`0/4`), and `2027` (`3/8`) in audio tests and mixed Latin/Devanagari tokens on Hinglish clips (`q095`, `q096`).
- **Residual gate and script edge cases**: `q058` (MBBS/Dentistry) cleared the deterministic low-confidence gate before Gemini refused accurately, and `q085` (Hindi refusal) / `q091` (Hinglish) showed occasional cross-script token drift.
