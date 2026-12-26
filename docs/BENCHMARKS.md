# Voice RAG Measured Ablations & Unit Economics

**Source Data**: [`docs/benchmarks.json`](benchmarks.json) (`schema_version: 2.0`, `mode: "measured"`, generated `2026-12-26T12:37:47.554626+00:00`)  
**Knowledge Pack**: `data/packs/pacific_crest_uni` (16 Markdown documents, `FastEmbedder` `paraphrase-multilingual-MiniLM-L12-v2` + BM25 RRF)

> **Measurement Boundary**: Every latency, WER/CER, and Recall@5 number below comes directly from live API execution in `eval/run_audio_bench.py --mode measured`. Zero synthetic constants, ratio fallbacks, or unmeasured orchestrator latency deltas are included. Ablation A preserves the matched pairs captured prior to Gemini Free-Tier daily quota exhaustion (`500 RPD`, recording `HTTP 429` failures explicitly as `null`); Ablations B and C were refreshed cleanly via `--ablations b,c --merge-existing docs/benchmarks.json`. Published vendor pricing math (Section D) is isolated in `unit_economics` and contains zero latency claims.

---

## Ablation A — Pre-Turn RAG vs. Tool-Call RAG Latency (`gemini-3.5-flash-lite`)

Compares single-hop context injection (`pre_turn`: local `HybridRetriever.retrieve` + single streaming `gemini-3.5-flash-lite` call) against two-hop tool calling (`tool_call`: streaming call #1 with `search_knowledge_base` declaration -> local `HybridRetriever.retrieve` -> streaming call #2) across 15 bilingual queries from `eval/questions_100.jsonl` (6 EN, 5 HI, 4 Hinglish; warmup excluded; alternating arm order).

> **Quota Boundary**: The Gemini API key in `agent/.env.local` hit its Free-Tier `GenerateRequestsPerDayPerProjectPerModel-FreeTier` (`500/day`) limit mid-run after earlier 100-question `--mode full` evaluation runs. `pre_turn` completed **9/15** queries (6 EN + 3 HI, with rate-limit tail throttling on `q070`/`q071` before 429) and `tool_call` completed **6/15** queries (6 EN, `6/6 = 100%` invoked `search_knowledge_base`). Remaining queries recorded explicit `HTTP 429` errors with `null` latencies.

### Matched-Pair Comparison (`n=6` EN queries where both arms completed)

| Metric | `pre_turn` (Single-Hop) | `tool_call` (Two-Hop) | Exact Latency Savings (`tool_call - pre_turn`) |
| :--- | ---: | ---: | ---: |
| **Combined TTFT p50** | **943.807 ms** | 1,622.496 ms | **678.689 ms saved (41.83% faster)** |
| **Combined TTFT p95** | **1,329.533 ms** | 1,835.775 ms | **506.242 ms saved (27.58% faster)** |
| **Combined TTFT Mean** | **993.451 ms** | 1,642.046 ms | **648.595 ms saved (39.50% faster)** |

### Full-Arm Aggregates (Including Incomplete Rate-Throttled Tail)

- **`pre_turn` (`9/15` ok, `6` HTTP 429)**: `rag_ms` p50 `22.664 ms` / p95 `26.279 ms` / mean `22.143 ms`; `llm_ttft_ms` p50 `1,011.606 ms` / p95 `4,031.942 ms` / mean `1,619.294 ms`; `llm_total_ms` p50 `1,240.023 ms` / p95 `4,229.327 ms` / mean `1,849.287 ms`; `combined_ttft_ms` p50 `1,035.276 ms` / p95 `4,055.138 ms` / mean `1,641.437 ms`.
- **`tool_call` (`6/15` ok, `9` HTTP 429, `6/6` invoked tool)**: `tool_decision_ms` p50 `745.669 ms` / p95 `835.066 ms` / mean `761.962 ms`; `rag_ms` p50 `19.512 ms` / p95 `22.016 ms` / mean `19.508 ms`; `answer_ttft_ms` p50 `860.179 ms` / p95 `983.772 ms` / mean `860.577 ms`; `answer_total_ms` p50 `1,043.697 ms` / p95 `1,300.059 ms` / mean `1,092.396 ms`; `combined_ttft_ms` p50 `1,622.496 ms` / p95 `1,835.775 ms` / mean `1,642.046 ms`.

---

## Ablation B — ElevenLabs Streaming TTS TTFB (4 Models, `n=10`)

Measured live streaming **Time-To-First-Audio-Byte (`ttfb_ms`)** and total synthesis time over persistent TLS connections (`mp3_22050_32`, Alexandra voice `kdmDKE6EkgrWrrykO9Qt`, `n=10` short bilingual answers: 4 EN, 3 HI, 3 Hinglish, rotated alternating order, warmup excluded, `10/10` succeeded on all 4 models).

| Model | Streaming Endpoint | TTFB p50 | TTFB p95 | Delta vs. Flash | Total Synth p50 | Total Synth p95 | Audio Bytes | Published TTS $/min |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`eleven_flash_v2_5`** | `POST /v1/text-to-speech/{voice_id}/stream` | **193.672 ms** | **204.482 ms** | Baseline | **332.505 ms** | **385.352 ms** | 402,621 B | **$0.0720** |
| **`eleven_turbo_v2_5`** | `POST /v1/text-to-speech/{voice_id}/stream` | 316.275 ms | 384.363 ms | +122.603 ms | 335.548 ms | 394.535 ms | 399,592 B | **$0.0720** |
| **`eleven_v4_turbo`** | `POST /v1/text-to-dialogue/stream` | 337.651 ms | 455.272 ms | +143.979 ms | 1,483.945 ms | 2,213.802 ms | 446,822 B | **$0.0720** |
| **`eleven_v4`** | `POST /v1/text-to-dialogue/stream` | 1,035.128 ms | 1,309.740 ms | +841.456 ms | 3,752.668 ms | 5,218.325 ms | 445,985 B | $0.0960 |

- **Production Default Decision (`eleven_v4` -> `eleven_v4_turbo`)**:
  - `eleven_v4` delivers dialogue prosody at a steep **+841.5 ms p50 TTFB** penalty (`1,035.1 ms` vs. `193.7 ms`) and `+$0.0240/min` cost.
  - **`eleven_v4_turbo`** is now the default `ELEVEN_TTS_MODEL` in `rag_core.config.Settings`, `.env.example`, and `agent/.env.example`: it routes through the exact same `POST /v1/text-to-dialogue/stream` endpoint (retaining 129-language support and dialogue prosody) while cutting p50 TTFB by **697.5 ms** (`337.7 ms` vs. `1,035.1 ms`), p95 TTFB by **854.5 ms** (`455.3 ms` vs. `1,309.7 ms`), and reducing TTS COGS by **-25%** (`$0.0720/min` vs. `$0.0960/min`; `$0.087704/min` blended stack with Nova-3 Multi).
  - **`eleven_flash_v2_5`** remains the absolute latency floor (`193.7 ms` p50 / `204.5 ms` p95 TTFB; `332.5 ms` total synthesis).

---

## Ablation C — End-to-End Audio-In STT Accuracy & Post-ASR RAG Degradation (`n=15`)

15 bilingual queries (6 EN, 5 HI, 4 Hinglish) containing target domain terms (`CGPA`, `WAM`, `AUD`, `CRICOS`, `OSHC`, `PCU`, `Subclass 485`, `2027`) were synthesized to 16kHz PCM WAV via `eleven_v4` (cached under `.cache/audio_bench/`) and transcribed via **Deepgram Nova-3 Multi** (`model=nova-3`, `language=multi`, `smart_format=true`, `punctuate=true`, **`REST /v1/listen`**), alternating `without_keyterms` vs. `with_keyterms` (13 `DOMAIN_KEYTERMS` in `agent/src/agent.py`, adding `CGPA` and `AUD`), `15/15` succeeded.

### Overall Comparison & Before/After Keyterm Update

| Variant | STT Latency p50 / p95 | Norm. WER | Norm. CER | Domain-Term Rate | Clean Recall@5 | Post-ASR Recall@5 | Post-ASR MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Without Keyterms** | 825.548 / 1,103.688 ms | 29.75% | 24.90% | 53.33% (16/30) | 100.0% | **100.0%** (`0.0` delta) | 0.9667 |
| **Pass 3A Keyterms (11 terms, pre-fix)** | 299.922 / 374.359 ms | 29.75% | 24.49% | **56.67% (17/30)** | 100.0% | **100.0%** (`0.0` delta) | 0.9667 |
| **Updated Keyterms (13 terms `+CGPA,+AUD` + `smart_format=true`)** | 813.087 / 1,454.879 ms | **29.43%** | **24.44%** | **56.67% (17/30)** | 100.0% | **100.0%** (`0.0` delta) | 0.9667 |

*(Note: `agent/src/agent.py` previously omitted `smart_format=True` on live `deepgram.STT(...)` where `livekit-plugins-deepgram` defaults to `False`, and omitted `CGPA` and `AUD` from `DOMAIN_KEYTERMS`; both are now enabled in production.)*

### Breakdown by Language (`with_keyterms` vs. `without_keyterms`)

| Language (`n`) | WER (No KT -> With 13 KT) | CER (No KT -> With 13 KT) | Domain Terms (No KT -> With 13 KT) | Clean -> Post-ASR Recall@5 |
| :--- | ---: | ---: | ---: | ---: |
| `en` (`6`) | 17.60% -> 17.60% | 16.04% -> 16.18% | 6/13 (46.2%) -> 6/13 (46.2%) | 100.0% -> 100.0% |
| `hi` (`5`) | 19.42% -> **17.48%** | 20.19% -> **18.10%** | 6/9 (66.7%) -> **7/9 (77.8%)** | 100.0% -> 100.0% (`MRR 0.900`) |
| `hinglish` (`4`) | 59.09% -> 60.23% | 42.94% -> 43.35% | 4/8 (50.0%) -> 4/8 (50.0%) | 100.0% -> 100.0% |

### Why Raw Hinglish WER (~60%) Reflects Cross-Script Output & Key STT Findings

1. **Cross-Script Hinglish WER Artifact**: `eval/questions_100.jsonl` stores Hinglish queries in **Romanized Latin** (`ki`, `aur`, `mein`, `kitni`, `hai`, `saal`), whereas Deepgram Nova-3 `language=multi` emits spoken Hindi function words and numbers in **Devanagari** (`की`, `और`, `में`, `कितनी`, `है`, `साल`) and spoken English digits (`"2 thousand 27"`). Consequently, ~60% raw Hinglish WER is predominantly a **Latin-vs-Devanagari script mismatch**, not semantic transcription collapse. Downstream **Post-ASR Recall@5** measures real RAG resilience: because `FastEmbedder` (`paraphrase-multilingual-MiniLM-L12-v2`) maps English, Romanized Hinglish, and Devanagari into a shared embedding space, **Post-ASR Recall@5 stayed 100.0% (1.0000)** across all 15 clips (`MRR 0.9667`, dipping only on `q070` where `"cleared backlogs"` became `"क्लियर्ड बैकलॉग"`).
2. **Effect of `13` Keyterms (`+CGPA, +AUD`) + `smart_format=true`**:
   - **Fixed vs. Pass 3A**: On `q095`, Deepgram switched from `"सबकलास 185"` to **`"सबकलास 485"`** (cutting `q095` WER `0.68 -> 0.64` and Hinglish WER `61.36% -> 60.23%`; overall WER `29.75% -> 29.43%`); on `q071`, `"WAM %"` normalized to `"WAM"`. Across both keyterm runs, `WAM` improved `80% -> 100%` (5/5) and `PCU` improved `66.7% -> 100%` (3/3).
   - **Persistent Nova-3 `multi` Limits**: `CRICOS` (`0/2`, `"Crico's"`/`"CRICO's"`), `Subclass 485` (`0/4`, `"four eighty five"`/`"सबकलास 405"`/`"सबकलास 485"`), `2027` (`3/8`, `"twenty twenty seven"`/`"03/2027"`/`"2,027"`), and `CGPA` (`1/3` with keyterms due to `"82CGPA"` concatenation on `q079` and Devanagari `"सीजीपीए"` on `q096`) remain challenging under Nova-3 `language=multi` even with `smart_format=true`.

---

## Section D — Transparent Unit Economics (Published Vendor Pricing Math Only)

Computed deterministically via `rag_core.telemetry.estimate_cost_per_minute_usd` (`3.0 turns/min`, `1,200` input tokens/turn, `120` output tokens/turn, `320` TTS chars/turn; `livekit-cloud` and `pipecat-cloud` both priced at `$0.010/min` runtime). **These are published vendor pricing figures, not latency benchmarks.**

| Voice Stack | STT ($/min) | LLM ($/min) | TTS ($/min) | Runtime ($/min) | **Blended $/min** | **1,000 min/mo** | **10,000 min/mo** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Deepgram Nova-3 Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / v4 Turbo** | $0.0052 | $0.000504 | $0.0720 | $0.0100 | **$0.087704** | **$87.70** | **$877.04** |
| **Deepgram Flux Multi + Gemini Flash + Flash v2.5 / Turbo v2.5 / v4 Turbo** | $0.0065 | $0.000504 | $0.0720 | $0.0100 | $0.089004 | $89.00 | $890.04 |
| **Deepgram Nova-3 Multi + Gemini Flash + ElevenLabs v4** | $0.0052 | $0.000504 | $0.0960 | $0.0100 | $0.111704 | $111.70 | $1,117.04 |
| **Deepgram Flux Multi + Gemini Flash + ElevenLabs v4** | $0.0065 | $0.000504 | $0.0960 | $0.0100 | $0.113004 | $113.00 | $1,130.04 |

### Framework Decoupling Parity (`services/pipecat_parity/`)

`services/pipecat_parity/runner.py` is a framework-decoupling parity proof demonstrating that Pipecat and LiveKit Agents (`agent/src/agent.py`) execute the exact same `packages/rag_core` hybrid retrieval, prompt-injection guardrails, voice formatting, and `TurnTelemetry` estimation logic without duplicated core code. No unmeasured LiveKit vs. Pipecat latency delta is claimed (`orchestrator_latency_delta_measured: false`).
