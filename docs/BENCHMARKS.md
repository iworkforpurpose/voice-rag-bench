# Architecture & Unit-Economics Benchmarks Decision Memo

**Source Data**: [`docs/benchmarks.json`](benchmarks.json) (`schema_version: 1.0`, generated `2026-12-25T10:48:30.193508+00:00`)  
**Knowledge Pack**: `data/packs/pacific_crest_uni` (16 Markdown documents, table-preserving chunker)  
**Workload & Pricing Basis**: `3.0 turns/min`, `1,200 input tokens/turn`, `120 output tokens/turn`, `320 TTS chars/turn`, priced via `rag_core.telemetry.DEFAULT_PRICING` (Gemini Flash LLM at `$0.10/1M` input & `$0.40/1M` output = `$0.000504/min`; LiveKit Cloud / Pipecat Cloud runtime at `$0.010/min`).

> **Measurement Boundary**: In the recorded `offline` run (`mode: "offline"`), local hybrid RAG latencies (`0.157–0.207 ms`) are directly measured using `deterministic_hash` embeddings, while cloud network hops (`eot_ms`, `asr_ms`, `llm_ttft_ms`, `tts_ttfb_ms`) represent deterministic 5-sample reference profiles calibrated to `DEFAULT_PRICING`. Live API timing (`--mode measured`) is implemented in `eval/run_audio_bench.py`.

---

## 1. Dimension Comparison Summaries

### 1.1 Orchestration: LiveKit Agents vs. Pipecat

| Orchestration | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | Key Architectural Capabilities |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **LiveKit Agents** | **724.707** | **869.160** | $0.087704 | $0.113004 | Native WebRTC DataChannel (`rag.citations`, `rag.telemetry`), built-in preemptive turn handling, `lk agent debugger` / `simulate` |
| **Pipecat** | 741.707 | 888.360 | $0.087704 | $0.113004 | Portable frame-processor pipeline (`PipelineWorker`), identical `rag_core` & telemetry parity |

- **Delta**: LiveKit Agents saves **17.0 ms** average p50 (`-19.2 ms` avg p95) at identical `$0.010/min` runtime cost.

### 1.2 Speech Recognition (ASR): Deepgram Nova-3 Multi vs. Deepgram Flux Multi

| ASR Model | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | STT Component ($/min) | Trade-Off |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Deepgram Nova-3 Multi** | 767.707 | 919.660 | **$0.087704** | $0.111704 | **$0.0052** | Proven Hindi/Hinglish/English multilingual transcription (`language=multi`) |
| **Deepgram Flux Multi** | **698.707** | **837.860** | $0.089004 | $0.113004 | $0.0065 | Integrated turn-end detection cuts EOT + ASR by **69.0 ms** p50 (`-81.8 ms` p95) for `+$0.0013/min` |

### 1.3 Text-to-Speech (TTS): ElevenLabs Flash v2.5 vs. ElevenLabs v4

| TTS Model | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | TTS Component ($/min) | Trade-Off |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **ElevenLabs Flash v2.5** | **689.707** | **825.960** | **$0.087704** | **$0.089004** | **$0.0720** | **87.0 ms** faster p50 TTFB (`155 ms` vs `242 ms`) and **25% cheaper** TTS (`-24¢/10 min`) |
| **ElevenLabs v4** | 776.707 | 931.560 | $0.111704 | $0.113004 | $0.0960 | Higher conversational prosody via dialogue endpoint (`eleven_v4`) |

---

## 2. Full 8-Configuration Latency & Cost Matrix

All stacks use `gemini-flash` (`llm_ttft_ms`: `230.0 ms` p50 / `279.0 ms` p95 on LiveKit; `238.0 ms` p50 / `288.4 ms` p95 on Pipecat; `$0.000504/min`) and measured local RAG (`0.174 ms` p50 / `0.206 ms` p95).

| Configuration ID | EOT p50 | ASR p50 | LLM p50 | TTS p50 | **E2E p50 (ms)** | **E2E p95 (ms)** | **Cost ($/min)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `livekit__deepgram-flux-multi__elevenlabs-flash-v2.5` | 140.0 | 122.0 | 230.0 | 155.0 | **647.207** | **775.560** | $0.089004 |
| `pipecat__deepgram-flux-multi__elevenlabs-flash-v2.5` | 148.0 | 122.0 | 238.0 | 155.0 | 663.207 | 794.560 | $0.089004 |
| `livekit__deepgram-nova-3-multi__elevenlabs-flash-v2.5` | 195.0 | 135.0 | 230.0 | 155.0 | 715.207 | 857.160 | **$0.087704** |
| `pipecat__deepgram-nova-3-multi__elevenlabs-flash-v2.5` | 205.0 | 135.0 | 238.0 | 155.0 | 733.207 | 876.560 | **$0.087704** |
| `livekit__deepgram-flux-multi__elevenlabs-v4` | 140.0 | 122.0 | 230.0 | 242.0 | 734.207 | 881.160 | $0.113004 |
| `pipecat__deepgram-flux-multi__elevenlabs-v4` | 148.0 | 122.0 | 238.0 | 242.0 | 750.207 | 900.160 | $0.113004 |
| `livekit__deepgram-nova-3-multi__elevenlabs-v4` | 195.0 | 135.0 | 230.0 | 242.0 | 802.207 | 962.760 | $0.111704 |
| `pipecat__deepgram-nova-3-multi__elevenlabs-v4` | 205.0 | 135.0 | 238.0 | 242.0 | 820.207 | 982.160 | $0.111704 |

### Measured Local RAG Queries (`docs/benchmarks.json`)

| Query ID | Language | Category | `include_archived` | Top Retrieved `doc_id` | Local RAG (ms) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `q1_en_tuition` | `en` | `tuition_table` | `false` | `pcu-02-msc-data-science-ai` | 0.201 |
| `q2_en_nursing` | `en` | `english_proficiency` | `false` | `pcu-03-bachelor-nursing-ahpra` | 0.172 |
| `q3_hinglish_fees` | `hinglish` | `bilingual_hinglish` | `false` | `pcu-02-msc-data-science-ai` | 0.207 |
| `q4_hi_visa` | `hi` | `bilingual_hindi` | `false` | `pcu-12-student-visa-500-guidance` | 0.174 |
| `q5_en_archived` | `en` | `archived_filter` | `true` | `pcu-07-tuition-fees-2026-archived` | 0.157 |

---

## 3. Unit Economics: 1,000 min/month vs. 10,000 min/month

`rag_core.config.Settings` enforces `MAX_SESSION_SECONDS = 180` (3 min session cap) across all voice sessions. Because LiveKit Cloud and Pipecat Cloud share the `$0.010/min` runtime tier, the 8 configurations map to 4 steady-state unit-cost tiers:

| Voice Provider Stack | Blended $/min | **1,000 min / month** | **10,000 min / month** | vs. Cost Floor |
| :--- | ---: | ---: | ---: | ---: |
| **LiveKit / Pipecat + Nova-3 Multi + Flash v2.5** *(Cost Floor)* | **$0.087704** | **$87.70** | **$877.04** | **Baseline** |
| **LiveKit / Pipecat + Flux Multi + Flash v2.5** *(Latency Floor)* | $0.089004 | $89.00 | $890.04 | +1.5% (`+$13.00/10k min`) |
| **LiveKit / Pipecat + Nova-3 Multi + ElevenLabs v4** *(Multilingual Expressive)* | $0.111704 | $111.70 | $1,117.04 | +27.4% (`+$240.00/10k min`) |
| **LiveKit / Pipecat + Flux Multi + ElevenLabs v4** *(Fast EOT + Expressive)* | $0.113004 | $113.00 | $1,130.04 | +28.8% (`+$253.00/10k min`) |

All 8 voice-only configurations stay **under 985 ms p95 E2E** and between **$0.0877/min and $0.1130/min**, with ElevenLabs TTS accounting for `82%–86%` of total per-minute COGS.

---

## 4. Architectural Recommendation

1. **Standardize on LiveKit Agents as Primary Orchestrator with Pipecat Parity**:  
   LiveKit delivers **17.0 ms lower avg p50** (`724.7 ms` vs `741.7 ms`) and **19.2 ms lower avg p95** (`869.2 ms` vs `888.4 ms`) at the same `$0.010/min` runtime rate, plus native WebRTC DataChannel topics (`rag.citations`, `rag.telemetry`), preemptive turn handling (`TurnHandlingOptions`), and non-interactive CI testing (`lk agent debugger` / `lk agent simulate`). Keeping `services/pipecat_parity/` wired to the exact same `packages/rag_core` retrieval, guardrails, and telemetry modules eliminates vendor lock-in with zero duplicated business logic.

2. **Recommended Production Provider Profiles**:
   - **Scale / Latency-Optimized Default**: `LiveKit Agents + Deepgram Flux Multi + ElevenLabs Flash v2.5` (`647.2 ms` p50 / `775.6 ms` p95, `$0.0890/min`), or `Deepgram Nova-3 Multi` (`715.2 ms` p50 / `857.2 ms` p95, `$0.0877/min`) when multilingual Hindi/Hinglish code-switching WER takes priority over EOT speed.
   - **High-Expressiveness Profile**: Upgrade TTS to `ElevenLabs v4` (`+$0.024/min`, `+87 ms` p50 TTFB) when conversational dialogue prosody is prioritized over minimum TTFB (`802.2 ms` p50 / `962.8 ms` p95 with Nova-3 Multi).
