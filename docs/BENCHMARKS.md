# Architecture & Unit-Economics Benchmarks Decision Memo

**Source Data**: [`docs/benchmarks.json`](benchmarks.json) (`schema_version: 1.0`, generated `2026-12-24T20:36:11.538664+00:00`)  
**Knowledge Pack**: `data/packs/pacific_crest_uni` (16 Markdown documents, table-preserving chunker)  
**Workload & Pricing Basis**: `3.0 turns/min`, `1,200 input tokens/turn`, `120 output tokens/turn`, `320 TTS chars/turn`, priced via `rag_core.telemetry.DEFAULT_PRICING` (Gemini Flash LLM at `$0.10/1M` input & `$0.40/1M` output = `$0.000504/min`; LiveKit Cloud / Pipecat Cloud runtime at `$0.010/min`; Tavus CVI at `$0.350/min`).

> **Measurement Boundary**: In the recorded `offline` run (`mode: "offline"`), local hybrid RAG latencies (`0.157–0.216 ms`) are directly measured using `deterministic_hash` embeddings, while cloud network hops (`eot_ms`, `asr_ms`, `llm_ttft_ms`, `tts_ttfb_ms`, `avatar_sync_ms`) represent deterministic 5-sample reference profiles calibrated to `DEFAULT_PRICING`. Live API timing (`--mode measured`) is implemented in `eval/run_audio_bench.py`.

---

## 1. Dimension Comparison Summaries

### 1.1 Orchestration: LiveKit Agents vs. Pipecat

| Orchestration | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | Key Architectural Capabilities |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **LiveKit Agents** | **772.703** | **931.569** | $0.087704 | $0.463004 | Native WebRTC DataChannel (`citations`), built-in preemptive turn handling, `lk agent debugger` / `simulate` |
| **Pipecat** | 789.703 | 950.769 | $0.087704 | $0.463004 | Portable frame-processor pipeline (`PipelineWorker`), identical `rag_core` & telemetry parity |

- **Delta**: LiveKit Agents saves **17.0 ms** average p50 (`-19.2 ms` avg p95) at identical `$0.010/min` runtime cost.

### 1.2 Speech Recognition (ASR): Deepgram Nova-3 Multi vs. Deepgram Flux Multi

| ASR Model | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | STT Component ($/min) | Trade-Off |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Deepgram Nova-3 Multi** | 815.703 | 982.069 | $0.087704 | $0.461704 | **$0.0052** | Proven Hindi/Hinglish/English multilingual transcription (`language=multi`) |
| **Deepgram Flux Multi** | **746.703** | **900.269** | $0.089004 | $0.463004 | $0.0065 | Integrated turn-end detection cuts EOT + ASR by **69.0 ms** p50 (`-81.8 ms` p95) for `+$0.0013/min` |

### 1.3 Text-to-Speech (TTS): ElevenLabs Flash v2.5 vs. ElevenLabs v4

| TTS Model | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | TTS Component ($/min) | Trade-Off |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **ElevenLabs Flash v2.5** | **737.703** | **888.369** | **$0.087704** | $0.439004 | **$0.0720** | **87.0 ms** faster p50 TTFB (`155 ms` vs `242 ms`) and **25% cheaper** TTS (`-24¢/10 min`) |
| **ElevenLabs v4** | 824.703 | 993.969 | $0.111704 | $0.463004 | $0.0960 | Higher conversational prosody via dialogue endpoint; pushes avatar p95 past `1,000 ms` |

### 1.4 Modality: Voice-Only vs. Tavus CVI Avatar

| Modality | Avg p50 E2E (ms) | Avg p95 E2E (ms) | Min Cost ($/min) | Max Cost ($/min) | Avatar Component ($/min) | Impact |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Voice-Only** | **733.203** | **878.769** | **$0.087704** | **$0.113004** | **$0.0000** | Sub-900 ms p95 across every voice stack; 4.99x cheaper than always-on avatar |
| **Tavus CVI Avatar** | 829.203 | 1003.569 | $0.437704 | $0.463004 | $0.3500 | Adds `+96.0 ms` p50 / `+124.8 ms` p95 lip-sync hop and dominates **76%–80%** of per-minute COGS |

---

## 2. Full 16-Configuration Latency & Cost Matrix

All stacks use `gemini-flash` (`llm_ttft_ms`: `230.0 ms` p50 / `279.0 ms` p95 on LiveKit; `238.0 ms` p50 / `288.4 ms` p95 on Pipecat; `$0.000504/min`) and measured local RAG (`0.199 ms` p50 / `0.213 ms` p95).

| Configuration ID | EOT p50 | ASR p50 | LLM p50 | TTS p50 | Avatar p50 | **E2E p50 (ms)** | **E2E p95 (ms)** | **Cost ($/min)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `livekit__deepgram-flux-multi__elevenlabs-flash-v2.5__voice_only` | 140.0 | 122.0 | 230.0 | 155.0 | 0.0 | **647.203** | **775.569** | $0.089004 |
| `pipecat__deepgram-flux-multi__elevenlabs-flash-v2.5__voice_only` | 148.0 | 122.0 | 238.0 | 155.0 | 0.0 | 663.203 | 794.569 | $0.089004 |
| `livekit__deepgram-nova-3-multi__elevenlabs-flash-v2.5__voice_only` | 195.0 | 135.0 | 230.0 | 155.0 | 0.0 | 715.203 | 857.169 | **$0.087704** |
| `pipecat__deepgram-nova-3-multi__elevenlabs-flash-v2.5__voice_only` | 205.0 | 135.0 | 238.0 | 155.0 | 0.0 | 733.203 | 876.569 | **$0.087704** |
| `livekit__deepgram-flux-multi__elevenlabs-v4__voice_only` | 140.0 | 122.0 | 230.0 | 242.0 | 0.0 | 734.203 | 881.169 | $0.113004 |
| `livekit__deepgram-flux-multi__elevenlabs-flash-v2.5__avatar` | 140.0 | 122.0 | 230.0 | 155.0 | 96.0 | 743.203 | 900.369 | $0.439004 |
| `pipecat__deepgram-flux-multi__elevenlabs-v4__voice_only` | 148.0 | 122.0 | 238.0 | 242.0 | 0.0 | 750.203 | 900.169 | $0.113004 |
| `pipecat__deepgram-flux-multi__elevenlabs-flash-v2.5__avatar` | 148.0 | 122.0 | 238.0 | 155.0 | 96.0 | 759.203 | 919.369 | $0.439004 |
| `livekit__deepgram-nova-3-multi__elevenlabs-v4__voice_only` | 195.0 | 135.0 | 230.0 | 242.0 | 0.0 | 802.203 | 962.769 | $0.111704 |
| `livekit__deepgram-nova-3-multi__elevenlabs-flash-v2.5__avatar` | 195.0 | 135.0 | 230.0 | 155.0 | 96.0 | 811.203 | 981.969 | $0.437704 |
| `pipecat__deepgram-nova-3-multi__elevenlabs-v4__voice_only` | 205.0 | 135.0 | 238.0 | 242.0 | 0.0 | 820.203 | 982.169 | $0.111704 |
| `pipecat__deepgram-nova-3-multi__elevenlabs-flash-v2.5__avatar` | 205.0 | 135.0 | 238.0 | 155.0 | 96.0 | 829.203 | 1001.369 | $0.437704 |
| `livekit__deepgram-flux-multi__elevenlabs-v4__avatar` | 140.0 | 122.0 | 230.0 | 242.0 | 96.0 | 830.203 | 1005.969 | $0.463004 |
| `pipecat__deepgram-flux-multi__elevenlabs-v4__avatar` | 148.0 | 122.0 | 238.0 | 242.0 | 96.0 | 846.203 | 1024.969 | $0.463004 |
| `livekit__deepgram-nova-3-multi__elevenlabs-v4__avatar` | 195.0 | 135.0 | 230.0 | 242.0 | 96.0 | 898.203 | 1087.569 | $0.461704 |
| `pipecat__deepgram-nova-3-multi__elevenlabs-v4__avatar` | 205.0 | 135.0 | 238.0 | 242.0 | 96.0 | 916.203 | 1106.969 | $0.461704 |

### Measured Local RAG Queries (`docs/benchmarks.json`)

| Query ID | Language | Category | `include_archived` | Top Retrieved `doc_id` | Local RAG (ms) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `q1_en_tuition` | `en` | `tuition_table` | `false` | `pcu-02-msc-data-science-ai` | 0.199 |
| `q2_en_nursing` | `en` | `english_proficiency` | `false` | `pcu-03-bachelor-nursing-ahpra` | 0.165 |
| `q3_hinglish_fees` | `hinglish` | `bilingual_hinglish` | `false` | `pcu-02-msc-data-science-ai` | 0.203 |
| `q4_hi_visa` | `hi` | `bilingual_hindi` | `false` | `pcu-12-student-visa-500-guidance` | 0.216 |
| `q5_en_archived` | `en` | `archived_filter` | `true` | `pcu-07-tuition-fees-2026-archived` | 0.157 |

---

## 3. Unit Economics: 1,000 min/month vs. 10,000 min/month

`rag_core.config.Settings` enforces `MAX_SESSION_SECONDS = 180` (3 min session cap) and `MAX_AVATAR_SECONDS = 90` (1.5 min Tavus avatar cap), with opt-in `avatar_enabled: false` by default. Under **Hybrid 90s-Gated Avatar**:
- **Worst-Case 50% Duty Cycle**: Every caller opts in and consumes the full 90s avatar allowance out of 180s (`0.5 × $0.350 = $0.175/min` avatar overhead).
- **Expected 10% Duty Cycle**: 20% of sessions opt in to avatar mode and run up to the 90s/180s cap (`0.20 × 0.50 × $0.350 = $0.035/min` blended avatar overhead).

| Base Stack & Deployment Mode | Blended $/min | **1,000 min / month** | **10,000 min / month** | Savings vs. Always-On |
| :--- | ---: | ---: | ---: | ---: |
| **LiveKit + Nova-3 Multi + Flash v2.5** *(Cost Floor)* | | | | |
| - Voice-Only (Default) | $0.087704 | **$87.70** | **$877.04** | **-80.0%** |
| - Hybrid 90s-Gated Avatar (20% opt-in / 10% duty) | $0.122704 | $122.70 | $1,227.04 | -72.0% |
| - Hybrid 90s-Gated Avatar (100% opt-in / 50% cap) | $0.262704 | $262.70 | $2,627.04 | -40.0% |
| - Always-On Tavus CVI Avatar | $0.437704 | $437.70 | $4,377.04 | Baseline |
| **LiveKit + Flux Multi + Flash v2.5** *(Latency Floor)* | | | | |
| - Voice-Only (Default) | $0.089004 | **$89.00** | **$890.04** | **-79.7%** |
| - Hybrid 90s-Gated Avatar (20% opt-in / 10% duty) | $0.124004 | $124.00 | $1,240.04 | -71.8% |
| - Hybrid 90s-Gated Avatar (100% opt-in / 50% cap) | $0.264004 | $264.00 | $2,640.04 | -39.9% |
| - Always-On Tavus CVI Avatar | $0.439004 | $439.00 | $4,390.04 | Baseline |
| **LiveKit + Nova-3 Multi + ElevenLabs v4** *(Premium TTS)* | | | | |
| - Voice-Only | $0.111704 | $111.70 | $1,117.04 | -75.8% |
| - Hybrid 90s-Gated Avatar (20% opt-in / 10% duty) | $0.146704 | $146.70 | $1,467.04 | -68.2% |
| - Hybrid 90s-Gated Avatar (100% opt-in / 50% cap) | $0.286704 | $286.70 | $2,867.04 | -38.0% |
| - Always-On Tavus CVI Avatar | $0.461704 | $461.70 | $4,617.04 | Baseline |

At **10,000 min/month**, switching from Always-On Tavus CVI to **Voice-Only + Opt-In 90s-Gated Avatar** (at 20% opt-in) saves **$3,150.00/month** (`$4,377.04` -> `$1,227.04` on Nova-3 + Flash v2.5) while keeping `80%` of calls at `647–715 ms` p50 latency.

---

## 4. Architectural Recommendation

1. **Default to Voice-Only + Opt-In 90s-Gated Tavus CVI Avatar**:  
   Always-on Tavus CVI costs `$0.350/min` on its own—**4× the entire rest of the voice stack combined** (`$0.0877/min` for STT + LLM + TTS + WebRTC)—and adds `96.0 ms` p50 / `124.8 ms` p95 video-sync latency, pushing `p95` across the `1,000 ms` conversational threshold on `v4` and `Nova-3` stacks. Gating Tavus behind explicit client opt-in (`avatar_enabled: true` in room metadata) and an automatic `90s` timeout (`MAX_AVATAR_SECONDS=90`) gives prospective students/parents high-touch video counseling on demand while cutting avatar COGS by `72%–80%`.

2. **Standardize on LiveKit Agents as Primary Orchestrator with Pipecat Parity**:  
   LiveKit delivers **17.0 ms lower avg p50** (`772.7 ms` vs `789.7 ms`) and **19.2 ms lower avg p95** (`931.6 ms` vs `950.8 ms`) at the same `$0.010/min` runtime rate, plus first-class WebRTC DataChannel topics (`citations`, `telemetry`), preemptive turn handling (`TurnHandlingOptions`), and non-interactive CI testing (`lk agent debugger` / `lk agent simulate`). Keeping `services/pipecat_parity/` wired to the exact same `packages/rag_core` retrieval, guardrails, and telemetry modules eliminates vendor lock-in with zero duplicated business logic.

3. **Recommended Production Provider Profiles**:
   - **Scale / Latency-Optimized Default**: `LiveKit Agents + Deepgram Flux Multi + ElevenLabs Flash v2.5 + Voice-Only` (`647.2 ms` p50 / `775.6 ms` p95, `$0.0890/min`), or `Deepgram Nova-3 Multi` (`715.2 ms` p50 / `857.2 ms` p95, `$0.0877/min`) when multilingual Hindi/Hinglish code-switching WER takes priority over EOT speed.
   - **High-Expressiveness Profile**: Upgrade TTS to `ElevenLabs v4` (`+$0.024/min`, `+87 ms` p50 TTFB) only for curated demo rooms or flagship counselor sessions, paired with `Flash v2.5` for routine admissions triage.
