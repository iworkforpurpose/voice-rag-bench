# AGENTS.md — voice-rag-bench Engineering Rules

This repository implements a domain-agnostic, real-time multilingual Voice & Avatar RAG Benchmarking Platform comparing LiveKit Agents (`agent/`) and Pipecat (`services/pipecat_parity/`) on top of a shared core engine (`packages/rag_core/`).

## Non-Negotiable Engineering Rules

1. **Domain-Agnostic Core (`packages/rag_core`)**: `packages/rag_core` MUST remain 100% domain-agnostic; all domain knowledge loads from `data/packs/<pack_name>/`. Never hardcode domain-specific facts, prompts, institutions, or policy rules inside `packages/rag_core`.
2. **Single Shared RAG & Telemetry Core**: `agent/` (LiveKit) and `services/pipecat_parity/` (Pipecat) MUST both import `packages/rag_core` with zero duplicated retrieval, guardrail, or telemetry logic.
3. **Typed Configuration & Secrets Hygiene**: All secrets and runtime flags must be validated via `pydantic-settings` with fail-fast startup checks (`rag_core.config.Settings`). Never commit `.env` or `.env.local`.
4. **Table-Aware Chunking**: Preserve complete Markdown tables inside single chunks; never split a table mid-row.
5. **Active Document Filtering**: Default retrieval MUST filter out documents with `status: archived` unless explicitly requested.
6. **Voice-First Output & Separate Citations**: Voice responses must be concise (2-3 spoken sentences max unless asked for detail), contain zero raw Markdown or URLs, and return structured citation objects separately for the WebRTC DataChannel.
7. **LiveKit Non-Interactive Testing**: To test the LiveKit agent non-interactively during development, use `lk agent debugger` (check `lk agent debugger --help` first) and check logs when something fails.
8. **Mandatory Testing & Linting**: Every new module requires `pytest` tests and must pass `ruff check` and `pytest` before completion.

## Repository Layout

- `packages/rag_core/`: Domain-agnostic RAG engine, pack loader, chunking, hybrid retrieval, guardrails, config, and telemetry.
- `data/packs/<pack_name>/`: Domain knowledge packs as Markdown documents with YAML frontmatter.
- `agent/`: LiveKit voice & avatar agent runtime importing `rag-core`.
- `services/pipecat_parity/`: Pipecat parity runtime importing `rag-core`.
- `web/`: Next.js frontend with WebRTC DataChannel citation panel.
- `eval/`: Offline & live benchmarking scripts and evaluation datasets.
- `docs/architecture/`: Architecture decision records and system diagrams.

## Verification Commands

From `packages/rag_core/`:

```bash
uv sync
uv run ruff check .
uv run pytest
```
