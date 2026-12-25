# syntax=docker/dockerfile:1

# Build from the monorepo root so both packages/rag_core and data/packs are included:
#   docker build -f agent/Dockerfile -t voice-rag-agent .
# For LiveKit Cloud deployment with a prebuilt image:
#   lk agent create --image voice-rag-agent --region <region>
ARG PYTHON_VERSION=3.14
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS base

ENV PYTHONUNBUFFERED=1
ENV UV_COMPILE_BYTECODE=1
ENV HF_HOME=/app/.cache/huggingface
ENV TORCH_HOME=/app/.cache/torch
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed

# --- Build stage ---
FROM base AS build

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    python3-dev \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy shared core package and agent dependency manifests for layer caching
COPY packages/rag_core/pyproject.toml packages/rag_core/uv.lock packages/rag_core/
COPY packages/rag_core/src packages/rag_core/src
COPY agent/pyproject.toml agent/uv.lock agent/
RUN mkdir -p agent/src

WORKDIR /app/agent
RUN uv sync --locked
RUN uv run --module livekit.agents download-files
RUN uv run python -c "from rag_core.retriever import FastEmbedder; FastEmbedder().embed_query('warmup')"

# Copy domain knowledge packs and agent runtime source
WORKDIR /app
COPY data/packs data/packs
COPY agent/src agent/src

# --- Production stage ---
FROM base

ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/app" \
    --shell "/sbin/nologin" \
    --uid "${UID}" \
    appuser

COPY --from=build --chown=appuser:appuser /app /app

WORKDIR /app/agent
USER appuser

CMD ["uv", "run", "--no-sync", "src/agent.py", "start"]
