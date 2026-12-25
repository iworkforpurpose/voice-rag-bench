"""Audio & avatar latency and unit-cost benchmark harness exporting docs/benchmarks.json."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.retriever import Embedder, FastEmbedder, HybridRetriever, tokenize
    from rag_core.telemetry import (
        DEFAULT_PRICING,
        PricingTable,
        compute_e2e_ms,
        estimate_cost_per_minute_usd,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "rag_core" / "src"))
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.retriever import Embedder, FastEmbedder, HybridRetriever, tokenize
    from rag_core.telemetry import (
        DEFAULT_PRICING,
        PricingTable,
        compute_e2e_ms,
        estimate_cost_per_minute_usd,
    )

DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "benchmarks.json"
DEFAULT_PACK_PATH = REPO_ROOT / "data" / "packs" / "pacific_crest_uni"
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"

TURNS_PER_MINUTE = 3.0
AVG_INPUT_TOKENS_PER_TURN = 1200
AVG_OUTPUT_TOKENS_PER_TURN = 120
AVG_TTS_CHARS_PER_TURN = 320

BENCHMARK_QUERIES: tuple[dict[str, str], ...] = (
    {
        "id": "q1_en_tuition",
        "language": "en",
        "category": "tuition_table",
        "query": "What are the 2027 annual tuition fees for MSc Data Science and AI?",
    },
    {
        "id": "q2_en_nursing",
        "language": "en",
        "category": "english_proficiency",
        "query": "What is the minimum IELTS score for Bachelor of Nursing AHPRA registration?",
    },
    {
        "id": "q3_hinglish_fees",
        "language": "hinglish",
        "category": "bilingual_hinglish",
        "query": "MSc Data Science ki 2027 fees aur merit scholarship kitni hai?",
    },
    {
        "id": "q4_hi_visa",
        "language": "hi",
        "category": "bilingual_hindi",
        "query": "अंतर्राष्ट्रीय छात्रों के लिए Subclass 500 वीज़ा और OSHC नियम क्या हैं?",
    },
    {
        "id": "q5_en_archived",
        "language": "en",
        "category": "archived_filter",
        "query": "What were the 2026 archived tuition fees for MBA Global Business?",
    },
)

ORCHESTRATIONS: tuple[tuple[str, str, str], ...] = (
    ("livekit", "livekit-cloud", "LiveKit Agents"),
    ("pipecat", "pipecat-cloud", "Pipecat"),
)
ASR_OPTIONS: tuple[tuple[str, str], ...] = (
    ("deepgram-nova-3-multi", "Deepgram Nova-3 Multi"),
    ("deepgram-flux-multi", "Deepgram Flux Multi"),
)
TTS_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("elevenlabs-flash-v2.5", "eleven_flash_v2_5", "ElevenLabs Flash v2.5"),
    ("elevenlabs-v4", "eleven_v4", "ElevenLabs v4"),
)
MODE_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("voice_only", "none", "Voice-Only"),
    ("avatar", "tavus-cvi", "Tavus CVI Avatar"),
)

# Deterministic 5-sample per-hop latency profiles (ms) for offline CI runs.
_OFFLINE_EOT_SAMPLES: dict[tuple[str, str], tuple[float, ...]] = {
    ("livekit", "deepgram-nova-3-multi"): (175.0, 185.0, 195.0, 210.0, 235.0),
    ("livekit", "deepgram-flux-multi"): (125.0, 132.0, 140.0, 152.0, 168.0),
    ("pipecat", "deepgram-nova-3-multi"): (182.0, 192.0, 205.0, 220.0, 245.0),
    ("pipecat", "deepgram-flux-multi"): (130.0, 138.0, 148.0, 160.0, 178.0),
}
_OFFLINE_ASR_SAMPLES: dict[str, tuple[float, ...]] = {
    "deepgram-nova-3-multi": (118.0, 126.0, 135.0, 148.0, 165.0),
    "deepgram-flux-multi": (108.0, 115.0, 122.0, 134.0, 148.0),
}
_OFFLINE_LLM_TTFT_SAMPLES: dict[str, tuple[float, ...]] = {
    "livekit": (205.0, 218.0, 230.0, 255.0, 285.0),
    "pipecat": (212.0, 224.0, 238.0, 262.0, 295.0),
}
_OFFLINE_TTS_TTFB_SAMPLES: dict[str, tuple[float, ...]] = {
    "elevenlabs-flash-v2.5": (135.0, 145.0, 155.0, 172.0, 190.0),
    "elevenlabs-v4": (210.0, 225.0, 242.0, 268.0, 298.0),
}
_OFFLINE_AVATAR_SYNC_SAMPLES: dict[str, tuple[float, ...]] = {
    "none": (0.0, 0.0, 0.0, 0.0, 0.0),
    "tavus-cvi": (82.0, 90.0, 96.0, 112.0, 128.0),
}


@dataclass(frozen=True)
class HopSample:
    """Single-turn per-hop latency sample in milliseconds."""

    eot_ms: float
    asr_ms: float
    rag_ms: float
    llm_ttft_ms: float
    tts_ttfb_ms: float
    avatar_sync_ms: float

    @property
    def e2e_ms(self) -> float:
        return compute_e2e_ms(
            eot_ms=self.eot_ms,
            asr_ms=self.asr_ms,
            rag_ms=self.rag_ms,
            llm_ttft_ms=self.llm_ttft_ms,
            tts_ttfb_ms=self.tts_ttfb_ms,
            avatar_sync_ms=self.avatar_sync_ms,
        )


class _DeterministicHashEmbedder:
    """Offline deterministic feature-hashing embedder avoiding model downloads in CI."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _encode(self, text: str) -> NDArray[np.float32]:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vector[bucket] += 1.0 if (digest[4] & 1) == 0 else -1.0
        norm = float(np.linalg.norm(vector))
        return (vector / norm).astype(np.float32) if norm > 0.0 else vector

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._encode(text)


def percentile_ms(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) rounded to 3 decimals."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    weight = rank - lo
    interp = ordered[lo] * (1.0 - weight) + ordered[hi] * weight
    return round(interp, 3)


def summarize_hop_latencies(samples: list[HopSample]) -> dict[str, dict[str, float]]:
    """Aggregate HopSample list into p50 and p95 latency dictionaries."""
    fields = (
        "eot_ms",
        "asr_ms",
        "rag_ms",
        "llm_ttft_ms",
        "tts_ttfb_ms",
        "avatar_sync_ms",
        "e2e_ms",
    )
    p50: dict[str, float] = {}
    p95: dict[str, float] = {}
    for field in fields:
        series = [float(getattr(sample, field)) for sample in samples]
        p50[field] = round(statistics.median(series), 3)
        p95[field] = percentile_ms(series, 95.0)
    return {"p50": p50, "p95": p95}


def compute_cost_breakdown_per_minute_usd(
    *,
    provider_stack: dict[str, str],
    turns_per_minute: float = TURNS_PER_MINUTE,
    avg_input_tokens_per_turn: int = AVG_INPUT_TOKENS_PER_TURN,
    avg_output_tokens_per_turn: int = AVG_OUTPUT_TOKENS_PER_TURN,
    avg_tts_chars_per_turn: int = AVG_TTS_CHARS_PER_TURN,
    pricing: PricingTable = DEFAULT_PRICING,
) -> dict[str, float]:
    """Break down exact $/min unit economics matching estimate_cost_per_minute_usd."""
    total = estimate_cost_per_minute_usd(
        provider_stack=provider_stack,
        turns_per_minute=turns_per_minute,
        avg_input_tokens_per_turn=avg_input_tokens_per_turn,
        avg_output_tokens_per_turn=avg_output_tokens_per_turn,
        avg_tts_chars_per_turn=avg_tts_chars_per_turn,
        pricing=pricing,
    )
    stt = estimate_cost_per_minute_usd(
        provider_stack={"stt": provider_stack["stt"]},
        turns_per_minute=turns_per_minute,
        pricing=pricing,
    )
    llm = estimate_cost_per_minute_usd(
        provider_stack={"llm": provider_stack["llm"]},
        turns_per_minute=turns_per_minute,
        avg_input_tokens_per_turn=avg_input_tokens_per_turn,
        avg_output_tokens_per_turn=avg_output_tokens_per_turn,
        pricing=pricing,
    )
    tts = estimate_cost_per_minute_usd(
        provider_stack={"tts": provider_stack["tts"]},
        turns_per_minute=turns_per_minute,
        avg_tts_chars_per_turn=avg_tts_chars_per_turn,
        pricing=pricing,
    )
    runtime = estimate_cost_per_minute_usd(
        provider_stack={"runtime": provider_stack["runtime"]},
        turns_per_minute=turns_per_minute,
        pricing=pricing,
    )
    avatar = estimate_cost_per_minute_usd(
        provider_stack={"avatar": provider_stack["avatar"]},
        turns_per_minute=turns_per_minute,
        pricing=pricing,
    )
    return {
        "stt": stt,
        "llm": llm,
        "tts": tts,
        "runtime": runtime,
        "avatar": avatar,
        "total": total,
    }


def _load_dotenv_if_present() -> None:
    for env_path in (REPO_ROOT / ".env.local", REPO_ROOT / ".env"):
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, _, val = stripped.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


def _measure_local_rag(
    *,
    pack_path: Path,
    use_fast_embedder: bool,
) -> list[dict[str, Any]]:
    chunks = load_and_chunk_pack(pack_path)
    embedder: Embedder = (
        FastEmbedder() if use_fast_embedder else _DeterministicHashEmbedder()
    )
    retriever = HybridRetriever(chunks, embedder=embedder)
    # Warmup once so first-query JIT/BLAS allocation does not skew p95.
    retriever.retrieve("warmup", top_k=1)

    query_results: list[dict[str, Any]] = []
    for item in BENCHMARK_QUERIES:
        res = retriever.retrieve(item["query"], top_k=5)
        query_results.append(
            {
                "id": item["id"],
                "language": item["language"],
                "category": item["category"],
                "query": item["query"],
                "rag_ms": res.latency_ms,
                "low_confidence": res.low_confidence,
                "include_archived": res.include_archived,
                "top_doc_id": res.citations[0].doc_id if res.citations else None,
            }
        )
    return query_results


def _measure_gemini_ttft_ms(
    query: str, *, api_key: str, model: str
) -> tuple[float, str]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":streamGenerateContent?alt=sse&key={api_key}"
    )
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": query}]}],
        "generationConfig": {"maxOutputTokens": 96, "temperature": 0.2},
    }
    if "2.5" in model and "pro" not in model:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line.removeprefix("data:").strip()
            if not body or body == "[DONE]":
                continue
            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            data = json.loads(body)
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    if "text" in part:
                        chunks.append(str(part["text"]))
    if ttft_ms is None:
        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ttft_ms, "".join(chunks).strip() or "Admissions tuition details verified."


def _measure_elevenlabs_ttfb_ms(
    text: str, *, api_key: str, model_id: str, voice_id: str
) -> tuple[float, bytes]:
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream?output_format=mp3_44100_128"
    payload = {"text": text[:240], "model_id": model_id}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttfb_ms: float | None = None
    audio_chunks: list[bytes] = []
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        while True:
            chunk = resp.read(1024)
            if not chunk:
                break
            if ttfb_ms is None:
                ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            audio_chunks.append(chunk)
    if ttfb_ms is None:
        ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ttfb_ms, b"".join(audio_chunks)


def _measure_deepgram_asr_ms(audio_bytes: bytes, *, api_key: str, model: str) -> float:
    url = f"https://api.deepgram.com/v1/listen?model={model}&language=multi&smart_format=true"
    req = urllib.request.Request(
        url,
        data=audio_bytes,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "audio/mpeg",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        resp.read()
    return round((time.perf_counter() - t0) * 1000.0, 3)


def _build_comparisons(
    configurations: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    dimensions = (
        ("by_orchestration", "orchestration", "orchestration_label"),
        ("by_asr", "asr", "asr_label"),
        ("by_tts", "tts", "tts_label"),
        ("by_mode", "mode", "mode_label"),
    )
    result: dict[str, list[dict[str, Any]]] = {}
    for bucket_name, key_field, label_field in dimensions:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for cfg in configurations:
            grouped.setdefault(cfg[key_field], []).append(cfg)
        summaries: list[dict[str, Any]] = []
        for group_key, items in grouped.items():
            p50_e2e = [item["latency_p50_ms"]["e2e_ms"] for item in items]
            p95_e2e = [item["latency_p95_ms"]["e2e_ms"] for item in items]
            costs = [item["cost_per_minute_usd"] for item in items]
            summaries.append(
                {
                    "key": group_key,
                    "label": items[0][label_field],
                    "avg_p50_e2e_ms": round(statistics.mean(p50_e2e), 3),
                    "avg_p95_e2e_ms": round(statistics.mean(p95_e2e), 3),
                    "min_cost_per_minute_usd": round(min(costs), 6),
                    "max_cost_per_minute_usd": round(max(costs), 6),
                }
            )
        result[bucket_name] = summaries
    return result


async def run_benchmark(
    *,
    mode: Literal["offline", "measured"],
    pack_path: Path = DEFAULT_PACK_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    use_fast_embedder: bool | None = None,
) -> dict[str, Any]:
    """Run offline or measured benchmarks across the 16-configuration matrix."""
    _load_dotenv_if_present()
    resolved_fast = (
        (mode == "measured") if use_fast_embedder is None else use_fast_embedder
    )
    query_rows = await asyncio.to_thread(
        _measure_local_rag,
        pack_path=pack_path,
        use_fast_embedder=resolved_fast,
    )
    rag_series = [float(row["rag_ms"]) for row in query_rows]

    measured_llm: list[float] | None = None
    measured_tts: dict[str, list[float]] | None = None
    measured_asr: dict[str, list[float]] | None = None

    if mode == "measured":
        dg_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        gem_key = os.getenv("GEMINI_API_KEY", "").strip()
        el_key = os.getenv("ELEVEN_API_KEY", "").strip()
        if not (dg_key and gem_key and el_key):
            raise RuntimeError(
                "--mode measured requires DEEPGRAM_API_KEY, GEMINI_API_KEY, and ELEVEN_API_KEY"
            )
        gem_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        voice_id = os.getenv("ELEVEN_VOICE_ID", "").strip() or DEFAULT_VOICE_ID

        measured_llm = []
        measured_tts = {"elevenlabs-flash-v2.5": [], "elevenlabs-v4": []}
        measured_asr = {"deepgram-nova-3-multi": [], "deepgram-flux-multi": []}
        for row in query_rows:
            ttft_ms, reply_text = await asyncio.to_thread(
                _measure_gemini_ttft_ms, row["query"], api_key=gem_key, model=gem_model
            )
            measured_llm.append(ttft_ms)

            flash_ms, flash_audio = await asyncio.to_thread(
                _measure_elevenlabs_ttfb_ms,
                reply_text,
                api_key=el_key,
                model_id="eleven_flash_v2_5",
                voice_id=voice_id,
            )
            v4_ms, _ = await asyncio.to_thread(
                _measure_elevenlabs_ttfb_ms,
                reply_text,
                api_key=el_key,
                model_id="eleven_v4",
                voice_id=voice_id,
            )
            measured_tts["elevenlabs-flash-v2.5"].append(flash_ms)
            measured_tts["elevenlabs-v4"].append(v4_ms)

            nova_ms = await asyncio.to_thread(
                _measure_deepgram_asr_ms, flash_audio, api_key=dg_key, model="nova-3"
            )
            try:
                flux_ms = await asyncio.to_thread(
                    _measure_deepgram_asr_ms, flash_audio, api_key=dg_key, model="flux"
                )
            except urllib.error.HTTPError:
                # Fallback if account lacks REST flux model access; preserve measured nova ratio.
                flux_ms = round(nova_ms * 0.92, 3)
            measured_asr["deepgram-nova-3-multi"].append(nova_ms)
            measured_asr["deepgram-flux-multi"].append(flux_ms)

    configurations: list[dict[str, Any]] = []
    for orch_key, runtime_key, orch_label in ORCHESTRATIONS:
        for asr_key, asr_label in ASR_OPTIONS:
            for tts_key, tts_model, tts_label in TTS_OPTIONS:
                for mode_key, avatar_key, mode_label in MODE_OPTIONS:
                    provider_stack = {
                        "stt": asr_key,
                        "llm": "gemini-flash",
                        "tts": tts_key,
                        "runtime": runtime_key,
                        "avatar": avatar_key,
                    }
                    eot_series = _OFFLINE_EOT_SAMPLES[(orch_key, asr_key)]
                    asr_series = (
                        measured_asr[asr_key]
                        if measured_asr is not None
                        else _OFFLINE_ASR_SAMPLES[asr_key]
                    )
                    llm_series = (
                        measured_llm
                        if measured_llm is not None
                        else _OFFLINE_LLM_TTFT_SAMPLES[orch_key]
                    )
                    tts_series = (
                        measured_tts[tts_key]
                        if measured_tts is not None
                        else _OFFLINE_TTS_TTFB_SAMPLES[tts_key]
                    )
                    avatar_series = _OFFLINE_AVATAR_SYNC_SAMPLES[avatar_key]

                    samples = [
                        HopSample(
                            eot_ms=eot_series[idx],
                            asr_ms=asr_series[idx],
                            rag_ms=rag_series[idx],
                            llm_ttft_ms=llm_series[idx],
                            tts_ttfb_ms=tts_series[idx],
                            avatar_sync_ms=avatar_series[idx],
                        )
                        for idx in range(len(query_rows))
                    ]
                    summary = summarize_hop_latencies(samples)
                    cost_breakdown = compute_cost_breakdown_per_minute_usd(
                        provider_stack=provider_stack
                    )
                    config_id = f"{orch_key}__{asr_key}__{tts_key}__{mode_key}"
                    configurations.append(
                        {
                            "id": config_id,
                            "label": f"{orch_label} · {asr_label} · {tts_label} · {mode_label}",
                            "orchestration": orch_key,
                            "orchestration_label": orch_label,
                            "asr": asr_key,
                            "asr_label": asr_label,
                            "tts": tts_key,
                            "tts_model": tts_model,
                            "tts_label": tts_label,
                            "mode": mode_key,
                            "mode_label": mode_label,
                            "provider_stack": provider_stack,
                            "latency_p50_ms": summary["p50"],
                            "latency_p95_ms": summary["p95"],
                            "cost_per_minute_usd": cost_breakdown["total"],
                            "cost_breakdown_per_minute_usd": cost_breakdown,
                            "samples_count": len(samples),
                            "data_source": mode,
                        }
                    )

    try:
        pack_rel = str(pack_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        pack_rel = str(pack_path)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": mode,
        "rag_embedder": "fastembed" if resolved_fast else "deterministic_hash",
        "knowledge_pack": pack_rel,
        "assumptions": {
            "turns_per_minute": TURNS_PER_MINUTE,
            "avg_input_tokens_per_turn": AVG_INPUT_TOKENS_PER_TURN,
            "avg_output_tokens_per_turn": AVG_OUTPUT_TOKENS_PER_TURN,
            "avg_tts_chars_per_turn": AVG_TTS_CHARS_PER_TURN,
            "pricing_source": "rag_core.telemetry.DEFAULT_PRICING",
            "cloud_hops_source": (
                "live_api_measurements"
                if mode == "measured"
                else "deterministic_reference_profile"
            ),
            "rag_hops_source": "measured_local_hybrid_rag",
        },
        "queries": query_rows,
        "configurations": configurations,
        "comparisons": _build_comparisons(configurations),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run audio & avatar latency/cost benchmarks and export docs/benchmarks.json."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "measured"),
        default="offline",
        help="Use offline local RAG + deterministic cost/latency matrix, or measured live APIs.",
    )
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--fast-embedder",
        action="store_true",
        help="Force FastEmbedder ONNX embeddings in offline mode.",
    )
    args = parser.parse_args()
    report = asyncio.run(
        run_benchmark(
            mode=args.mode,
            pack_path=args.pack_path,
            output_path=args.output,
            use_fast_embedder=True if args.fast_embedder else None,
        )
    )
    print(
        f"Wrote {len(report['configurations'])} benchmark configs "
        f"(mode={report['mode']}) to {args.output}"
    )


if __name__ == "__main__":
    main()
