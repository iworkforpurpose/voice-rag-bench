"""Tests for eval/run_audio_bench.py offline matrix, percentiles, and pricing."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from rag_core.telemetry import estimate_cost_per_minute_usd
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "rag_core" / "src"))
    from rag_core.telemetry import estimate_cost_per_minute_usd


def _load_bench_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_audio_bench", REPO_ROOT / "eval" / "run_audio_bench.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_audio_bench"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


def test_run_benchmark_offline_generates_16_configs_and_exact_costs(
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "benchmarks.json"
    report = asyncio.run(
        bench.run_benchmark(
            mode="offline",
            output_path=out_file,
        )
    )

    assert out_file.is_file()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "1.0"
    assert parsed["mode"] == "offline"
    assert len(parsed["queries"]) == 5
    assert len(parsed["configurations"]) == 16

    for cfg in report["configurations"]:
        p50 = cfg["latency_p50_ms"]
        p95 = cfg["latency_p95_ms"]
        for hop in (
            "eot_ms",
            "asr_ms",
            "rag_ms",
            "llm_ttft_ms",
            "tts_ttfb_ms",
            "avatar_sync_ms",
            "e2e_ms",
        ):
            assert hop in p50
            assert hop in p95
            assert p95[hop] >= p50[hop] >= 0.0

        assert p50["e2e_ms"] > 0.0
        assert p95["e2e_ms"] >= p50["e2e_ms"]
        sum_p95_hops = round(
            sum(
                p95[h]
                for h in (
                    "eot_ms",
                    "asr_ms",
                    "rag_ms",
                    "llm_ttft_ms",
                    "tts_ttfb_ms",
                    "avatar_sync_ms",
                )
            ),
            3,
        )
        assert p95["e2e_ms"] <= sum_p95_hops + 0.01

        expected_cost = estimate_cost_per_minute_usd(
            provider_stack=cfg["provider_stack"],
            turns_per_minute=bench.TURNS_PER_MINUTE,
            avg_input_tokens_per_turn=bench.AVG_INPUT_TOKENS_PER_TURN,
            avg_output_tokens_per_turn=bench.AVG_OUTPUT_TOKENS_PER_TURN,
            avg_tts_chars_per_turn=bench.AVG_TTS_CHARS_PER_TURN,
        )
        assert cfg["cost_per_minute_usd"] == expected_cost
        assert cfg["cost_breakdown_per_minute_usd"]["total"] == expected_cost
        if cfg["mode"] == "voice_only":
            assert cfg["cost_breakdown_per_minute_usd"]["avatar"] == 0.0
            assert p50["avatar_sync_ms"] == 0.0
        else:
            assert cfg["cost_breakdown_per_minute_usd"]["avatar"] == pytest.approx(0.35)
            assert p50["avatar_sync_ms"] > 0.0

    assert set(report["comparisons"]) == {
        "by_orchestration",
        "by_asr",
        "by_tts",
        "by_mode",
    }


def test_run_benchmark_measured_fails_cleanly_without_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for key in ("DEEPGRAM_API_KEY", "GEMINI_API_KEY", "ELEVEN_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(bench, "_load_dotenv_if_present", lambda: None)

    with pytest.raises(RuntimeError, match="DEEPGRAM_API_KEY"):
        asyncio.run(
            bench.run_benchmark(
                mode="measured",
                output_path=tmp_path / "measured.json",
                use_fast_embedder=False,
            )
        )
