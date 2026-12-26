"""Tests for eval/run_audio_bench.py offline pricing mode, normalization, and error honesty."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.retriever import HybridRetriever
    from rag_core.telemetry import estimate_cost_per_minute_usd
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "rag_core" / "src"))
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.retriever import HybridRetriever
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


def test_no_synthetic_latency_constants_remain() -> None:
    for legacy_attr in (
        "_OFFLINE_EOT_SAMPLES",
        "_OFFLINE_ASR_SAMPLES",
        "_OFFLINE_LLM_TTFT_SAMPLES",
        "_OFFLINE_TTS_TTFB_SAMPLES",
    ):
        assert not hasattr(bench, legacy_attr)


def test_run_benchmark_offline_pricing_only_and_exact_costs(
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
    assert parsed["schema_version"] == "2.0"
    assert parsed["mode"] == "offline_pricing_only"
    assert parsed["measured_latency"] is None
    assert parsed["measurement_boundary"]["live_api_measurements_included"] is False
    assert parsed["measurement_boundary"]["synthetic_fallbacks_used"] is False
    assert (
        parsed["measurement_boundary"]["orchestrator_latency_delta_measured"] is False
    )
    assert parsed["framework_parity"]["orchestrator_latency_delta_measured"] is False
    assert parsed["local_rag_smoke"]["sample_count"] == 15

    unit_econ = report["unit_economics"]
    assert unit_econ["kind"] == "published_vendor_pricing_math_only"
    configs = unit_econ["configurations"]
    assert len(configs) == 8

    for cfg in configs:
        assert cfg["measured_latency"] is None
        expected_cost = estimate_cost_per_minute_usd(
            provider_stack=cfg["provider_stack"],
            turns_per_minute=bench.TURNS_PER_MINUTE,
            avg_input_tokens_per_turn=bench.AVG_INPUT_TOKENS_PER_TURN,
            avg_output_tokens_per_turn=bench.AVG_OUTPUT_TOKENS_PER_TURN,
            avg_tts_chars_per_turn=bench.AVG_TTS_CHARS_PER_TURN,
        )
        assert cfg["cost_per_minute_usd"] == expected_cost
        assert cfg["monthly_1000_min_usd"] == round(expected_cost * 1000.0, 2)
        assert cfg["monthly_10000_min_usd"] == round(expected_cost * 10000.0, 2)
        assert cfg["cost_breakdown_per_minute_usd"]["total"] == expected_cost
        assert set(cfg["cost_breakdown_per_minute_usd"]) == {
            "stt",
            "llm",
            "tts",
            "runtime",
            "total",
        }


def test_load_benchmark_queries_has_6_en_5_hi_4_hinglish() -> None:
    queries = bench.load_benchmark_queries()
    assert len(queries) == 15
    counts = {
        lang: sum(1 for q in queries if q.language == lang)
        for lang in ("en", "hi", "hinglish")
    }
    assert counts == {"en": 6, "hi": 5, "hinglish": 4}
    joined = " ".join(q.query for q in queries)
    for term in bench.TARGET_DOMAIN_TERMS:
        assert bench.match_domain_term(joined, term), f"Missing target term {term}"


def test_unicode_wer_cer_devanagari_nfc_and_decimals() -> None:
    nfc = "अगर 8.2 CGPA है, तो 2,027 में क्या होगा?"
    nfd = unicodedata.normalize("NFD", nfc)
    assert bench.normalize_for_wer(nfc) == bench.normalize_for_wer(nfd)
    assert "8.2" in bench.normalize_for_wer(nfc)
    assert "2027" in bench.normalize_for_wer(nfc)
    assert bench.compute_wer(nfc, nfd) == 0.0
    assert bench.compute_cer(nfc, nfd) == 0.0

    # 1 substitution out of 4 words -> WER 0.25
    assert bench.compute_wer("What are 2027 fees?", "What are 2026 fees?") == 0.25


def test_parse_gemini_sse_stream_handles_tool_call_and_text() -> None:
    tool_lines = [
        b'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"search_knowledge_base","args":{"query":"2027 tuition"},"id":"c1"},"thoughtSignature":"sig123"}]}}]}\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":""}]},"finishReason":"STOP"}]}\n',
    ]
    parsed_tool = bench._parse_gemini_sse_stream(tool_lines, t0=0.0)
    assert parsed_tool["function_call"]["name"] == "search_knowledge_base"
    assert parsed_tool["model_parts"][0]["thoughtSignature"] == "sig123"
    assert parsed_tool["first_text_ms"] is None

    text_lines = [
        b'data: {"candidates":[{"content":{"parts":[{"text":"Annual tuition "}]}}]}\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":"is A$46,500."}]}}]}\n',
    ]
    parsed_text = bench._parse_gemini_sse_stream(text_lines, t0=0.0)
    assert parsed_text["function_call"] is None
    assert parsed_text["text"] == "Annual tuition is A$46,500."
    assert parsed_text["first_text_ms"] is not None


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


def test_ablation_b_and_c_surface_errors_without_fabricating_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Ablation B: simulate failure on eleven_v4 for first sample and verify null/error recorded.
    def fake_el_stream(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs["model_id"] == "eleven_v4" and "46,500" in kwargs["text"]:
            raise RuntimeError("HTTP 503: upstream error")
        return {
            "status": "ok",
            "error": None,
            "ttfb_ms": 140.0,
            "total_ms": 300.0,
            "audio_bytes_len": 4096,
            "audio": b"\x00" * 4096,
        }

    monkeypatch.setattr(bench, "_stream_elevenlabs_once", fake_el_stream)
    ab_b = bench.run_ablation_b(
        api_key="el-test",
        voice_id="voice-test",
        samples=bench.ABLATION_B_SPOKEN_ANSWERS[:2],
    )
    assert ab_b["models"]["eleven_flash_v2_5"]["error_count"] == 0
    assert ab_b["models"]["eleven_v4"]["error_count"] == 1
    assert ab_b["per_sample"][0]["eleven_v4"]["status"] == "error"
    assert ab_b["per_sample"][0]["eleven_v4"]["ttfb_ms"] is None

    # Ablation C: simulate Deepgram keyterm failure without scaling/copying without_keyterms latency.
    chunks = load_and_chunk_pack(bench.DEFAULT_PACK_PATH)
    retriever = HybridRetriever(chunks, embedder=bench._DeterministicHashEmbedder())
    test_queries = bench.load_benchmark_queries()[:2]
    fake_wav = bench._pcm16_to_wav(b"\x00" * 3200)

    monkeypatch.setattr(
        bench,
        "_get_or_synthesize_clip",
        lambda **kw: (tmp_path / f"{kw['item'].id}.wav", fake_wav, True),
    )

    def fake_dg(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("keyterms"):
            raise RuntimeError("HTTP 400: keyterm rejected")
        return {
            "status": "ok",
            "error": None,
            "latency_ms": 210.0,
            "transcript": "What are the 2027 annual and total tuition fees in AUD?",
            "confidence": 0.99,
        }

    monkeypatch.setattr(bench, "_transcribe_deepgram_once", fake_dg)
    ab_c = bench.run_ablation_c(
        queries=test_queries,
        retriever=retriever,
        el_api_key="el-test",
        dg_api_key="dg-test",
        voice_id="voice-test",
        cache_dir=tmp_path,
    )
    assert ab_c["variants"]["without_keyterms"]["success_count"] == 2
    assert ab_c["variants"]["with_keyterms"]["success_count"] == 0
    assert ab_c["variants"]["with_keyterms"]["error_count"] == 2
    assert ab_c["variants"]["with_keyterms"]["stt_latency_ms"]["p50"] is None
    assert ab_c["per_clip"][0]["with_keyterms"]["status"] == "error"
    assert ab_c["per_clip"][0]["with_keyterms"]["latency_ms"] is None


def test_summarize_ablation_a_computes_paired_comparison_when_errors_occur() -> None:
    per_query = [
        {
            "id": "q1",
            "language": "en",
            "category": "tuition",
            "pre_turn": {
                "status": "ok",
                "error": None,
                "rag_ms": 10.0,
                "llm_ttft_ms": 900.0,
                "llm_total_ms": 1100.0,
                "combined_ttft_ms": 910.0,
            },
            "tool_call": {
                "status": "ok",
                "error": None,
                "invoked_tool": True,
                "tool_decision_ms": 700.0,
                "rag_ms": 10.0,
                "answer_ttft_ms": 800.0,
                "answer_total_ms": 1000.0,
                "combined_ttft_ms": 1510.0,
            },
            "savings_ms": 600.0,
        },
        {
            "id": "q2",
            "language": "hi",
            "category": "tuition",
            "pre_turn": {
                "status": "ok",
                "error": None,
                "rag_ms": 10.0,
                "llm_ttft_ms": 4000.0,
                "llm_total_ms": 4200.0,
                "combined_ttft_ms": 4010.0,
            },
            "tool_call": {
                "status": "error",
                "error": "HTTP 429: GenerateRequestsPerDay",
                "invoked_tool": False,
                "tool_decision_ms": None,
                "rag_ms": None,
                "answer_ttft_ms": None,
                "answer_total_ms": None,
                "combined_ttft_ms": None,
            },
            "savings_ms": None,
        },
    ]
    summary = bench.summarize_ablation_a(
        per_query=per_query,
        model="gemini-3.5-flash-lite",
        language_breakdown={"en": 1, "hi": 1, "hinglish": 0},
    )
    assert summary["pre_turn"]["success_count"] == 2
    assert summary["tool_call"]["success_count"] == 1
    assert summary["tool_call"]["error_count"] == 1
    assert summary["paired_comparison"]["paired_count"] == 1
    assert summary["paired_comparison"]["pre_turn_combined_ttft_ms"]["p50"] == 910.0
    assert summary["paired_comparison"]["tool_call_combined_ttft_ms"]["p50"] == 1510.0
    assert (
        summary["paired_comparison"]["savings_tool_call_minus_pre_turn"]["p50_ms"]
        == 600.0
    )


def test_stream_gemini_once_fails_fast_on_daily_rpd_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class _FakeResp:
        status = 429

        def read(self) -> bytes:
            return b'{"error":{"code":429,"details":[{"violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}'

    class _FakeClient:
        def open_stream(self, *_args: Any, **_kwargs: Any) -> tuple[float, _FakeResp]:
            nonlocal calls
            calls += 1
            return 0.0, _FakeResp()

        def reset(self) -> None:
            return None

    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        bench._stream_gemini_once(
            _FakeClient(),  # type: ignore[arg-type]
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            payload={},
            max_retries=3,
        )
    assert calls == 1


def test_agent_domain_keyterms_and_selective_ablation_merge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for term in (
        "CGPA",
        "CRICOS",
        "Subclass 485",
        "OSHC",
        "PCU",
        "WAM",
        "AUD",
        "IELTS",
        "PTE",
        "CoE",
    ):
        assert term in bench.AGENT_DOMAIN_KEYTERMS

    assert bench._parse_ablations_arg("b,c") == ("b", "c")
    with pytest.raises(ValueError, match="Invalid ablation selector"):
        bench._parse_ablations_arg("x")

    existing = {
        "measured_latency": {
            "ablation_a_pre_turn_vs_tool_call": {
                "preserved_sentinel": True,
                "sample_count": 15,
            }
        }
    }
    existing_path = tmp_path / "existing.json"
    existing_path.write_text(json.dumps(existing), encoding="utf-8")

    monkeypatch.setattr(bench, "_load_dotenv_if_present", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ELEVEN_API_KEY", "el-test")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test")

    monkeypatch.setattr(
        bench,
        "run_ablation_b",
        lambda **_kw: {
            "models": {s["model_id"]: {} for s in bench.ELEVENLABS_MODEL_SPECS}
        },
    )
    monkeypatch.setattr(
        bench,
        "run_ablation_c",
        lambda **_kw: {
            "stt_smart_format": True,
            "domain_keyterms": list(bench.AGENT_DOMAIN_KEYTERMS),
        },
    )

    out_path = tmp_path / "merged.json"
    report = asyncio.run(
        bench.run_benchmark(
            mode="measured",
            output_path=out_path,
            use_fast_embedder=False,
            ablations=("b", "c"),
            merge_existing=existing_path,
        )
    )
    assert report["measured_latency"]["ablation_a_pre_turn_vs_tool_call"] == {
        "preserved_sentinel": True,
        "sample_count": 15,
    }
    assert set(
        report["measured_latency"]["ablation_b_elevenlabs_tts_ttfb"]["models"]
    ) == {
        "eleven_flash_v2_5",
        "eleven_turbo_v2_5",
        "eleven_v4_turbo",
        "eleven_v4",
    }
    assert (
        report["measured_latency"]["ablation_c_stt_accuracy_and_rag"][
            "stt_smart_format"
        ]
        is True
    )
