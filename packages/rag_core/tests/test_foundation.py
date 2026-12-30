"""Foundation tests for configuration validation and the synthetic knowledge pack."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from rag_core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[3]
PACK_DIR = REPO_ROOT / "data" / "packs" / "pacific_crest_uni"

EXPECTED_PACK_FILES = (
    "01_overview_campuses.md",
    "02_msc_data_science_ai.md",
    "03_bachelor_nursing_ahpra.md",
    "04_master_cybersecurity_it.md",
    "05_mba_global_business.md",
    "06_tuition_fees_2027_active.md",
    "07_tuition_fees_2026_archived.md",
    "08_scholarships_merit_2027.md",
    "09_indian_grading_conversion.md",
    "10_english_proficiency_2027.md",
    "11_application_deadlines_2027.md",
    "12_student_visa_500_guidance.md",
    "13_post_study_work_485_overview.md",
    "14_accommodation_living_costs.md",
    "15_part_time_work_internships.md",
    "16_faq_bilingual_glossary.md",
)

REQUIRED_ENV_VARS = {
    "LIVEKIT_URL": "wss://test.livekit.cloud",
    "LIVEKIT_API_KEY": "lk_test_key",
    "LIVEKIT_API_SECRET": "lk_test_secret",
    "DEEPGRAM_API_KEY": "dg_test_key",
    "GEMINI_API_KEY": "gemini_test_key",
    "ELEVEN_API_KEY": "eleven_test_key",
}

REQUIRED_FRONTMATTER_KEYS = {
    "doc_id",
    "title",
    "topic",
    "effective_year",
    "status",
    "source_url",
}

TABLE_SEPARATOR_RE = re.compile(r"^\|\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$")


def _clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    keys_to_clear = [
        *REQUIRED_ENV_VARS,
        "ELEVEN_VOICE_ID",
        "ELEVEN_TTS_MODEL",
        "ELEVEN_TEXT_NORMALIZATION",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL",
        "RETRIEVAL_FILLER_DELAY_MS",
        "KNOWLEDGE_PACK_PATH",
        "MAX_SESSION_SECONDS",
        "USER_AWAY_TIMEOUT_SECONDS",
        "AWAY_SHUTDOWN_GRACE_SECONDS",
        "ENABLE_SEMANTIC_CACHE",
        "SEMANTIC_CACHE_SIMILARITY_THRESHOLD",
        "SEMANTIC_CACHE_MAX_ENTRIES",
        "SEMANTIC_CACHE_MAX_BYTES",
        "SEMANTIC_CACHE_LOCAL_PATH",
        "SEMANTIC_CACHE_REDIS_TIMEOUT_MS",
        "SEMANTIC_CACHE_TTL_SECONDS",
        "ENABLE_USAGE_STATS",
        "UPSTASH_REDIS_REST_URL",
        "UPSTASH_REDIS_REST_TOKEN",
        "AGENT_NAME",
        "RAG_MODE",
    ]
    for key in keys_to_clear:
        monkeypatch.delenv(key, raising=False)


def _parse_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path.name} must start with YAML frontmatter"
    parts = text.split("\n---\n", 1)
    assert len(parts) == 2, f"{path.name} is missing closing YAML frontmatter delimiter"
    raw_yaml = parts[0].removeprefix("---\n")
    metadata = yaml.safe_load(raw_yaml)
    assert isinstance(metadata, dict), (
        f"{path.name} frontmatter must parse as a mapping"
    )
    return metadata, parts[1]


def _extract_tables(markdown_body: str) -> list[list[str]]:
    lines = markdown_body.splitlines()
    tables: list[list[str]] = []
    idx = 0
    while idx < len(lines) - 2:
        header = lines[idx].strip()
        separator = lines[idx + 1].strip()
        if (
            header.startswith("|")
            and header.endswith("|")
            and TABLE_SEPARATOR_RE.match(separator)
        ):
            table_lines = [header, separator]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx].strip())
                idx += 1
            if len(table_lines) >= 3:
                tables.append(table_lines)
        else:
            idx += 1
    return tables


def test_settings_loads_valid_env_with_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)

    settings = Settings(_env_file=None)

    assert settings.LIVEKIT_URL == "wss://test.livekit.cloud"
    assert settings.LIVEKIT_API_KEY == "lk_test_key"
    assert settings.LIVEKIT_API_SECRET == "lk_test_secret"
    assert settings.DEEPGRAM_API_KEY == "dg_test_key"
    assert settings.GEMINI_API_KEY == "gemini_test_key"
    assert settings.ELEVEN_API_KEY == "eleven_test_key"
    assert settings.ELEVEN_VOICE_ID is None
    assert settings.ELEVEN_TTS_MODEL == "eleven_v4_turbo"
    assert settings.ELEVEN_TEXT_NORMALIZATION == "on"
    assert settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert settings.RAG_MODE == "pre_turn"
    pack_path = settings.KNOWLEDGE_PACK_PATH
    assert pack_path == Path("data/packs/pacific_crest_uni")
    assert settings.MAX_SESSION_SECONDS == 180
    assert settings.USER_AWAY_TIMEOUT_SECONDS == 35.0
    assert settings.AWAY_SHUTDOWN_GRACE_SECONDS == 15.0
    assert settings.ENABLE_SEMANTIC_CACHE is True
    assert settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD == 0.92
    assert settings.SEMANTIC_CACHE_MAX_ENTRIES == 128
    assert settings.SEMANTIC_CACHE_MAX_BYTES == 16 * 1024 * 1024
    assert settings.SEMANTIC_CACHE_LOCAL_PATH is None
    assert settings.SEMANTIC_CACHE_REDIS_TIMEOUT_MS == 750
    assert settings.SEMANTIC_CACHE_TTL_SECONDS == 604_800
    assert settings.ENABLE_USAGE_STATS is True
    assert settings.UPSTASH_REDIS_REST_URL is None
    assert settings.UPSTASH_REDIS_REST_TOKEN is None
    assert settings.AGENT_NAME == "voice-rag-agent"
    assert not hasattr(settings, "TAVUS_API_KEY")
    assert not hasattr(settings, "TAVUS_REPLICA_ID")
    assert not hasattr(settings, "TAVUS_PERSONA_ID")
    assert not hasattr(settings, "MAX_AVATAR_SECONDS")


def test_settings_allows_optional_and_numeric_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("ELEVEN_VOICE_ID", "  voice_abc_123  ")
    monkeypatch.setenv("ELEVEN_TTS_MODEL", "eleven_flash_v2_5")
    monkeypatch.setenv("ELEVEN_TEXT_NORMALIZATION", " AUTO ")
    monkeypatch.setenv("MAX_SESSION_SECONDS", "240")
    monkeypatch.setenv("USER_AWAY_TIMEOUT_SECONDS", "45.5")
    monkeypatch.setenv("AWAY_SHUTDOWN_GRACE_SECONDS", "20.0")
    monkeypatch.setenv("ENABLE_SEMANTIC_CACHE", "false")
    monkeypatch.setenv("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", "0.95")
    monkeypatch.setenv("SEMANTIC_CACHE_MAX_ENTRIES", "64")
    monkeypatch.setenv("SEMANTIC_CACHE_MAX_BYTES", "1048576")
    monkeypatch.setenv("SEMANTIC_CACHE_LOCAL_PATH", "/tmp/scache.db")
    monkeypatch.setenv("SEMANTIC_CACHE_REDIS_TIMEOUT_MS", "300")
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "86400")
    monkeypatch.setenv("ENABLE_USAGE_STATS", "false")
    monkeypatch.setenv(
        "UPSTASH_REDIS_REST_URL", "  https://redis.example.upstash.io/  "
    )
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "  token_123  ")
    monkeypatch.setenv("AGENT_NAME", "custom-voice-agent")
    monkeypatch.setenv("KNOWLEDGE_PACK_PATH", "data/packs/custom_pack")
    monkeypatch.setenv("RAG_MODE", " tool_call ")

    settings = Settings(_env_file=None)

    assert settings.ELEVEN_VOICE_ID == "voice_abc_123"
    assert settings.ELEVEN_TTS_MODEL == "eleven_flash_v2_5"
    assert settings.ELEVEN_TEXT_NORMALIZATION == "auto"
    assert settings.MAX_SESSION_SECONDS == 240
    assert settings.USER_AWAY_TIMEOUT_SECONDS == 45.5
    assert settings.AWAY_SHUTDOWN_GRACE_SECONDS == 20.0
    assert settings.ENABLE_SEMANTIC_CACHE is False
    assert settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD == 0.95
    assert settings.SEMANTIC_CACHE_MAX_ENTRIES == 64
    assert settings.SEMANTIC_CACHE_MAX_BYTES == 1048576
    local_path = settings.SEMANTIC_CACHE_LOCAL_PATH
    assert local_path == Path("/tmp/scache.db")
    assert settings.SEMANTIC_CACHE_REDIS_TIMEOUT_MS == 300
    assert settings.SEMANTIC_CACHE_TTL_SECONDS == 86400
    assert settings.ENABLE_USAGE_STATS is False
    assert settings.UPSTASH_REDIS_REST_URL == "https://redis.example.upstash.io/"
    assert settings.UPSTASH_REDIS_REST_TOKEN == "token_123"
    assert settings.AGENT_NAME == "custom-voice-agent"

    # Quoted / KEY=VALUE secret strings are sanitized without corrupting valid values.
    monkeypatch.setenv(
        "UPSTASH_REDIS_REST_URL", 'UPSTASH_REDIS_REST_URL="https://quoted.upstash.io"'
    )
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "  'quoted_tok'  ")
    quoted_settings = Settings(_env_file=None)
    assert quoted_settings.UPSTASH_REDIS_REST_URL == "https://quoted.upstash.io"
    assert quoted_settings.UPSTASH_REDIS_REST_TOKEN == "quoted_tok"
    assert settings.RAG_MODE == "tool_call"
    pack_path = settings.KNOWLEDGE_PACK_PATH
    assert pack_path == Path("data/packs/custom_pack")

    monkeypatch.setenv("ELEVEN_VOICE_ID", "   ")
    blank_voice_settings = Settings(_env_file=None)
    assert blank_voice_settings.ELEVEN_VOICE_ID is None


@pytest.mark.parametrize("missing_key", list(REQUIRED_ENV_VARS))
def test_settings_fails_fast_when_required_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    missing_key: str,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        if key != missing_key:
            monkeypatch.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("blank_key", list(REQUIRED_ENV_VARS))
def test_settings_fails_fast_when_required_key_blank(
    monkeypatch: pytest.MonkeyPatch,
    blank_key: str,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, "   " if key == blank_key else value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_non_positive_session_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MAX_SESSION_SECONDS", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("MAX_SESSION_SECONDS", "180")
    monkeypatch.setenv("USER_AWAY_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("USER_AWAY_TIMEOUT_SECONDS", "35")
    monkeypatch.setenv("AWAY_SHUTDOWN_GRACE_SECONDS", "-1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_invalid_rag_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("RAG_MODE", "invalid_mode")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_invalid_text_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_settings_env(monkeypatch)
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("ELEVEN_TEXT_NORMALIZATION", "always")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_corpus_files_frontmatter_and_archive_status() -> None:
    assert PACK_DIR.is_dir(), f"Missing knowledge pack directory: {PACK_DIR}"
    actual_files = sorted(path.name for path in PACK_DIR.glob("*.md"))
    assert actual_files == list(EXPECTED_PACK_FILES)

    seen_doc_ids: set[str] = set()
    archived_files: list[str] = []

    for filename in EXPECTED_PACK_FILES:
        metadata, body = _parse_frontmatter(PACK_DIR / filename)
        missing_keys = REQUIRED_FRONTMATTER_KEYS - set(metadata)
        assert not missing_keys, f"{filename} missing frontmatter keys: {missing_keys}"

        doc_id = str(metadata["doc_id"]).strip()
        assert doc_id, f"{filename} has empty doc_id"
        assert doc_id not in seen_doc_ids, f"Duplicate doc_id found: {doc_id}"
        seen_doc_ids.add(doc_id)

        assert isinstance(metadata["title"], str) and metadata["title"].strip()
        assert isinstance(metadata["topic"], str) and metadata["topic"].strip()
        assert isinstance(metadata["effective_year"], int)

        status = metadata["status"]
        assert status in {"active", "archived"}, f"{filename} invalid status: {status}"
        if status == "archived":
            archived_files.append(filename)
            assert metadata["effective_year"] == 2026
        else:
            assert metadata["effective_year"] == 2027

        source_url = str(metadata["source_url"])
        assert source_url.startswith("https://pacificcrest.edu.au/")
        assert body.strip(), f"{filename} has empty Markdown body"

    assert len(seen_doc_ids) == 16
    assert archived_files == ["07_tuition_fees_2026_archived.md"]


@pytest.mark.parametrize(
    ("filename", "expected_markers"),
    [
        (
            "06_tuition_fees_2027_active.md",
            ["Annual Tuition (AUD)", "Total Tuition (AUD)", "INR", "OSHC"],
        ),
        (
            "08_scholarships_merit_2027.md",
            ["Minimum PCU Australian WAM Threshold", "Tuition Discount (%)"],
        ),
        (
            "09_indian_grading_conversion.md",
            ["Mumbai University", "VTU / Anna", "CBSE / ISC", "Tier-1", "Tier-2"],
        ),
        (
            "10_english_proficiency_2027.md",
            [
                "IELTS Academic",
                "PTE Academic",
                "TOEFL iBT",
                "Faculty of Health & Nursing",
            ],
        ),
        (
            "11_application_deadlines_2027.md",
            [
                "Offshore Application Cutoff",
                "CoE Deposit Deadline",
                "Tuition Refund Percentage",
            ],
        ),
        (
            "14_accommodation_living_costs.md",
            ["Melbourne CBD", "Geelong", "Weekly AUD"],
        ),
    ],
)
def test_required_markdown_tables_exist(
    filename: str,
    expected_markers: list[str],
) -> None:
    _, body = _parse_frontmatter(PACK_DIR / filename)
    tables = _extract_tables(body)
    assert tables, f"{filename} must contain at least one valid Markdown table"
    combined_tables = "\n".join("\n".join(table) for table in tables)
    for marker in expected_markers:
        assert marker in combined_tables, (
            f"{filename} table missing expected marker: {marker}"
        )
