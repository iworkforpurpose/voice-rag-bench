"""Typed configuration validated via pydantic-settings."""

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for voice RAG services."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    LIVEKIT_URL: str
    LIVEKIT_API_KEY: str
    LIVEKIT_API_SECRET: str
    DEEPGRAM_API_KEY: str
    GEMINI_API_KEY: str
    ELEVEN_API_KEY: str
    ELEVEN_VOICE_ID: str | None = None
    KNOWLEDGE_PACK_PATH: Path = Path("data/packs/pacific_crest_uni")
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    ELEVEN_TTS_MODEL: str = "eleven_v4_turbo"
    ELEVEN_TEXT_NORMALIZATION: Literal["auto", "off", "on"] = "on"
    RAG_MODE: Literal["pre_turn", "tool_call"] = "pre_turn"
    RETRIEVAL_FILLER_DELAY_MS: int = Field(default=300, gt=0)
    MAX_SESSION_SECONDS: int = Field(default=180, gt=0)
    USER_AWAY_TIMEOUT_SECONDS: float = Field(default=35.0, gt=0.0)
    AWAY_SHUTDOWN_GRACE_SECONDS: float = Field(default=15.0, gt=0.0)
    ENABLE_SEMANTIC_CACHE: bool = True
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD: float = Field(default=0.92, gt=0.0, le=1.0)
    SEMANTIC_CACHE_MAX_ENTRIES: int = Field(default=128, gt=0)
    SEMANTIC_CACHE_MAX_BYTES: int = Field(default=16 * 1024 * 1024, gt=0)
    SEMANTIC_CACHE_LOCAL_PATH: Path | None = None
    SEMANTIC_CACHE_REDIS_TIMEOUT_MS: int = Field(default=750, gt=0)
    SEMANTIC_CACHE_TTL_SECONDS: int = Field(default=604_800, gt=0)
    ENABLE_USAGE_STATS: bool = True
    UPSTASH_REDIS_REST_URL: str | None = None
    UPSTASH_REDIS_REST_TOKEN: str | None = None
    AGENT_NAME: str = "voice-rag-agent"

    @field_validator(
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "DEEPGRAM_API_KEY",
        "GEMINI_API_KEY",
        "ELEVEN_API_KEY",
        "EMBEDDING_MODEL",
        "GEMINI_MODEL",
        "ELEVEN_TTS_MODEL",
        "AGENT_NAME",
        mode="before",
    )
    @classmethod
    def _validate_non_empty_str(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configuration value must be a non-empty string.")
        return value.strip()

    @field_validator(
        "ELEVEN_VOICE_ID",
        mode="before",
    )
    @classmethod
    def _normalize_optional_str(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional configuration value must be a string or None.")
        stripped = value.strip()
        return stripped or None

    @field_validator(
        "UPSTASH_REDIS_REST_URL",
        "UPSTASH_REDIS_REST_TOKEN",
        mode="before",
    )
    @classmethod
    def _normalize_secret_env(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional configuration value must be a string or None.")
        stripped = value.strip()
        field_name = getattr(info, "field_name", "")
        if field_name and stripped.startswith(f"{field_name}="):
            stripped = stripped[len(field_name) + 1 :].strip()
        if (
            len(stripped) >= 2
            and stripped[0] == stripped[-1]
            and stripped[0] in ('"', "'")
        ):
            stripped = stripped[1:-1].strip()
        return stripped or None

    @field_validator("SEMANTIC_CACHE_LOCAL_PATH", mode="before")
    @classmethod
    def _validate_optional_path(cls, value: object) -> Path | None:
        if value is None:
            return None
        if isinstance(value, Path):
            raw = str(value).strip()
        elif isinstance(value, str):
            raw = value.strip()
        else:
            raise ValueError("SEMANTIC_CACHE_LOCAL_PATH must be a valid path or None.")
        return Path(raw) if raw else None

    @field_validator("RAG_MODE", "ELEVEN_TEXT_NORMALIZATION", mode="before")
    @classmethod
    def _normalize_lowercase_literal(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("KNOWLEDGE_PACK_PATH", mode="before")
    @classmethod
    def _validate_pack_path(cls, value: object) -> Path:
        if isinstance(value, Path):
            raw = str(value).strip()
        elif isinstance(value, str):
            raw = value.strip()
        else:
            raise ValueError("KNOWLEDGE_PACK_PATH must be a valid filesystem path.")
        if not raw:
            raise ValueError("KNOWLEDGE_PACK_PATH must not be empty.")
        return Path(raw)
