"""Typed configuration validated via pydantic-settings."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for voice and avatar RAG services."""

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
    TAVUS_API_KEY: str | None = None
    TAVUS_REPLICA_ID: str | None = None
    TAVUS_PERSONA_ID: str | None = None
    KNOWLEDGE_PACK_PATH: Path = Path("data/packs/pacific_crest_uni")
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    GEMINI_MODEL: str = "gemini-2.5-flash"
    ELEVEN_TTS_MODEL: str = "eleven_v4"
    RETRIEVAL_FILLER_DELAY_MS: int = Field(default=300, gt=0)
    MAX_SESSION_SECONDS: int = Field(default=180, gt=0)
    MAX_AVATAR_SECONDS: int = Field(default=90, gt=0)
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
        "TAVUS_API_KEY",
        "TAVUS_REPLICA_ID",
        "TAVUS_PERSONA_ID",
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
