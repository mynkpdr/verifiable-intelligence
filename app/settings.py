from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Verifiable Intelligence"
    app_env: str = "local"
    app_version: str = "1.0.0"
    app_allowed_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gpt-5.4-mini", "gpt-5.4", "gpt-5.5", "gpt-5.2", "gpt-4.1"]
    )
    app_default_model: str = "gpt-5.4-mini"

    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "OPENAI_KEY"),
    )
    openai_base_url: str | None = None

    google_application_credentials: Path | None = None
    bigquery_project_id: str | None = None
    bigquery_location: str = "US"
    bigquery_allowlist_file: Path = ROOT / "config" / "allowlist.json"
    bigquery_max_rows: int = Field(default=500, ge=1, le=5_000)
    bigquery_max_bytes_billed: int = Field(default=1_000_000_000, ge=1)
    bigquery_job_timeout_ms: int = Field(default=60_000, ge=1_000)
    query_timeout_seconds: int = Field(default=75, ge=5)

    schema_cache_ttl_seconds: int = Field(default=900, ge=0)
    result_cache_ttl_seconds: int = Field(default=900, ge=0)
    result_cache_max_entries: int = Field(default=128, ge=1)

    verification_agent_command: str = "codex"
    verification_agent_model: str | None = None
    verification_agent_reasoning_effort: str = "low"
    verification_agent_timeout_seconds: int = Field(default=180, ge=15)
    verification_python_timeout_seconds: int = Field(default=8, ge=1)
    verification_controlled_uses_cli: bool = False

    app_sample_questions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "Which product categories generated the most completed-sales revenue?",
            "What are the top 10 brands by completed-sales revenue?",
            "Compare completed-sales revenue and item count by department.",
            "Which order statuses have the most items and revenue?",
        ]
    )

    @field_validator("app_allowed_models", "app_sample_questions", mode="before")
    @classmethod
    def split_csv_or_pipe(cls, value: object) -> list[str]:
        if isinstance(value, str):
            separator = "|" if "|" in value else ","
            return [item.strip() for item in value.split(separator) if item.strip()]
        return value  # type: ignore[return-value]

    @field_validator("bigquery_allowlist_file", "google_application_credentials", mode="before")
    @classmethod
    def resolve_path(cls, value: object) -> Path | None:
        if value in (None, ""):
            return None
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else ROOT / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
