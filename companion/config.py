"""Central settings (pydantic-settings).

Each feature owns one settings model with its own environment prefix, so a feature PR adds
fields to its own model only:

| Model                 | Prefix         | Example                              |
|-----------------------|----------------|--------------------------------------|
| ``Settings``          | ``COMPANION_`` | ``COMPANION_DATA_DIR=/data``         |
| ``HomeboxSettings``   | ``HOMEBOX_``   | ``HOMEBOX_URL=http://homebox:7745``  |
| ``LLMSettings``       | ``LLM_``       | ``LLM_MODEL=claude-opus-5-5``        |
| ``EmbeddingSettings`` | ``EMBEDDING_`` | ``EMBEDDING_MODEL=BAAI/bge-small...``|
| ``CalendarSettings``  | ``CALENDAR_``  | ``CALENDAR_TIMEZONE=America/Chicago``|
| ``SearchSettings``    | ``SEARCH_``    | ``SEARCH_MAX_RESULTS=5``             |
| ``LegacyRagSettings`` | ``LEGACY_``    | ``LEGACY_PARSER=docling``            |

There is no nested delimiter: every model reads its own flat variables. Values come from the
process environment first, then from ``.env`` in the working directory.

Tests build settings explicitly, e.g. ``Settings(data_dir=tmp_path)``, and never read ``.env``
(see ``tests/conftest.py``).
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = ".env"


def _config(prefix: str) -> SettingsConfigDict:
    return SettingsConfigDict(
        env_prefix=prefix, env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )


class HomeboxSettings(BaseSettings):
    """Connection to Homebox (the system of record). Used from #3 on."""

    model_config = _config("HOMEBOX_")

    url: str = "http://localhost:7745"
    #: Login of the dedicated companion user in Homebox; its login yields the API token.
    username: str = ""
    password: SecretStr = SecretStr("")


class LLMProvider(StrEnum):
    anthropic = "anthropic"
    openai_compat = "openai_compat"


class LLMSettings(BaseSettings):
    """The chat / extraction model behind the ``LLM`` protocol (implementations from #5).

    Until then the legacy pipeline uses its own OpenAI config (``LegacyRagSettings``).
    """

    model_config = _config("LLM_")

    provider: LLMProvider = LLMProvider.anthropic
    model: str = "claude-opus-5-5"
    #: Only for ``openai_compat`` (Ollama, vLLM, a hosted open-weight API).
    base_url: str | None = None
    #: Falls back to ``ANTHROPIC_API_KEY`` so the standard variable works as is.
    api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "ANTHROPIC_API_KEY")
    )


class EmbeddingSettings(BaseSettings):
    """Local CPU embeddings for per-item indexing (#4)."""

    model_config = _config("EMBEDDING_")

    model: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384


def _host_timezone() -> str:
    """The host's IANA zone from ``/etc/timezone`` (``Etc/UTC`` on the home server), else UTC."""
    try:
        name = Path("/etc/timezone").read_text(encoding="utf-8").strip()
        ZoneInfo(name)
    except (OSError, ValueError, ZoneInfoNotFoundError):
        return "UTC"
    return name or "UTC"


class CalendarSettings(BaseSettings):
    """ICS feed and signed defer links (#7). See ``docs/calendar.md``."""

    model_config = _config("CALENDAR_")

    #: IANA zone for "today" (deferral notes) and the feed's ``X-WR-TIMEZONE``. Defaults to
    #: the host's ``/etc/timezone`` (``Etc/UTC`` on the home server), else ``UTC``.
    timezone: str = Field(default_factory=_host_timezone)
    #: Secret token in the feed URL; empty disables the feed.
    feed_token: SecretStr = SecretStr("")
    #: HMAC key for defer links; empty disables the signed links (the LAN button still works).
    defer_secret: SecretStr = SecretStr("")
    #: Public origin the calendar links use, e.g. ``https://hb-cal.example.com`` (the tunnel
    #: hostname). Empty: the origin of the feed request.
    public_base_url: str = ""
    #: Origin for the "open item" link (``/item/{asset_id}``), which is LAN only. Empty:
    #: ``public_base_url``. Set it to the LAN/VPN address, e.g. ``http://172.16.60.150:8020``.
    item_base_url: str = ""
    #: Lifetime of a defer link. Links are re-signed on every feed fetch.
    defer_link_ttl_days: int = Field(default=30, ge=1, le=365)

    @field_validator("timezone")
    @classmethod
    def _valid_zone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ValueError, ZoneInfoNotFoundError) as e:
            raise ValueError(f"unknown time zone {v!r}") from e
        return v


class SearchSettings(BaseSettings):
    """Manual finder web search (#9)."""

    model_config = _config("SEARCH_")

    provider: str = "claude_web_search"
    max_results: int = 5


class LegacyRagSettings(BaseSettings):
    """Temporary: config of the RAGAnything/LightRAG pipeline until #4 replaces it."""

    model_config = _config("LEGACY_")

    openai_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("LEGACY_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LEGACY_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    )
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    #: ``docling`` or ``mineru``.
    parser: str = "docling"
    #: ``auto``, ``ocr`` or ``txt``.
    parse_method: str = "txt"
    #: LightRAG query mode used for retrieval.
    query_mode: str = "mix"


class Settings(BaseSettings):
    """Top-level settings. Feature settings are nested models with their own prefix."""

    model_config = _config("COMPANION_")

    #: Everything the companion writes: SQLite ledger, uploads, index files.
    data_dir: Path = Path("data")
    #: Largest accepted upload.
    max_upload_mb: int = 200
    #: Indexer/retriever implementation. Only ``legacy_raganything`` exists until #4.
    retrieval_backend: str = "legacy_raganything"

    homebox: HomeboxSettings = Field(default_factory=HomeboxSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    calendar: CalendarSettings = Field(default_factory=CalendarSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    legacy: LegacyRagSettings = Field(default_factory=LegacyRagSettings)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "companion.db"


def get_settings() -> Settings:
    """Read settings from the environment and ``.env``."""
    return Settings()
