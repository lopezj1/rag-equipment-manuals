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
| ``LabelSettings``     | ``LABELS_``    | ``LABELS_BASE_URL=http://nas:8020``  |
| ``LegacyRagSettings`` | ``LEGACY_``    | ``LEGACY_PARSER=docling``            |

There is no nested delimiter: every model reads its own flat variables. Values come from the
process environment first, then from ``.env`` in the working directory.

Tests build settings explicitly, e.g. ``Settings(data_dir=tmp_path)``, and never read ``.env``
(see ``tests/conftest.py``).
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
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


class CalendarSettings(BaseSettings):
    """ICS feed and signed defer links (#7)."""

    model_config = _config("CALENDAR_")

    timezone: str = "UTC"
    #: Secret token in the feed URL; empty disables the feed.
    feed_token: SecretStr = SecretStr("")
    #: HMAC key for defer links.
    defer_secret: SecretStr = SecretStr("")


class SearchSettings(BaseSettings):
    """Manual finder web search (#9)."""

    model_config = _config("SEARCH_")

    provider: str = "claude_web_search"
    max_results: int = 5


class LabelSettings(BaseSettings):
    """QR labels and item-page links (#8). See ``docs/remote-access.md``."""

    model_config = _config("LABELS_")

    #: Companion URL as a phone reaches it (LAN or VPN address), printed in every QR code as
    #: ``<base_url>/item/<asset id>``. Empty: the URL of the request that builds the sheet.
    base_url: str = ""
    #: Homebox URL as a browser reaches it, for "open in Homebox" links (``HOMEBOX_URL`` is the
    #: container-internal address). Empty hides those links.
    homebox_public_url: str = ""
    #: Label stock preselected on ``/labels``; one of ``companion.labels.stock.STOCKS``.
    default_stock: str = "avery-5160"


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
    labels: LabelSettings = Field(default_factory=LabelSettings)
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
