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
    """The chat / extraction model behind the ``LLM`` protocol.

    ``companion.llm.factory.build_llm`` picks the implementation from ``provider``.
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
    """Per-item manual indexing (#4): PDF parsing, chunking and local CPU embeddings.

    Embeddings run locally with ``fastembed`` (ONNX), so indexing needs no API key. Changing
    ``model``/``dim`` after manuals were indexed requires deleting the index (see
    ``docs/adr/0002-indexing.md``).
    """

    model_config = _config("EMBEDDING_")

    #: A ``fastembed`` model. bge-small-en-v1.5 is a ~67 MB quantized ONNX download.
    model: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    #: Where the model is downloaded once; default ``<data_dir>/cache/fastembed``.
    cache_dir: Path | None = None
    #: ONNX Runtime threads; ``None`` uses every core.
    threads: int | None = None
    batch_size: int = 16
    #: ``docling`` (layout, headings and tables) or ``pdf_text`` (plain page text, no models).
    parser: str = "docling"
    #: OCR for scanned manuals (docling only; downloads OCR models and is slow on CPU).
    ocr: bool = False
    #: Upper bound for one text chunk; a section longer than this is split.
    max_chunk_chars: int = 1500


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


class Settings(BaseSettings):
    """Top-level settings. Feature settings are nested models with their own prefix."""

    model_config = _config("COMPANION_")

    #: Everything the companion writes: SQLite ledger, uploads, index files.
    data_dir: Path = Path("data")
    #: Largest accepted upload.
    max_upload_mb: int = 200
    #: Indexer/retriever implementation: ``sqlite_vec`` (#4, chunks + vectors in ``db_path``).
    retrieval_backend: str = "sqlite_vec"

    homebox: HomeboxSettings = Field(default_factory=HomeboxSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    calendar: CalendarSettings = Field(default_factory=CalendarSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "companion.db"


def get_settings() -> Settings:
    """Read settings from the environment and ``.env``."""
    return Settings()
