# Homebox companion (rag-equipment-manuals)

A companion service for [Homebox](https://github.com/sysadminsmedia/homebox). Homebox stays the
system of record for equipment, locations, attachments and maintenance entries. The companion
adds what Homebox lacks:

- chat over the equipment manuals, with citations
- maintenance schedule extraction from manuals (written back to Homebox)
- an ICS calendar feed with defer links
- QR item pages for phones
- finding manuals on the web

Roadmap and status: epic [#1](https://github.com/lopezj1/rag-equipment-manuals/issues/1).
This foundation (#2) has the app skeleton, upload + chat through the legacy RAGAnything
pipeline, and the interfaces later features build on.

## Architecture

One FastAPI app (`companion.web:app`) serves a JSON/HTTP API and server-rendered Jinja2 + HTMX
pages. See [ADR 0001](docs/adr/0001-architecture.md).

```
companion/
  config.py        settings (pydantic-settings), one model per feature
  homebox/         Item/Attachment/MaintenanceEntry models, HomeboxClient protocol (#3)
  ingest/          Indexer protocol, IngestService + SQLite ledger (index each file once)
  retrieval/       Retriever protocol, Chunk; legacy_raganything.py (temporary)
  llm/             LLM protocol (complete / stream / structured)
  chat/            ChatService: retrieve, then answer
  maintenance/ calendar/ finder/ labels/     later features
  web/             app factory, routes/<feature>.py (one APIRouter each), templates/, static/
tests/
  fakes.py         FakeHomebox, FakeIndexer, FakeRetriever, FakeLLM
```

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. torch is taken CPU-only.

```bash
uv sync                       # app + dev tools
cp .env.example .env          # set OPENAI_API_KEY for the legacy pipeline
uv run uvicorn companion.web:app --reload --port 8000
# open http://localhost:8000, upload a PDF manual, ask a question
```

The first upload downloads the parser's models (about 0.5 GB) into the Hugging Face cache.

Checks (the same as CI):

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Tests use the in-memory fakes in `tests/fakes.py`; they make no network or API calls.

## Configuration

Environment variables or `.env`, one prefix per feature (`COMPANION_`, `HOMEBOX_`, `LLM_`,
`EMBEDDING_`, `CALENDAR_`, `SEARCH_`, `LEGACY_`). See [`.env.example`](.env.example) and
[`companion/config.py`](companion/config.py).

## Deployment

A Docker image is built from [`docker/Dockerfile`](docker/Dockerfile) and published to
`ghcr.io/lopezj1/rag-equipment-manuals` on every push to `main`. It runs next to Homebox from
a compose stack on the home server: see [docs/deploy.md](docs/deploy.md).

## Docs

- [ADR 0001: app shape](docs/adr/0001-architecture.md)
- [Deployment](docs/deploy.md)
- [Epic #1 execution plan](docs/plans/epic-1-plan.md)
