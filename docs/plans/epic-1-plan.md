# Epic #1 execution plan: Homebox companion

One feature issue = one worktree = one branch = one PR (`Closes #N`, `Part of #1`).
Subagents run with `isolation: "worktree"`, branch off the latest `main`, run
`ruff check`, `ruff format --check` and `pytest` before pushing, open the PR, and never merge.
Each PR gets a `/code-review` pass before the user merges it.

## Waves

| Wave | Issues (parallel within a wave) | Starts when | Agents |
|---|---|---|---|
| 0 | #2 Foundation | now | 1 |
| 1 | #3 Homebox integration, #4 Per-item indexing | #2 merged | 2 |
| 2 | #5 Chat, #6 Maintenance extraction, #7 ICS + defer, #9 Manual finder | #7, #9: #3 merged. #5, #6: #3 and #4 merged | 4 |
| 3 | #8 QR deep links | #5 (item page) and #7 (defer) merged | 1 |

Why #2 goes alone: it moves every file. Anything run beside it conflicts with all of it.
It also lays down the seams that make waves 1-3 parallel-safe (below).

## Wave 0: #2 Foundation (also sets contracts for later waves)

Beyond the issue's checklist, the foundation PR adds:

- **Per-feature modules**, so later PRs touch mostly their own files:
  `companion/{config,homebox,ingest,retrieval,chat,maintenance,calendar,finder,labels}/`, plus
  `companion/web/routes/<feature>.py`, each an `APIRouter` already registered in the app factory
  (empty stub routers).
- **Settings split per feature**: nested `pydantic-settings` models (`HomeboxSettings`,
  `LLMSettings`, `CalendarSettings`, `SearchSettings`) with env prefixes, so features add fields
  in their own model.
- **Interfaces as Protocols**: `HomeboxClient`, `Retriever` (with `item_id` filter, returns chunks
  with `page`), `Indexer`. Plus an in-memory `FakeHomebox` and `FakeRetriever` in
  `tests/fakes.py`. Wave 2 agents code and test against these before #3 and #4 are real.
- **ADR 0001 (app shape)**. Recommended: FastAPI with server-rendered Jinja + HTMX pages. The ICS
  feed, signed defer links and QR item pages are all HTTP endpoints, and Streamlit is weak on phones.
- Re-processing bug fixed with content-hash idempotency, covered by a test.
- `torch`, `test_cuda.py` and `benchmark_device.py` removed. This host has no GPU, so no `gpu` extra.
- CI (`.github/workflows/ci.yml`), copied from lure-generator: `uv sync --locked`, ruff, ruff format, pytest.

### Docker: deployment lives in `~/docker/homebox`

- Repo keeps only `docker/Dockerfile` (uv, non-root) and CI `image.yml` that publishes
  `ghcr.io/lopezj1/rag-equipment-manuals:<sha>` (lure-generator pattern).
- `~/docker/homebox/` (new, like `~/docker/vikunja`): `docker-compose.yml`, `.env`, `.env.example`,
  `backup.sh`, `BACKUP.md`. Created by the #2 agent as a local step, not in the PR; it is
  reported in the PR body.
- Services: `homebox` (`ghcr.io/sysadminsmedia/homebox:<pinned>`; Watchtower auto-updates
  `latest`) and `companion` (pinned image tag, `user: "1000:1000"`). Both `restart: unless-stopped`,
  named volumes `homebox_data`/`companion_data`, json-file logging 10m x 5 (remark42 style).
- Host ports: Homebox `3100:7745`, companion `8020:8000` (8000/8001/8010/8080 taken). LAN only.
- `backup.sh` cloned from vikunja: tar both volumes (SQLite `.backup` first), MANIFEST sha256,
  rsync to NAS, `--keep 4`, crontab. Reuses `~/.ssh/vikunja_backup_ed25519`.
- Homepage tile snippet documented, not applied.

## Wave 1 (2 agents)

- **#3 Homebox**. The spike goes first, inside the same PR: run a Homebox container, record the
  API in `docs/homebox-api.md`, and record fixtures with `respx`. Then the client, SQLite cache,
  sync job and attachment filtering. CI runs Homebox as a service container for integration tests.
  The spike answers (native recurrence? ICS? QR URL format?) are posted as a comment on #1;
  wave 2 agents read them.
- **#4 Indexing**. Recommended default for the ADR: plain chunk embeddings in **sqlite-vec** with
  metadata filters. LightRAG cannot filter by `item_id` cleanly, and it makes many LLM calls per
  manual on a CPU-only host. The agent builds the benchmark harness and eval set. The **user
  supplies 3-5 real manuals** for the benchmark. Docling keeps page numbers and tables. Embeddings run locally on CPU
  (`fastembed`, ONNX, e.g. bge-small), so indexing needs no API key. Chat/extraction go through an `LLM` Protocol (from #2) with two implementations:
  `AnthropicLLM` (native `anthropic` SDK; first and default) and `OpenAICompatLLM` (later, for hosted
  open-weight models or Ollama). No OpenAI-compatible shim in front of Claude.

Overlap risk: both touch `pyproject.toml`/`uv.lock` and `config`. Merge #3 first; #4 rebases and
re-runs `uv lock`.

## Wave 2 (4 agents)

- **#7 ICS + defer**. Needs only #3. `icalendar`; HMAC-signed defer URLs.
  **Hosting caveat:** Google Calendar fetches the feed from Google's servers, so a LAN-only URL
  will not work. Expose *only* `/calendar.ics` and `/defer/*` through a Cloudflare Tunnel
  (the `cloudflared` sidecar pattern from `~/docker/remark42`), with a path-restricted ingress
  rule and the token in the URL. The tunnel goes in a compose profile, so it is opt-in.
- **#9 Manual finder**. Needs #3. Search provider Protocol, first implementation is Claude's server-side `web_search` tool (no extra API key), Brave/Tavily optional later,
  robots.txt check, upload to Homebox; the sync from #3 then indexes it.
- **#5 Chat**. Needs #3 and #4. Item resolution, scoped retrieval with fallback, page citations
  (`/manuals/{attachment_id}.pdf#page=N`), streaming over SSE, mobile layout. Owns
  `/item/{asset_id}`. The MCP server option is split into a follow-up issue.
- **#6 Maintenance extraction**. Needs #3 and #4. Structured LLM output, review screen, writes to
  Homebox. Builds recurrence only if the #3 spike says Homebox lacks it.

Overlap risks:
- #5 and #8 both want the item page. #5 owns the route and template, with named blocks;
  #8 only fills blocks.
- #6 and #7 both touch maintenance entries. Shared helpers live in `companion/homebox/maintenance.py`
  from #3.

## Wave 3 (1 agent)

- **#8 QR**. ADR on the QR target. Recommended: companion labels to `/item/{asset_id}`, because
  Homebox labels only open Homebox. Label sheet PDF (`reportlab` + `qrcode`), the item landing
  page blocks, and the defer button (reuses #7). Remote access docs use **wg-easy, already running
  on this host**, rather than adding Tailscale. Phone scan testing is a manual checklist for the user.

## User checkpoints (the agents cannot do these)

1. Approve ADR 0001 (app shape) in the #2 PR.
2. Provide 3-5 real manuals for the #4 benchmark; choose where the LLM runs (see LLM hosting); approve ADR 0002.
3. Create a dedicated Homebox user for the companion (its login yields the API token).
4. Wave 2: a Cloudflare tunnel token if the ICS feed should reach Google (#7).
5. Print a label and scan it with iOS and Android (#8).

## Orchestration mechanics

- Main session = coordinator. It spawns each wave's agents in one message (background), then
  reviews and relays PR links. It does not write feature code.
- Agent prompt template: issue number + body, this plan, the contracts from #2, the branch name
  `feat/<n>-<slug>`, the "do not touch" list (other features' modules), and the definition of done
  (checklist ticked in the PR body, CI green, unchecked items explained).
- After each merge, the coordinator tells the still-running agents in that wave to rebase on main.
- Optional: to start wave 2 before wave 1 merges, stack its PRs on the #3/#4 branches with `gh stack`.

## LLM hosting

This host is a 2-vCPU i5-3470 (AVX, no AVX2), 7.8 GB RAM (~4.8 GB free), 11 GB disk free.
- Fine here: docling parsing (slow, one-off per manual; verify early in #2) and small CPU embeddings.
- Not viable here: a useful generation model (8B Q4 needs ~5 GB RAM and would run ~1 tok/s).
- Open-weight models in the 8B-14B class are good enough for RAG answers over retrieved pages and
  for schema-constrained maintenance extraction. They need a machine with a GPU or more RAM
  running Ollama, or a hosted open-weight API.

### Phase 1: Claude API (hosted)

- Model `claude-opus-5-5` by default, in settings (`LLM_MODEL`). Effort: `low` for chat, `high` for extraction.
  Enable server-side refusal fallbacks (`fallbacks: "default"`).
- #5 chat: stream; send retrieved chunks as document blocks with citations on, then map each citation
  back to its chunk's `attachment_id` + `page`. Cache the stable system prompt + item facts.
- #6 extraction: structured outputs (`client.messages.parse` with a Pydantic schema). Citations and
  structured outputs cannot be combined, so the page comes from the schema field.
- Auth: in `~/docker/homebox/.env` as `ANTHROPIC_API_KEY`. For local dev, `ant auth login`.
- Tests use a fake `LLM`; no API calls in CI.
- Phase 2: point `OpenAICompatLLM` at a hosted open-weight model and compare it to Claude on the
  #4 eval set before switching.
