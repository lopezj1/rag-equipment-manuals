# ADR 0001: App shape: FastAPI with server-rendered Jinja2 + HTMX

- **Status:** Proposed (approve in the #2 pull request review)
- **Date:** 2026-12-12
- **Issue:** #2 (part of epic #1)

## Context

The prototype was a single Streamlit script (`app.py`). The epic turns the repo into a
companion service for Homebox, and later features need things a Streamlit app cannot give:

- **Plain HTTP endpoints.** The ICS feed (#7) is fetched by Google Calendar; signed defer links
  (#7) are opened from a calendar event; QR labels (#8) open `/item/{asset_id}` on a phone.
  Each needs a stable URL that returns a specific response (an `.ics` file, a redirect, an
  HTML page). Streamlit serves one app page over a websocket and has no routing for this.
- **Phones.** QR scans and quick questions happen in the garage on a phone. Streamlit's layout,
  load time (a JS bundle plus a websocket session) and widgets are weak on small screens.
- **Execution model.** Streamlit re-runs the whole script on every interaction. That caused the
  re-processing bug: `st.file_uploader` kept the uploaded PDF, so every chat message re-ran
  `process_document_complete` on it. Event-driven request handlers do not have this failure mode.
- **Testability.** Logic inside a Streamlit script is hard to test; route handlers and services
  behind protocols are easy to test with fakes.
- **Host.** A 2-vCPU, 7.8 GB home server. One small Python process is preferred over a Python
  backend plus a Node frontend build.

## Decision

One FastAPI application (`companion.web.create_app`) that serves both the API and the UI:

- **Routing:** one `APIRouter` per feature in `companion/web/routes/<feature>.py` (chat, items,
  maintenance, calendar, finder, labels, health; plus documents for the temporary upload),
  all registered in the app factory. Feature PRs touch mostly their own router and package.
- **UI:** server-rendered Jinja2 templates (`companion/web/templates/`) with HTMX for partial
  updates (chat answers, upload status). `base.html` defines named blocks (`title`, `head`,
  `header`, `nav`, `main_class`, `content`, `footer`, `scripts`) that pages fill. HTMX is
  vendored under `/static`, so the UI works without internet access. No JS build step.
- **Services** (`IngestService`, `ChatService`, later the Homebox client) are built in the app
  factory and reach the routes through a dependency, with protocols (`HomeboxClient`,
  `Indexer`, `Retriever`, `LLM`) so tests and not-yet-built features use in-memory fakes.
- **Runtime:** `uvicorn companion.web:app`, one container, port 8000.

## Alternatives considered

| Option | Why not |
|---|---|
| Keep Streamlit, add a FastAPI sidecar for ICS/QR | Two servers and two processes to deploy; still weak on phones; the rerun model stays. |
| FastAPI + SPA (React/Svelte) | Needs a Node toolchain and a build stage; far more UI code than these few pages need. |
| Gradio / NiceGUI | Same single-page, websocket-session model as Streamlit; no clean custom routes. |

## Consequences

- Chat streaming (#5) uses Server-Sent Events from a FastAPI route; HTMX's SSE extension or a
  few lines of JS render it.
- Pages are plain HTML and work on any phone browser; interactivity is limited to what HTMX
  does well. A richer UI would need a new ADR.
- The Streamlit app is removed, so there is no second UI to maintain.
