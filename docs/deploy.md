# Deploying the companion next to Homebox

The repo only builds the image. The running stack lives on the home server in
`~/docker/homebox/` (not in git, like `~/docker/vikunja`):

| File | What |
|---|---|
| `docker-compose.yml` | `homebox` + `companion` services (below) |
| `.env` | secrets, from `.env.example` (never committed anywhere) |
| `.env.example` | commented template |
| `backup.sh`, `BACKUP.md` | weekly backup to the NAS (SQLite snapshots + volume tars, `--keep 4`) |
| `README.md` | first run, creating the companion's Homebox user, homepage tile |

## Image

`docker/Dockerfile` is a two-stage uv build on `python:3.12-slim-bookworm`:

- the venv is built with `uv sync --locked --no-dev`; torch comes from the PyTorch CPU index,
  so there are no CUDA libraries;
- the runtime runs as UID:GID 1000:1000, serves `uvicorn companion.web:app` on port 8000,
  and has a Docker `HEALTHCHECK` on `/health`;
- everything the app writes goes to `/data` (`COMPANION_DATA_DIR`), including the parser's
  model cache (`HF_HOME=/data/cache/huggingface`, about 0.5 GB after the first upload).

Size: about 2.1 GB, mostly torch (CPU, ~0.6 GB), OpenCV, polars, scipy, onnxruntime and
transformers, all pulled in by docling/mineru via RAGAnything. Per-item indexing (#4) may
shrink this when the legacy pipeline goes.

`.github/workflows/image.yml` builds it on pull requests that touch the image, smoke-tests
`/health`, and on `main` pushes `ghcr.io/lopezj1/rag-equipment-manuals:<sha>` and `:latest`.

Build locally:

```bash
docker build -f docker/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t companion .
docker run --rm -p 8020:8000 -v companion_dev:/data -e OPENAI_API_KEY companion
```

## Ports and access

| Service | Host port | Container port |
|---|---|---|
| Homebox | 3100 | 7745 |
| Companion | 8020 | 8000 |

8000, 8001, 8010 and 8080 are taken on this host. LAN only; remote access is via wg-easy.
The only exception is the opt-in `tunnel` profile below, which publishes just the calendar feed
and its signed defer links (`/calendar.ics`, `/calendar/defer`) so Google Calendar can fetch
them; see `docs/calendar.md`.

## Updating

Watchtower runs on this host and updates any container whose tag moves. Homebox is pinned to a
release tag; pin the companion by setting `COMPANION_TAG` to a commit sha in `.env` (left empty
it follows `latest`, so Watchtower deploys every push to `main`). To update: run `backup.sh`,
bump the tag, `docker compose pull && docker compose up -d`.

## Reference: `~/docker/homebox/docker-compose.yml`

```yaml
services:
  homebox:
    image: ghcr.io/sysadminsmedia/homebox:0.27.1
    environment:
      HBOX_MODE: production
      HBOX_LOG_LEVEL: info
      HBOX_LOG_FORMAT: text
      HBOX_WEB_MAX_UPLOAD_SIZE: "100"
      HBOX_OPTIONS_ALLOW_ANALYTICS: "false"
      HBOX_OPTIONS_ALLOW_REGISTRATION: ${HOMEBOX_ALLOW_REGISTRATION:-false}
      HBOX_OPTIONS_HOSTNAME: ${HOMEBOX_HOSTNAME:-}
      HBOX_AUTH_API_KEY_PEPPER: ${HOMEBOX_API_KEY_PEPPER:?set HOMEBOX_API_KEY_PEPPER in .env}
    volumes:
      - homebox_data:/data
    ports:
      - "3100:7745"
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "5"
    restart: unless-stopped

  companion:
    image: ghcr.io/lopezj1/rag-equipment-manuals:${COMPANION_TAG:-latest}
    user: "1000:1000"
    env_file: .env
    environment:
      HOMEBOX_URL: http://homebox:7745
      COMPANION_DATA_DIR: /data
    volumes:
      - companion_data:/data
    ports:
      - "8020:8000"
    depends_on:
      - homebox
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "5"
    restart: unless-stopped

  # Opt-in: docker compose --profile tunnel up -d. Path rules are set in the Cloudflare
  # dashboard: ^/calendar(\.ics|/defer)$ -> http://companion:8000, everything else 404.
  cloudflared:
    image: cloudflare/cloudflared:latest
    container_name: homebox-cloudflared
    profiles: ["tunnel"]
    command: tunnel --no-autoupdate run
    environment:
      TUNNEL_TOKEN: ${TUNNEL_TOKEN:-}
    depends_on:
      - companion
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "5"
    restart: unless-stopped

volumes:
  homebox_data:
  companion_data:
```

The local file carries more comments (update steps, first-run notes). `.env.example` there
has `TUNNEL_TOKEN` and the `CALENDAR_*` variables. Without `--profile tunnel` the
`cloudflared` service is not started.

## First run (summary)

1. `cp .env.example .env`; fill in `HOMEBOX_API_KEY_PEPPER` (`openssl rand -hex 32`),
   `OPENAI_API_KEY` (legacy pipeline) and `ANTHROPIC_API_KEY`; keep
   `HOMEBOX_ALLOW_REGISTRATION=true` for now.
2. `docker compose up -d`; both containers report `(healthy)`.
3. In Homebox (`:3100`) register your account, then the companion's account through a group
   invite link; put its login in `HOMEBOX_USERNAME` / `HOMEBOX_PASSWORD`.
4. Set `HOMEBOX_ALLOW_REGISTRATION=false`, `docker compose up -d`.

## Backups

`bash ~/docker/homebox/backup.sh`: consistent SQLite snapshots (online backup API, Homebox keeps
running; the companion is paused for a few seconds), tars of both volumes, config files and a
SHA-256 `MANIFEST.txt`, rsynced to the NAS (`backups/homebox`), verified there with
`sha256sum -c`, then older backups pruned to the newest 4. Restore steps are in `BACKUP.md`.
