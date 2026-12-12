# syntax=docker/dockerfile:1
# Homebox companion image: FastAPI app (uvicorn companion.web:app) on port 8000.
# Build from the repo root (see docs/deploy.md):
#   docker build -f docker/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t companion .
# torch comes from the CPU-only index (pyproject [tool.uv]), so there are no CUDA libraries.

FROM ghcr.io/astral-sh/uv:0.10.4 AS uv

# --- 1. venv in /opt/venv, built against the same Python as the runtime -----------------------
FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system \
    UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY companion/ companion/
# --reinstall-package: the uv cache mount would otherwise reuse a stale wheel of this project.
# torch's C++ headers and its own test suite are not needed at runtime (~150 MB).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --reinstall-package rag-equipment-manuals \
    && rm -rf /opt/venv/lib/python3.12/site-packages/torch/include \
              /opt/venv/lib/python3.12/site-packages/torch/test

# --- 2. Runtime -------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime
# libgl1 + libglib2.0-0: OpenCV (pulled in by the docling/mineru parsers) needs them at import.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# UID/GID 1000 so files on bind mounts belong to the host's first user.
RUN groupadd -g 1000 companion && useradd -u 1000 -g 1000 -m -d /home/companion companion \
    && mkdir -p /data && chown 1000:1000 /data
COPY --from=build /opt/venv /opt/venv
ARG GIT_SHA=
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    COMPANION_DATA_DIR=/data \
    # Parser models (docling layout/OCR weights) are downloaded once into the data volume.
    HF_HOME=/data/cache/huggingface \
    XDG_CACHE_HOME=/data/cache \
    COMPANION_GIT_SHA=$GIT_SHA
USER 1000:1000
WORKDIR /data
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "companion.web:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
