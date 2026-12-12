"""Real models: docling parsing and fastembed embeddings. Excluded by default.

Run with ``uv run pytest -m slow``. Models are downloaded once into ``data/cache`` of the
checkout (ignored by git): docling's layout and table models (~0.4 GB, via ``HF_HOME``) and
bge-small-en-v1.5 (~67 MB).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from companion.config import EmbeddingSettings
from companion.ingest.chunking import chunk_elements
from companion.ingest.embed import FastEmbedder
from companion.ingest.parse import DoclingParser
from eval.benchmark import parse_args, run
from eval.fixture import write_fixture_manuals

pytestmark = pytest.mark.slow

CACHE = Path(__file__).parent.parent / "data" / "cache"


@pytest.fixture(autouse=True)
def _model_cache(monkeypatch):
    monkeypatch.setenv("HF_HOME", os.environ.get("HF_HOME", str(CACHE / "huggingface")))


@pytest.fixture
def embedder() -> FastEmbedder:
    return FastEmbedder(EmbeddingSettings(), cache_dir=CACHE / "fastembed")


def test_docling_keeps_pages_headings_and_tables(tmp_path):
    pdf = write_fixture_manuals(tmp_path)["tractor-x100.pdf"]
    elements = DoclingParser().parse(pdf)
    headings = {e.text: e.page for e in elements if e.kind == "heading"}
    assert headings.get("Engine oil") == 2 and headings.get("Torque values") == 3
    [table] = [e for e in elements if e.kind == "table"]
    assert table.page == 3
    assert "| Rear wheel lug nut" in table.text and "110 ft-lb" in table.text

    chunks = chunk_elements(elements)
    oil = next(c for c in chunks if "3.2 quarts" in c.text)
    assert oil.page == 2 and oil.section.endswith("Engine oil")
    torque = next(c for c in chunks if c.kind == "table")
    assert torque.section.endswith("Torque values")


def test_fastembed_runs_on_this_cpu(embedder):
    [doc] = embedder.embed_documents(["Engine oil capacity is 3.2 quarts."])
    query = embedder.embed_query("how much engine oil")
    other = embedder.embed_query("blade sharpening interval")
    assert len(doc) == 384
    dot = sum(a * b for a, b in zip(doc, query, strict=True))
    assert dot > sum(a * b for a, b in zip(doc, other, strict=True))


@pytest.mark.parametrize("parser", ["pdf_text", "docling"])
async def test_fixture_benchmark_with_real_models(tmp_path, embedder, parser):
    args = parse_args(["--fixture", "--parser", parser, "--workdir", str(tmp_path), "--k", "3"])
    report = await run(args, embedder=embedder)
    [summary] = report["summary"]
    assert summary["error"] is None
    assert summary["hit@3"] == 1.0
