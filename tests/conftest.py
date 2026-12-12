from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from companion.config import Settings
from companion.retrieval.base import Chunk
from companion.web import create_app
from tests.fakes import FakeHomebox, FakeIndexer, FakeLLM, FakeRetriever

PDF = b"%PDF-1.4\n% tractor manual\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """Never read the developer's .env or real API keys in tests."""
    monkeypatch.chdir(tmp_path)
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_API_KEY", "HOMEBOX_URL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def indexer() -> FakeIndexer:
    return FakeIndexer()


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever(
        chunks=[
            Chunk(
                text="Use SAE 10W-30 engine oil. Capacity 2.5 quarts.",
                item_id="item-tractor",
                attachment_id="att-tractor",
                page=42,
            ),
            Chunk(
                text="Clean the mower deck after each use.",
                item_id="item-mower",
                attachment_id="att-mower",
                page=7,
            ),
        ]
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM(reply="Use SAE 10W-30, 2.5 quarts.")


@pytest.fixture
def homebox() -> FakeHomebox:
    return FakeHomebox()


@pytest.fixture
def client(settings, indexer, retriever, llm, homebox):
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm, homebox=homebox)
    with TestClient(app) as c:
        yield c
