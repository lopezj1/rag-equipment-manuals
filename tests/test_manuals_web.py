"""The real backend wired into the app: upload -> index -> chat cites -> PDF served."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from companion.ingest import local_attachment_id, sha256_hex
from companion.ingest.indexer import manuals_dir
from companion.llm.factory import UnavailableLLM
from companion.web import create_app
from companion.web.factory import _build_backend
from companion.web.routes.manuals import manual_url
from eval.fixture import write_fixture_manuals
from tests.fakes import FakeLLM
from tests.indexing_helpers import HashEmbedder


@pytest.fixture
def pdf(tmp_path) -> bytes:
    return write_fixture_manuals(tmp_path / "pdfs")["tractor-x100.pdf"].read_bytes()


@pytest.fixture
def app_client(settings, monkeypatch):
    """The production backend with offline parser/embedder."""
    monkeypatch.setattr("companion.ingest.embed.FastEmbedder", _HashFastEmbedder)
    settings.embedding.parser = "pdf_text"
    settings.embedding.dim = 64
    llm = FakeLLM(reply="3.2 quarts.")
    with TestClient(create_app(settings, llm=llm)) as c:
        c.llm = llm
        yield c


class _HashFastEmbedder(HashEmbedder):
    def __init__(self, settings, cache_dir):
        super().__init__(dim=settings.dim)


def test_upload_index_chat_and_pdf(app_client, settings, pdf):
    r = app_client.post("/documents", files={"file": ("x100.pdf", pdf, "application/pdf")})
    assert "indexing started" in r.text
    assert "indexed" in app_client.get("/documents").text

    attachment_id = local_attachment_id(sha256_hex(pdf))
    stored = manuals_dir(settings) / f"{attachment_id}.pdf"
    assert stored.read_bytes() == pdf

    r = app_client.post("/chat", data={"question": "What is the engine oil capacity?"})
    assert "3.2 quarts." in r.text and "page 2" in r.text
    _, messages = app_client.llm.calls[0]
    assert f'source="{attachment_id}, page 2"' in messages[-1].content

    r = app_client.get(manual_url(attachment_id, 2).split("#")[0])
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    assert r.content == pdf


@pytest.mark.parametrize("path", ["/manuals/nope.pdf", "/manuals/..%2Fcompanion.db.pdf"])
def test_unknown_or_unsafe_manual_is_404(client, path):
    assert client.get(path).status_code == 404


def test_manual_url():
    assert manual_url("abc-1", 7) == "/manuals/abc-1.pdf#page=7"
    assert manual_url("abc-1") == "/manuals/abc-1.pdf"


def test_default_backend_starts_without_keys_or_models(settings):
    """Default settings: sqlite_vec + docling + fastembed, nothing loaded until used."""
    indexer, retriever, llm, closer = _build_backend(settings)
    assert isinstance(llm, UnavailableLLM)  # anthropic arrives with #5
    assert indexer.embedder._model is None and indexer.parser._converter is None
    closer.close()

    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
        r = c.post("/chat", data={"question": "oil?"})
        assert "could not find" in r.text
