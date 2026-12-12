"""The legacy adapter is wired by default and costs nothing until first used."""

from __future__ import annotations

from fastapi.testclient import TestClient

from companion.config import LegacyRagSettings
from companion.ingest import Indexer
from companion.retrieval import Retriever
from companion.retrieval.legacy_raganything import LegacyOpenAILLM, LegacyRagAnything
from companion.web import create_app


async def test_empty_index_needs_no_rag(tmp_path):
    s = LegacyRagSettings()
    rag = LegacyRagAnything(s, tmp_path, LegacyOpenAILLM(s))
    assert isinstance(rag, Indexer) and isinstance(rag, Retriever)
    assert await rag.search("oil") == []
    assert not await rag.is_indexed("abc")
    assert rag._rag is None
    await rag.close()


def test_default_app_starts_without_api_keys(settings):
    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
        r = c.post("/chat", data={"question": "oil?"})
        assert "could not find" in r.text
