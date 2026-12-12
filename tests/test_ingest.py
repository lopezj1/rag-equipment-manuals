"""Content-hash idempotency: the fix for the Streamlit re-processing bug (#2)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from companion.ingest import DocumentStatus, IngestLedger, IngestService, sha256_hex
from companion.web import create_app
from tests.conftest import PDF
from tests.fakes import FakeIndexer


@pytest.fixture
def client(settings, indexer, retriever, llm):
    """Without Homebox: the local-upload fallback of ``POST /documents`` (#9)."""
    with TestClient(create_app(settings, indexer=indexer, retriever=retriever, llm=llm)) as c:
        yield c


def upload(client, data: bytes = PDF, name: str = "tractor.pdf"):
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_one_upload_then_several_chats_indexes_exactly_once(client, indexer: FakeIndexer):
    assert upload(client).status_code == 200
    for q in ["What oil does the tractor need?", "How much oil?", "And the mower deck?"]:
        r = client.post("/chat", data={"question": q})
        assert r.status_code == 200
        client.get("/")
        client.get("/documents")

    assert len(indexer.calls) == 1
    call = indexer.calls[0]
    assert call.metadata == {"content_hash": sha256_hex(PDF), "filename": "tractor.pdf"}
    assert call.pdf_path.name == f"{sha256_hex(PDF)}.pdf"


def test_same_bytes_under_another_name_is_not_reindexed(client, indexer, settings):
    upload(client, name="a.pdf")
    r = upload(client, name="b.pdf")
    assert "not indexed again" in r.text
    assert len(indexer.calls) == 1
    stored = list(settings.uploads_dir.iterdir())
    assert [p.name for p in stored] == [f"{sha256_hex(PDF)}.pdf"]


def test_different_content_is_indexed(client, indexer):
    upload(client)
    upload(client, PDF + b"% revision 2\n")
    assert len(indexer.calls) == 2


def test_ledger_survives_restart(tmp_path):
    db = tmp_path / "companion.db"
    first = FakeIndexer()
    svc = IngestService(IngestLedger(db), first, tmp_path / "uploads")

    async def run(svc):
        doc, needed = await svc.submit("m.pdf", PDF)
        if needed:
            await svc.index(doc.content_hash)
        return needed

    import asyncio

    assert asyncio.run(run(svc)) is True
    # A new process: fresh indexer object with no memory, same data dir.
    second = FakeIndexer()
    svc2 = IngestService(IngestLedger(db), second, tmp_path / "uploads")
    assert asyncio.run(run(svc2)) is False
    assert len(first.calls) == 1 and second.calls == []


async def test_failed_index_is_retried_on_next_upload(tmp_path):
    indexer = FakeIndexer(fail_with=RuntimeError("parser crashed"))
    svc = IngestService(IngestLedger(tmp_path / "db"), indexer, tmp_path / "up")
    doc, needed = await svc.submit("m.pdf", PDF)
    await svc.index(doc.content_hash)
    failed = svc.ledger.get(doc.content_hash)
    assert failed.status == DocumentStatus.failed and "parser crashed" in failed.error

    indexer.fail_with = None
    doc, needed = await svc.submit("m.pdf", PDF)
    assert needed
    await svc.index(doc.content_hash)
    assert svc.ledger.get(doc.content_hash).status == DocumentStatus.indexed
    assert len(indexer.calls) == 2


async def test_adopts_hash_already_in_index(tmp_path):
    indexer = FakeIndexer(indexed={"old": sha256_hex(PDF)})
    svc = IngestService(IngestLedger(tmp_path / "db"), indexer, tmp_path / "up")
    doc, needed = await svc.submit("m.pdf", PDF)
    assert not needed and doc.status == DocumentStatus.indexed
    assert indexer.calls == []


def test_interrupted_documents_are_failed_at_startup(tmp_path):
    ledger = IngestLedger(tmp_path / "db")
    ledger.claim("h", attachment_id="a", item_id=None, filename="f.pdf", size=1)
    assert ledger.fail_interrupted() == 1
    assert ledger.get("h").status == DocumentStatus.failed


def test_rejects_non_pdf(client, indexer):
    r = upload(client, b"hello", "notes.txt")
    assert r.status_code == 200
    assert "not a PDF" in r.text
    assert indexer.calls == []
