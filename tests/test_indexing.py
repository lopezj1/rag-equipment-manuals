"""ManualIndexer + sqlite-vec store + retriever, offline (pdf_text parser, hash embedder)."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.ingest import Indexer
from companion.ingest.indexer import EmptyManual
from companion.ingest.parse import Element
from companion.ingest.service import sha256_hex
from companion.retrieval import Retriever
from companion.retrieval.sqlite_vec import ChunkStore, IndexModelMismatch
from eval.fixture import write_fixture_manuals
from tests.indexing_helpers import HashEmbedder, ListParser, make_pipeline


@pytest.fixture
def manuals(tmp_path) -> dict[str, Path]:
    return write_fixture_manuals(tmp_path / "pdfs")


def meta(pdf: Path, **extra: str) -> dict[str, str]:
    return {"content_hash": sha256_hex(pdf.read_bytes()), "filename": pdf.name, **extra}


async def index_fixture(p, manuals):
    tractor, mower = manuals["tractor-x100.pdf"], manuals["mower-m20.pdf"]
    await p.indexer.index(
        "att-tractor",
        "item-tractor",
        tractor,
        meta(tractor, asset_id="000-001", manufacturer="Example Tractors", model="X100"),
    )
    await p.indexer.index("att-mower", "item-mower", mower, meta(mower, asset_id="000-002"))


async def test_protocols(tmp_path):
    p = make_pipeline(tmp_path)
    assert isinstance(p.indexer, Indexer)
    assert isinstance(p.retriever, Retriever)


async def test_item_filter_returns_only_that_items_chunks_with_pages(tmp_path, manuals):
    """The acceptance criterion of #4."""
    p = make_pipeline(tmp_path)
    await index_fixture(p, manuals)

    for item_id, attachment in [("item-tractor", "att-tractor"), ("item-mower", "att-mower")]:
        chunks = await p.retriever.search("engine oil capacity", item_id=item_id, k=10)
        assert chunks, item_id
        assert {c.item_id for c in chunks} == {item_id}
        assert {c.attachment_id for c in chunks} == {attachment}
        assert all(isinstance(c.page, int) and c.page >= 1 for c in chunks)

    best = (await p.retriever.search("engine oil capacity", item_id="item-mower", k=1))[0]
    assert best.page == 2 and "capacity is 0.6" in best.text
    best = (await p.retriever.search("rear wheel lug nut torque", item_id="item-tractor"))[0]
    assert best.page == 3 and "110 ft-lb" in best.text

    assert await p.retriever.search("engine oil", item_id="item-unknown") == []
    everything = await p.retriever.search("engine oil capacity", k=10)
    assert {c.item_id for c in everything} == {"item-tractor", "item-mower"}
    assert everything == sorted(everything, key=lambda c: c.score, reverse=True)


async def test_chunks_carry_item_metadata(tmp_path, manuals):
    p = make_pipeline(tmp_path)
    await index_fixture(p, manuals)
    chunk = (await p.retriever.search("engine oil", item_id="item-tractor", k=1))[0]
    assert chunk.metadata["asset_id"] == "000-001"
    assert chunk.metadata["manufacturer"] == "Example Tractors"
    assert chunk.metadata["model"] == "X100"
    assert chunk.metadata["content_hash"] == sha256_hex(manuals["tractor-x100.pdf"].read_bytes())
    assert chunk.metadata["kind"] == "text"
    mower = (await p.retriever.search("blade", item_id="item-mower", k=1))[0]
    assert "manufacturer" not in mower.metadata


async def test_same_content_is_not_reindexed(tmp_path, manuals):
    pdf = manuals["mower-m20.pdf"]
    parser = ListParser([Element("text", "Sharpen the blade.", 1)])
    p = make_pipeline(tmp_path, parser=parser)
    await p.indexer.index("att-1", "item-1", pdf, meta(pdf))
    await p.indexer.index("att-1", "item-1", pdf, meta(pdf))
    assert len(parser.calls) == 1 and p.embedder.calls == 1
    assert await p.indexer.is_indexed(sha256_hex(pdf.read_bytes()))
    assert not await p.indexer.is_indexed("0" * 64)


async def test_unchanged_document_follows_item_changes(tmp_path, manuals):
    pdf = manuals["mower-m20.pdf"]
    parser = ListParser([Element("text", "Sharpen the blade.", 1)])
    p = make_pipeline(tmp_path, parser=parser)
    await p.indexer.index("att-1", "item-1", pdf, meta(pdf))
    await p.indexer.index("att-1", "item-2", pdf, meta(pdf, asset_id="000-009"))
    assert len(parser.calls) == 1
    assert await p.retriever.search("blade", item_id="item-1") == []
    [chunk] = await p.retriever.search("blade", item_id="item-2")
    assert chunk.metadata["asset_id"] == "000-009"


async def test_changed_attachment_is_reindexed(tmp_path, manuals):
    parser = ListParser([Element("text", "Old text about belts.", 1)])
    p = make_pipeline(tmp_path, parser=parser)
    v1, v2 = manuals["mower-m20.pdf"], manuals["tractor-x100.pdf"]
    await p.indexer.index("att-1", "item-1", v1, meta(v1))
    parser.elements = [Element("text", "New text about chains.", 4)]
    await p.indexer.index("att-1", "item-1", v2, meta(v2))
    chunks = await p.retriever.search("text", item_id="item-1", k=10)
    assert [(c.text, c.page) for c in chunks] == [("New text about chains.", 4)]
    assert p.store.chunk_count() == 1
    assert not await p.indexer.is_indexed(sha256_hex(v1.read_bytes()))
    assert (tmp_path / "manuals" / "att-1.pdf").read_bytes() == v2.read_bytes()


async def test_source_pdf_stored_by_attachment_id_and_deleted(tmp_path, manuals):
    p = make_pipeline(tmp_path)
    await index_fixture(p, manuals)
    stored = tmp_path / "manuals" / "att-tractor.pdf"
    assert stored.read_bytes() == manuals["tractor-x100.pdf"].read_bytes()
    assert sorted(f.name for f in (tmp_path / "manuals").iterdir()) == [
        "att-mower.pdf",
        "att-tractor.pdf",
    ]

    await p.indexer.delete("att-tractor")
    assert not stored.exists()
    assert await p.retriever.search("engine oil", item_id="item-tractor") == []
    assert not await p.indexer.is_indexed(sha256_hex(manuals["tractor-x100.pdf"].read_bytes()))
    assert await p.retriever.search("engine oil", item_id="item-mower")
    await p.indexer.delete("att-unknown")  # no-op


async def test_unsafe_attachment_id_is_rejected(tmp_path, manuals):
    p = make_pipeline(tmp_path)
    pdf = manuals["mower-m20.pdf"]
    with pytest.raises(ValueError, match="invalid attachment id"):
        await p.indexer.index("../evil", None, pdf, meta(pdf))
    assert p.store.chunk_count() == 0


async def test_manual_without_text_fails_and_stores_nothing(tmp_path, manuals):
    p = make_pipeline(tmp_path, parser=ListParser([]))
    pdf = manuals["mower-m20.pdf"]
    with pytest.raises(EmptyManual):
        await p.indexer.index("att-1", None, pdf, meta(pdf))
    assert p.store.chunk_count() == 0
    assert not (tmp_path / "manuals" / "att-1.pdf").exists()


async def test_manual_without_item(tmp_path, manuals):
    p = make_pipeline(tmp_path)
    pdf = manuals["mower-m20.pdf"]
    await p.indexer.index("local-abc", None, pdf, meta(pdf))
    [chunk, *_] = await p.retriever.search("blade")
    assert chunk.item_id is None and chunk.attachment_id == "local-abc"
    assert await p.retriever.search("blade", item_id="item-mower") == []


async def test_empty_index_does_not_load_the_model(tmp_path):
    class Exploding(HashEmbedder):
        def embed_query(self, text):
            raise AssertionError("model loaded")

    p = make_pipeline(tmp_path, embedder=Exploding())
    assert await p.retriever.search("oil") == []


def test_embedding_model_change_is_detected(tmp_path):
    ChunkStore(tmp_path / "c.db", model="a", dim=8).close()
    ChunkStore(tmp_path / "c.db", model="a", dim=8).close()
    with pytest.raises(IndexModelMismatch, match="built with a"):
        ChunkStore(tmp_path / "c.db", model="b", dim=8)


def test_store_shares_the_companion_db_with_the_ledger(tmp_path):
    from companion.ingest import IngestLedger

    ledger = IngestLedger(tmp_path / "companion.db")
    store = ChunkStore(tmp_path / "companion.db", model="m", dim=4)
    ledger.claim("h", attachment_id="a", item_id=None, filename="f.pdf", size=1)
    assert store.chunk_count() == 0 and ledger.get("h") is not None
    store.close()
    ledger.close()


async def test_same_pdf_on_two_items_is_searchable_under_both(tmp_path, manuals):
    """The Homebox sync indexes per attachment; one PDF can be attached to two items."""
    pdf = manuals["mower-m20.pdf"]
    parser = ListParser([Element("text", "Sharpen the blade every 25 hours.", 3)])
    p = make_pipeline(tmp_path, parser=parser)
    await p.indexer.index("att-a", "item-a", pdf, meta(pdf, asset_id="000-010"))
    await p.indexer.index("att-b", "item-b", pdf, meta(pdf, asset_id="000-011"))
    assert len(parser.calls) == 1 and p.embedder.calls == 1  # second one copied

    [a] = await p.retriever.search("blade", item_id="item-a")
    [b] = await p.retriever.search("blade", item_id="item-b")
    assert (a.attachment_id, a.page, a.metadata["asset_id"]) == ("att-a", 3, "000-010")
    assert (b.attachment_id, b.page, b.metadata["asset_id"]) == ("att-b", 3, "000-011")
    assert a.text == b.text and a.score == pytest.approx(b.score)
    assert (tmp_path / "manuals" / "att-b.pdf").is_file()

    await p.indexer.delete("att-a")
    assert await p.retriever.search("blade", item_id="item-a") == []
    assert await p.retriever.search("blade", item_id="item-b")
    assert await p.indexer.is_indexed(sha256_hex(pdf.read_bytes()))
