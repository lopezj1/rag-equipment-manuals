"""The fakes satisfy the protocols later waves code against."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel

from companion.homebox import HomeboxClient, MaintenanceEntryIn
from companion.ingest import Indexer
from companion.llm import LLM, Message
from companion.retrieval import Retriever
from tests.fakes import FakeHomebox, FakeIndexer, FakeLLM, FakeRetriever


def test_fakes_implement_protocols():
    assert isinstance(FakeHomebox(), HomeboxClient)
    assert isinstance(FakeIndexer(), Indexer)
    assert isinstance(FakeRetriever(), Retriever)
    assert isinstance(FakeLLM(), LLM)


async def test_fake_homebox_round_trip(tmp_path):
    hb = FakeHomebox()
    item = hb.add_item("Tractor", asset_id="000-001")
    att = hb.add_attachment(item.id, "Owner's manual", b"%PDF-1.7 x")
    assert [i.id for i in await hb.list_items("tract")] == [item.id]
    dest = await hb.download_attachment(item.id, att.id, tmp_path / "m.pdf")
    assert dest.read_bytes() == b"%PDF-1.7 x"
    entry = await hb.create_maintenance(
        item.id, MaintenanceEntryIn(name="Change oil", scheduled_date=date(2027, 4, 1))
    )
    await hb.update_maintenance(entry.id, MaintenanceEntryIn(name="Change oil and filter"))
    assert [m.name for m in await hb.list_maintenance(item.id)] == ["Change oil and filter"]


async def test_fake_llm_stream_and_structured():
    class Out(BaseModel):
        interval_hours: int

    llm = FakeLLM(replies=["one two three", '{"interval_hours": 50}'])
    msgs = [Message(role="user", content="q")]
    assert "".join([d async for d in llm.stream(msgs)]) == "one two three"
    assert (await llm.structured(msgs, Out)).interval_hours == 50
