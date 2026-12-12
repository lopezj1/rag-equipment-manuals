"""Homebox sync against FakeHomebox + FakeIndexer (acceptance criteria of #3)."""

from __future__ import annotations

import asyncio
import time
from datetime import date

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from companion.config import HomeboxSettings, Settings
from companion.homebox.cache import AttachmentStatus, ItemCache
from companion.homebox.maintenance import append_note, list_scheduled, reschedule
from companion.homebox.models import MaintenanceEntryIn
from companion.homebox.sync import HomeboxSync, SyncAlreadyRunning
from companion.ingest.ledger import IngestLedger
from companion.ingest.service import IngestService, sha256_hex
from companion.web import create_app
from tests.fakes import FakeHomebox

PDF = b"%PDF-1.4\n% mower manual\n%%EOF\n"
PDF2 = b"%PDF-1.4\n% mower manual, 2nd edition\n%%EOF\n"


@pytest.fixture
def hb() -> FakeHomebox:
    return FakeHomebox()


@pytest.fixture
def sync(tmp_path, hb, indexer):
    db = tmp_path / "companion.db"
    cache = ItemCache(db)
    ingest = IngestService(IngestLedger(db), indexer, tmp_path / "uploads")
    yield HomeboxSync(hb, cache, ingest)
    cache.close()


def _mower(hb: FakeHomebox):
    return hb.add_item(
        "Lawn mower",
        asset_id="000-010",
        manufacturer="Honda",
        model_number="HRN216",
        serial_number="MZCG-1",
        location="Garage",
    )


async def test_new_pdf_is_indexed_once_and_linked_to_item(sync, hb, indexer, tmp_path):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "HRN216 manual.pdf", PDF)

    report = await sync.run_once()

    assert report.indexed == [att.id] and report.error is None
    assert len(indexer.calls) == 1
    call = indexer.calls[0]
    assert (call.attachment_id, call.item_id) == (att.id, item.id)
    assert call.pdf_path.read_bytes() == PDF
    assert call.pdf_path == tmp_path / "uploads" / f"{sha256_hex(PDF)}.pdf"
    assert call.metadata == {
        "content_hash": sha256_hex(PDF),
        "filename": "HRN216 manual.pdf",
        "source": "homebox",
        "attachment_id": att.id,
        "attachment_type": "manual",
        "item_id": item.id,
        "item_name": "Lawn mower",
        "asset_id": "000-010",
        "manufacturer": "Honda",
        "model": "HRN216",
        "location": "Garage",
    }
    # Item cache filled.
    cached = sync.cache.by_asset_id("000-010")
    assert cached is not None and cached.model_number == "HRN216"
    assert cached.serial_number == "MZCG-1" and cached.location == "Garage"
    assert [a.content_hash for a in sync.cache.attachments(item.id)] == [sha256_hex(PDF)]

    # A second pass changes nothing and downloads nothing.
    downloads = []
    real = hb.download_attachment

    async def counting(*args):
        downloads.append(args)
        return await real(*args)

    hb.download_attachment = counting
    report = await sync.run_once()
    assert len(indexer.calls) == 1 and report.unchanged == 1 and downloads == []


async def test_deleted_attachment_is_deleted_from_index(sync, hb, indexer):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "manual.pdf", PDF)
    await sync.run_once()

    hb.remove_attachment(att.id)
    report = await sync.run_once()

    assert indexer.deleted == [att.id]
    assert report.deleted == [att.id]
    assert sync.cache.attachments() == []


async def test_only_pdf_manuals_and_documents_are_indexed(sync, hb, indexer):
    item = _mower(hb)
    hb.add_attachment(item.id, "front.jpg", b"\xff\xd8", type="photo", mime_type="image/jpeg")
    hb.add_attachment(item.id, "receipt.pdf", PDF, type="receipt")
    hb.add_attachment(item.id, "warranty.pdf", PDF, type="warranty")
    hb.add_attachment(item.id, "notes.txt", b"hi", type="manual", mime_type="text/plain")
    doc = hb.add_attachment(item.id, "parts list.pdf", PDF2, type="attachment")

    await sync.run_once()

    assert [c.attachment_id for c in indexer.calls] == [doc.id]


async def test_changed_file_is_reindexed(sync, hb, indexer):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "manual.pdf", PDF)
    await sync.run_once()

    hb.files[att.id] = PDF2
    hb.attachments[att.id] = att.model_copy(update={"fingerprint": "new"})
    await sync.run_once()

    assert indexer.deleted == [att.id]
    assert [c.metadata["content_hash"] for c in indexer.calls] == [
        sha256_hex(PDF),
        sha256_hex(PDF2),
    ]


async def test_without_fingerprint_unchanged_bytes_are_not_reindexed(sync, hb, indexer):
    item = _mower(hb)
    hb.add_attachment(item.id, "manual.pdf", PDF, fingerprint=None)
    await sync.run_once()
    await sync.run_once()
    assert len(indexer.calls) == 1


async def test_retyped_attachment_and_removed_item_are_deleted(sync, hb, indexer):
    a = _mower(hb)
    b = hb.add_item("Drill")
    att_a = hb.add_attachment(a.id, "manual.pdf", PDF)
    att_b = hb.add_attachment(b.id, "drill.pdf", PDF2)
    await sync.run_once()

    hb.attachments[att_a.id] = att_a.model_copy(update={"type": "photo"})
    del hb.items[b.id]
    await sync.run_once()

    assert sorted(indexer.deleted) == sorted([att_a.id, att_b.id])
    assert [i.id for i in sync.cache.items()] == [a.id]


async def test_listing_failure_deletes_nothing(sync, hb, indexer):
    item = _mower(hb)
    hb.add_attachment(item.id, "manual.pdf", PDF)
    await sync.run_once()

    async def boom(query=None):
        raise ConnectionError("Homebox down")

    hb.list_items = boom
    report = await sync.run_once()

    assert "Homebox down" in report.error
    assert indexer.deleted == [] and len(sync.cache.attachments()) == 1


async def test_failed_index_is_retried_only_on_request(sync, hb, indexer):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "manual.pdf", PDF)
    indexer.fail_with = RuntimeError("parser crashed")

    report = await sync.run_once()
    assert report.failed == {att.id: "parser crashed"}
    assert sync.cache.get_attachment(att.id).status == AttachmentStatus.failed

    indexer.fail_with = None
    await sync.run_once()
    assert len(indexer.calls) == 1

    report = await sync.run_once(retry_failed=True)
    assert report.indexed == [att.id] and len(indexer.calls) == 2


async def test_download_failure_is_retried_next_pass(sync, hb, indexer):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "manual.pdf", PDF)
    real = hb.download_attachment

    async def flaky(*args):
        raise ConnectionError("reset")

    hb.download_attachment = flaky
    report = await sync.run_once()
    assert att.id in report.failed and sync.cache.get_attachment(att.id) is None

    hb.download_attachment = real
    report = await sync.run_once()
    assert report.indexed == [att.id]


async def test_not_a_pdf_is_reported(sync, hb, indexer):
    item = _mower(hb)
    att = hb.add_attachment(item.id, "manual.pdf", b"<html>login page</html>")
    report = await sync.run_once()
    assert "not a PDF" in report.failed[att.id] and indexer.calls == []


async def test_concurrent_pass_is_refused(sync, hb):
    gate = asyncio.Event()

    async def slow(query=None):
        await gate.wait()
        return []

    hb.list_items = slow
    first = asyncio.create_task(sync.run_once())
    await asyncio.sleep(0)
    with pytest.raises(SyncAlreadyRunning):
        await sync.run_once()
    gate.set()
    await first


# --- web ---------------------------------------------------------------------------------------


def test_post_sync_route(client, homebox, indexer):
    item = homebox.add_item("Tractor", asset_id="000-001")
    att = homebox.add_attachment(item.id, "tractor.pdf", PDF)

    r = client.post("/homebox/sync", params={"wait": "true"})
    assert r.status_code == 200, r.text
    assert r.json()["indexed"] == [att.id]
    assert [c.item_id for c in indexer.calls] == [item.id]

    r = client.get("/homebox/sync")
    assert r.json()["running"] is False and r.json()["last"]["items"] == 1

    r = client.post("/homebox/sync")
    assert r.status_code == 202


def test_sync_route_without_homebox(settings, indexer, retriever, llm):
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm)
    with TestClient(app) as c:
        assert c.app.state.services.homebox is None
        assert c.post("/homebox/sync").status_code == 503


def test_background_loop_runs_on_startup_when_configured(tmp_path, indexer, retriever, llm):
    hb = FakeHomebox()
    item = hb.add_item("Tractor")
    hb.add_attachment(item.id, "tractor.pdf", PDF)
    settings = Settings(
        data_dir=tmp_path / "data",
        homebox=HomeboxSettings(api_key=SecretStr("hb_test"), sync_interval=3600),
    )
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm, homebox=hb)
    with TestClient(app) as c:
        sync = c.app.state.services.homebox_sync
        for _ in range(100):
            if sync.last_report is not None:
                break
            c.get("/health")  # lets the app's event loop run the sync task
            time.sleep(0.02)
        assert sync.last_report is not None and len(indexer.calls) == 1


def test_factory_builds_http_client_from_settings(tmp_path, indexer, retriever, llm):
    from companion.homebox.http import HomeboxHTTPClient

    settings = Settings(
        data_dir=tmp_path / "data",
        homebox=HomeboxSettings(api_key=SecretStr("hb_test"), sync_interval=0),
    )
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm)
    with TestClient(app) as c:
        services = c.app.state.services
        assert isinstance(services.homebox, HomeboxHTTPClient)
        assert services.homebox_sync is not None and not services.homebox_sync.running


# --- maintenance helpers -------------------------------------------------------------------------


async def test_maintenance_helpers(hb):
    item = _mower(hb)
    later = await hb.create_maintenance(
        item.id, MaintenanceEntryIn(name="Sharpen blade", scheduled_date=date(2099, 5, 1))
    )
    soon = await hb.create_maintenance(
        item.id,
        MaintenanceEntryIn(
            name="Change oil", description="SAE 30", scheduled_date=date(2099, 4, 1), cost=12.5
        ),
    )
    await hb.create_maintenance(
        item.id, MaintenanceEntryIn(name="Done", completed_date=date(2020, 1, 1))
    )

    assert [e.id for e in await list_scheduled(hb)] == [soon.id, later.id]

    moved = await reschedule(hb, soon, date(2099, 6, 1))
    assert moved.scheduled_date == date(2099, 6, 1)
    assert (moved.description, moved.cost, moved.name) == ("SAE 30", 12.5, "Change oil")
    assert [e.id for e in await list_scheduled(hb)] == [later.id, soon.id]

    noted = await append_note(hb, moved, "Deferred 1 month from the calendar")
    assert noted.description == "SAE 30\nDeferred 1 month from the calendar"
    assert noted.scheduled_date == date(2099, 6, 1)
    assert (await append_note(hb, later, "first")).description == "first"

    done = await hb.complete_maintenance(later.id, date(2099, 5, 2))
    assert done.completed_date == date(2099, 5, 2)
    await hb.delete_maintenance(done.id)
    assert later.id not in hb.maintenance

    assert (await hb.get_item_by_asset_id("000010")).id == item.id
    assert await hb.get_item_by_asset_id("999-999") is None


async def test_item_hooks_run_per_item_and_never_break_sync(sync, hb, indexer):
    a = _mower(hb)
    b = hb.add_item("Drill")
    hb.add_attachment(a.id, "manual.pdf", PDF)
    seen = []

    async def record(item_id):
        seen.append(item_id)

    async def broken(item_id):
        raise RuntimeError("hook bug")

    sync.item_hooks += [broken, record]
    report = await sync.run_once()
    assert sorted(seen) == sorted([a.id, b.id])
    assert report.error is None and len(indexer.calls) == 1


async def test_fake_append_item_notes(hb):
    item = _mower(hb)
    assert (await hb.append_item_notes(item.id, "a")).notes == "a"
    assert (await hb.append_item_notes(item.id, " b ")).notes == "a\nb"
    assert (await hb.get_item(item.id)).model_number == "HRN216"
