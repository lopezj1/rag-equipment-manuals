"""End-to-end against a live Homebox (marker ``homebox``; skipped unless ``HOMEBOX_TEST_URL``).

    HOMEBOX_TEST_URL=http://localhost:37745 uv run pytest -m homebox

The instance must allow registration; the test registers its own user and creates data, so
never point it at a real Homebox. CI runs it against a service container (see ci.yml).
"""

from __future__ import annotations

import os
import uuid
from datetime import date

import httpx
import pytest
from pydantic import SecretStr

from companion.config import HomeboxSettings
from companion.homebox.cache import ItemCache
from companion.homebox.http import HomeboxHTTPClient
from companion.homebox.maintenance import append_note, list_scheduled, reschedule
from companion.homebox.models import MaintenanceEntryIn
from companion.homebox.sync import HomeboxSync
from companion.ingest.ledger import IngestLedger
from companion.ingest.service import IngestService
from tests.fakes import FakeIndexer

URL = os.environ.get("HOMEBOX_TEST_URL", "")
pytestmark = [
    pytest.mark.homebox,
    pytest.mark.skipif(not URL, reason="HOMEBOX_TEST_URL not set"),
]
PDF = b"%PDF-1.4\n% live test manual\n%%EOF\n"


@pytest.fixture
def account():
    """Register a fresh user; returns (email, password, api key)."""
    email, password = f"t-{uuid.uuid4().hex[:8]}@example.test", "live-test-password-1"
    with httpx.Client(base_url=f"{URL}/api/v1", timeout=30) as c:
        c.post(
            "/users/register", json={"email": email, "name": "test", "password": password}
        ).raise_for_status()
        token = c.post("/users/login", json={"username": email, "password": password}).json()
        key = c.post(
            "/users/self/api-keys",
            json={"name": "companion-test"},
            headers={"Authorization": token["token"]},
        )
        key.raise_for_status()
    return email, password, key.json()["token"]


async def test_live_round_trip(account, tmp_path):
    email, password, api_key = account
    hb = HomeboxHTTPClient(HomeboxSettings(url=URL, api_key=SecretStr(api_key)))
    raw = httpx.AsyncClient(
        base_url=f"{URL}/api/v1", headers={"Authorization": f"Bearer {api_key}"}, timeout=30
    )
    try:
        assert (await hb.status())["health"] is True
        created = (
            await raw.post(
                "/entities",
                json={"name": "Generator", "manufacturer": "Honda", "modelNumber": "EU2200i"},
            )
        ).json()
        item = await hb.get_item(created["id"])
        assert item.manufacturer == "Honda" and item.asset_id
        assert (await hb.get_item_by_asset_id(item.asset_id)).id == item.id
        noted = await hb.append_item_notes(item.id, "Manual: https://example.test/m.pdf")
        noted = await hb.append_item_notes(item.id, "second line")
        assert noted.notes == "Manual: https://example.test/m.pdf\nsecond line"
        assert noted.model_dump(exclude={"notes"}) == item.model_dump(exclude={"notes"})

        src = tmp_path / "manual.pdf"
        src.write_bytes(PDF)
        att = await hb.upload_attachment(item.id, src, title="manual.pdf")
        assert att.type == "manual" and att.fingerprint

        # Acceptance: one sync indexes the new PDF, linked to the item; deleting it deletes.
        indexer = FakeIndexer()
        db = tmp_path / "c.db"
        cache = ItemCache(db)
        sync = HomeboxSync(hb, cache, IngestService(IngestLedger(db), indexer, tmp_path / "up"))
        report = await sync.run_once()
        assert report.error is None, report.error
        assert [(c.attachment_id, c.item_id) for c in indexer.calls] == [(att.id, item.id)]
        assert indexer.calls[0].pdf_path.read_bytes() == PDF
        await raw.delete(f"/entities/{item.id}/attachments/{att.id}")
        await sync.run_once()
        assert indexer.deleted == [att.id]
        cache.close()

        # Maintenance: create, reschedule, note, complete, delete.
        entry = await hb.create_maintenance(
            item.id,
            MaintenanceEntryIn(
                name="Change oil", description="10W-30", scheduled_date=date(2099, 1, 1)
            ),
        )
        assert [e.id for e in await list_scheduled(hb)] == [entry.id]
        entry = await reschedule(hb, entry, date(2099, 2, 1))
        entry = await append_note(hb, entry, "moved")
        assert entry.description == "10W-30\nmoved" and entry.item_id == item.id
        done = await hb.complete_maintenance(entry.id, date(2026, 1, 1))
        assert done.completed_date == date(2026, 1, 1) and done.scheduled_date == date(2099, 2, 1)
        assert await hb.list_scheduled_maintenance() == []
        await hb.delete_maintenance(done.id)
        assert await hb.list_maintenance(item.id) == []
    finally:
        await raw.aclose()
        await hb.aclose()

    # Fallback auth: username/password login works too.
    session = HomeboxHTTPClient(
        HomeboxSettings(url=URL, username=email, password=SecretStr(password))
    )
    try:
        assert [i.name for i in await session.list_items()] == ["Generator"]
    finally:
        await session.aclose()
