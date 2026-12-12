"""``HomeboxHTTPClient`` against responses recorded from Homebox 0.27.1.

Fixtures: ``tests/fixtures/homebox/*.json`` (re-record with
``scripts/record_homebox_fixtures.py``).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from companion.config import HomeboxSettings
from companion.homebox import HomeboxClient
from companion.homebox.cache import ItemCache
from companion.homebox.http import HomeboxAuthError, HomeboxError, HomeboxHTTPClient
from companion.homebox.models import MaintenanceEntryIn
from companion.homebox.sync import HomeboxSync
from companion.ingest.ledger import IngestLedger
from companion.ingest.service import IngestService
from tests.fakes import FakeIndexer

FIXTURES = Path(__file__).parent / "fixtures" / "homebox"
BASE = "http://homebox.test"
API = f"{BASE}/api/v1"
PDF = b"%PDF-1.4\n% generator manual\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def fx(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def reply(name: str) -> httpx.Response:
    f = fx(name)
    return httpx.Response(f["status"], json=f["json"])


ENTITY = fx("entity")["json"]
ITEM_ID = ENTITY["id"]
MANUAL = next(a for a in ENTITY["attachments"] if a["type"] == "manual")
ENTRY_ID = fx("maintenance_created")["json"]["id"]


@pytest.fixture
def api():
    with respx.mock(base_url=API, assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def hb():
    client = HomeboxHTTPClient(HomeboxSettings(url=BASE, api_key=SecretStr("hb_APIKEY")), backoff=0)
    yield client
    await client.aclose()


def test_implements_protocol():
    client = HomeboxHTTPClient(HomeboxSettings(url=BASE, api_key=SecretStr("k")))
    assert isinstance(client, HomeboxClient)


async def test_list_items_sends_api_key(api, hb):
    route = api.get("/entities").mock(return_value=reply("entities"))
    items = await hb.list_items()
    assert [i.name for i in items] == ["Drill", "Generator"]
    assert items[1].asset_id == "000-001" and items[1].location == "Garage"
    assert route.calls.last.request.headers["Authorization"] == "Bearer hb_APIKEY"
    assert "q" not in route.calls.last.request.url.params


async def test_list_items_query(api, hb):
    route = api.get("/entities", params={"q": "honda"}).mock(return_value=reply("entities_query"))
    assert [i.name for i in await hb.list_items("honda")] == ["Generator"]
    assert route.called


async def test_get_item_maps_entity(api, hb):
    api.get(f"/entities/{ITEM_ID}").mock(return_value=reply("entity"))
    item = await hb.get_item(ITEM_ID)
    assert item.model_dump() == {
        "id": ITEM_ID,
        "name": "Generator",
        "description": "Portable inverter generator",
        "asset_id": "000-001",
        "location": "Garage",
        "labels": [],
        "manufacturer": "Honda",
        "model_number": "EU2200i",
        "serial_number": "EAMJ-1234567",
        "notes": "",
    }


async def test_append_item_notes_keeps_other_fields(api, hb):
    api.get(f"/entities/{ITEM_ID}").mock(return_value=reply("entity"))
    updated = {**ENTITY, "notes": "Manual: https://example.test/eu2200i.pdf"}
    route = api.put(f"/entities/{ITEM_ID}").mock(return_value=httpx.Response(200, json=updated))
    item = await hb.append_item_notes(ITEM_ID, "Manual: https://example.test/eu2200i.pdf")
    assert item.notes == "Manual: https://example.test/eu2200i.pdf"
    body = json.loads(route.calls.last.request.content)
    assert body["notes"] == "Manual: https://example.test/eu2200i.pdf"
    assert body["id"] == ITEM_ID and body["assetId"] == "000-001"
    assert (body["serialNumber"], body["manufacturer"]) == ("EAMJ-1234567", "Honda")
    assert body["parentId"] == ENTITY["parent"]["id"]
    assert body["entityTypeId"] == ENTITY["entityType"]["id"]
    assert body["description"] == "Portable inverter generator"


async def test_unknown_item_raises_key_error(api, hb):
    api.get("/entities/nope").mock(return_value=reply("entity_missing"))
    with pytest.raises(KeyError):
        await hb.get_item("nope")


async def test_item_by_asset_id(api, hb):
    api.get("/assets/000-001").mock(return_value=reply("asset"))
    api.get("/assets/999-999").mock(return_value=reply("asset_unknown"))
    api.get(f"/entities/{ITEM_ID}").mock(return_value=reply("entity"))
    assert (await hb.get_item_by_asset_id("000-001")).serial_number == "EAMJ-1234567"
    assert await hb.get_item_by_asset_id("999-999") is None


async def test_attachments(api, hb):
    api.get(f"/entities/{ITEM_ID}").mock(return_value=reply("entity"))
    atts = {a.type: a for a in await hb.list_attachments(ITEM_ID)}
    assert set(atts) == {"manual", "photo"}
    manual = atts["manual"]
    assert (manual.id, manual.item_id, manual.title) == (
        MANUAL["id"],
        ITEM_ID,
        "EU2200i manual.pdf",
    )
    assert manual.mime_type == "application/pdf"
    assert manual.fingerprint == MANUAL["path"].rsplit("/", 1)[-1]


async def test_download_attachment(api, hb, tmp_path):
    api.get(f"/entities/{ITEM_ID}/attachments/{MANUAL['id']}").mock(
        return_value=httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})
    )
    dest = await hb.download_attachment(ITEM_ID, MANUAL["id"], tmp_path / "sub" / "m.pdf")
    assert dest.read_bytes() == PDF
    assert list(dest.parent.iterdir()) == [dest]  # no .part left behind


async def test_download_missing_attachment(api, hb, tmp_path):
    api.get(f"/entities/{ITEM_ID}/attachments/x").mock(return_value=reply("entity_missing"))
    with pytest.raises(KeyError):
        await hb.download_attachment(ITEM_ID, "x", tmp_path / "m.pdf")


async def test_upload_attachment(api, hb, tmp_path):
    route = api.post(f"/entities/{ITEM_ID}/attachments").mock(return_value=reply("upload_manual"))
    src = tmp_path / "EU2200i manual.pdf"
    src.write_bytes(PDF)
    att = await hb.upload_attachment(ITEM_ID, src, title="EU2200i manual.pdf")
    assert att.type == "manual" and att.item_id == ITEM_ID and att.title == "EU2200i manual.pdf"
    body = route.calls.last.request.content
    assert b'name="type"\r\n\r\nmanual' in body
    assert b'name="name"\r\n\r\nEU2200i manual.pdf' in body
    assert PDF in body


async def test_maintenance_list_and_mapping(api, hb):
    api.get(f"/entities/{ITEM_ID}/maintenance", params={"status": "both"}).mock(
        return_value=reply("maintenance_item")
    )
    entries = {e.name: e for e in await hb.list_maintenance(ITEM_ID)}
    oil = entries["Change oil"]
    assert oil.item_id == ITEM_ID
    assert oil.scheduled_date == date(2027, 1, 15) and oil.completed_date is None
    assert oil.cost is None and oil.description == "10W-30, 0.4 l"
    done = entries["Clean spark arrester"]
    assert done.completed_date == date(2026, 11, 1) and done.scheduled_date is None
    assert done.cost == 4.5


async def test_list_scheduled_maintenance(api, hb):
    api.get("/maintenance", params={"status": "scheduled"}).mock(
        return_value=reply("maintenance_scheduled")
    )
    entries = await hb.list_scheduled_maintenance()
    assert [(e.name, e.item_id) for e in entries] == [("Change oil", ITEM_ID)]


async def test_create_maintenance(api, hb):
    route = api.post(f"/entities/{ITEM_ID}/maintenance").mock(
        return_value=reply("maintenance_created")
    )
    entry = await hb.create_maintenance(
        ITEM_ID,
        MaintenanceEntryIn(
            name="Change oil", description="10W-30, 0.4 l", scheduled_date=date(2027, 1, 15)
        ),
    )
    assert entry.id == ENTRY_ID and entry.item_id == ITEM_ID
    assert json.loads(route.calls.last.request.content) == {
        "name": "Change oil",
        "description": "10W-30, 0.4 l",
        "scheduledDate": "2027-01-15",
        "completedDate": "",
        "cost": "0",
    }


async def test_update_maintenance_finds_item(api, hb):
    api.get("/maintenance", params={"status": "both"}).mock(return_value=reply("maintenance_both"))
    route = api.put(f"/maintenance/{ENTRY_ID}").mock(return_value=reply("maintenance_updated"))
    entry = await hb.update_maintenance(
        ENTRY_ID,
        MaintenanceEntryIn(
            name="Change oil", description="10W-30, 0.4 l", scheduled_date=date(2027, 1, 22)
        ),
    )
    assert entry.item_id == ITEM_ID and entry.scheduled_date == date(2027, 1, 22)
    assert json.loads(route.calls.last.request.content)["scheduledDate"] == "2027-01-22"


async def test_complete_maintenance_keeps_fields(api, hb):
    api.get("/maintenance", params={"status": "both"}).mock(return_value=reply("maintenance_both"))
    route = api.put(f"/maintenance/{ENTRY_ID}").mock(return_value=reply("maintenance_updated"))
    await hb.complete_maintenance(ENTRY_ID, date(2026, 12, 12))
    assert json.loads(route.calls.last.request.content) == {
        "name": "Change oil",
        "description": "10W-30, 0.4 l",
        "scheduledDate": "2027-01-15",
        "completedDate": "2026-12-12",
        "cost": "0",
    }


async def test_complete_unknown_entry(api, hb):
    api.get("/maintenance", params={"status": "both"}).mock(return_value=reply("maintenance_both"))
    with pytest.raises(KeyError):
        await hb.complete_maintenance("nope")


async def test_delete_maintenance(api, hb):
    route = api.delete(f"/maintenance/{ENTRY_ID}").mock(return_value=httpx.Response(204))
    await hb.delete_maintenance(ENTRY_ID)
    assert route.called


async def test_retries_on_503_and_connect_errors(api, hb):
    route = api.get("/entities").mock(
        side_effect=[
            httpx.ConnectError("refused"),
            httpx.Response(503),
            reply("entities"),
        ]
    )
    assert len(await hb.list_items()) == 2
    assert route.call_count == 3


async def test_gives_up_after_retries(api, hb):
    api.get("/entities").mock(return_value=httpx.Response(503, text="down"))
    with pytest.raises(HomeboxError) as err:
        await hb.list_items()
    assert err.value.status == 503


async def test_api_key_rejected(api, hb):
    api.get("/entities").mock(return_value=httpx.Response(401, json={"error": "x"}))
    with pytest.raises(HomeboxAuthError):
        await hb.list_items()


# --- session-token auth (fallback) --------------------------------------------------------------


@pytest.fixture
async def session_hb():
    client = HomeboxHTTPClient(
        HomeboxSettings(url=BASE, username="me@example.test", password=SecretStr("pw")),
        backoff=0,
    )
    yield client
    await client.aclose()


async def test_login_then_bearer_token(api, session_hb):
    login = api.post("/users/login").mock(return_value=reply("login"))
    entities = api.get("/entities").mock(return_value=reply("entities"))
    await session_hb.list_items()
    await session_hb.list_items()
    assert login.call_count == 1
    assert json.loads(login.calls.last.request.content) == {
        "username": "me@example.test",
        "password": "pw",
        "stayLoggedIn": True,
    }
    assert entities.calls.last.request.headers["Authorization"] == "Bearer SESSIONTOKEN"


async def test_refresh_before_expiry(api, session_hb):
    # The recorded login expires 2026-12-19; pretend it is due within the refresh margin.
    api.post("/users/login").mock(return_value=reply("login"))
    refresh = api.get("/users/refresh").mock(return_value=reply("refresh"))
    entities = api.get("/entities").mock(return_value=reply("entities"))
    await session_hb.list_items()
    from datetime import UTC, datetime, timedelta

    session_hb._expires_at = datetime.now(UTC) + timedelta(hours=1)
    await session_hb.list_items()
    assert refresh.call_count == 1
    assert refresh.calls.last.request.headers["Authorization"] == "Bearer SESSIONTOKEN"
    assert entities.calls.last.request.headers["Authorization"] == "Bearer REFRESHEDTOKEN"


async def test_relogin_on_401(api, session_hb):
    login = api.post("/users/login").mock(return_value=reply("login"))
    api.get("/entities").mock(
        side_effect=[httpx.Response(401, json={"error": "expired"}), reply("entities")]
    )
    assert len(await session_hb.list_items()) == 2
    assert login.call_count == 2


async def test_no_credentials(api):
    client = HomeboxHTTPClient(HomeboxSettings(url=BASE))
    with pytest.raises(HomeboxAuthError):
        await client.list_items()
    await client.aclose()


# --- sync over HTTP (recorded data) -------------------------------------------------------------


async def test_sync_indexes_recorded_manual(api, hb, tmp_path):
    """Acceptance over the real API shapes: the PDF manual is indexed once, linked to its item;
    the photo is ignored; the other item has no attachments."""
    drill = next(i for i in fx("entities")["json"]["items"] if i["name"] == "Drill")
    drill_entity = {**drill, "attachments": []}
    api.get("/entities").mock(return_value=reply("entities"))
    api.get(f"/entities/{ITEM_ID}").mock(return_value=reply("entity"))
    api.get(f"/entities/{drill['id']}").mock(return_value=httpx.Response(200, json=drill_entity))
    api.get(f"/entities/{ITEM_ID}/attachments/{MANUAL['id']}").mock(
        return_value=httpx.Response(200, content=PDF)
    )
    indexer = FakeIndexer()
    db = tmp_path / "c.db"
    cache = ItemCache(db)
    sync = HomeboxSync(hb, cache, IngestService(IngestLedger(db), indexer, tmp_path / "up"))

    report = await sync.run_once()
    assert report.error is None and report.items == 2
    assert [(c.attachment_id, c.item_id) for c in indexer.calls] == [(MANUAL["id"], ITEM_ID)]
    meta = indexer.calls[0].metadata
    assert (meta["asset_id"], meta["manufacturer"], meta["model"]) == (
        "000-001",
        "Honda",
        "EU2200i",
    )

    await sync.run_once()
    assert len(indexer.calls) == 1  # fingerprint unchanged: no download, no index

    # The manual is deleted in Homebox.
    without = {**ENTITY, "attachments": [a for a in ENTITY["attachments"] if a is not MANUAL]}
    api.get(f"/entities/{ITEM_ID}").mock(return_value=httpx.Response(200, json=without))
    report = await sync.run_once()
    assert indexer.deleted == [MANUAL["id"]] and report.deleted == [MANUAL["id"]]
    cache.close()
