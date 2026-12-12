"""#7: ICS feed, defer offsets, signed defer links and the defer endpoints."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from html import unescape
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from icalendar import Calendar

from companion.calendar import links
from companion.calendar.defer import DeferError, defer_entry
from companion.calendar.feed import build_calendar, scheduled_entries
from companion.calendar.offsets import add_months, local_today, parse_offset
from companion.config import CalendarSettings, Settings
from companion.homebox.models import MaintenanceEntry
from companion.web import create_app
from tests.fakes import FakeHomebox

FEED_TOKEN = "feed-token-0123456789abcdef"
SECRET = "defer-secret-0123456789abcdef0123456789"
NY = "America/New_York"


def cal_settings(**kw) -> CalendarSettings:
    kw.setdefault("timezone", NY)
    kw.setdefault("feed_token", FEED_TOKEN)
    kw.setdefault("defer_secret", SECRET)
    kw.setdefault("public_base_url", "https://cal.example.com")
    return CalendarSettings(**kw)


def seed(hb: FakeHomebox) -> dict[str, MaintenanceEntry]:
    mower = hb.add_item("Mower", id="item-mower", asset_id="000-007", location="Shed")
    furnace = hb.add_item("Furnace", id="item-furnace", location=None)
    out = {}
    for item, eid, name, sched, done in [
        (mower, "mnt-oil", "Change oil", date(2027, 3, 14), None),
        (mower, "mnt-blade", "Sharpen blade", date(2027, 1, 31), None),
        (mower, "mnt-done", "Old service", date(2026, 5, 1), date(2026, 5, 2)),
        (furnace, "mnt-filter", "Replace filter", date(2027, 11, 7), None),
        (furnace, "mnt-log", "Inspection", None, date(2026, 1, 1)),
    ]:
        e = MaintenanceEntry(
            id=eid,
            item_id=item.id,
            name=name,
            description="Use 10W-30." if eid == "mnt-oil" else "",
            scheduled_date=sched,
            completed_date=done,
        )
        hb.maintenance[e.id] = e
        out[eid] = e
    return out


@pytest.fixture
def hb() -> FakeHomebox:
    h = FakeHomebox()
    seed(h)
    return h


@pytest.fixture
def cal_client(tmp_path, indexer, retriever, llm, hb):
    s = Settings(data_dir=tmp_path / "data", calendar=cal_settings())
    app = create_app(s, indexer=indexer, retriever=retriever, llm=llm, homebox=hb)
    with TestClient(app) as c:
        yield c


def parse_events(ics: bytes) -> dict[str, object]:
    cal = Calendar.from_ical(ics)
    return {str(ev["uid"]): ev for ev in cal.walk("VEVENT")}


# --- offsets ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "offset", "expected"),
    [
        (date(2027, 3, 14), "1d", date(2027, 3, 15)),
        (date(2027, 3, 14), "1w", date(2027, 3, 21)),
        (date(2027, 3, 14), "1m", date(2027, 4, 14)),
        (date(2027, 3, 14), "10d", date(2027, 3, 24)),
        (date(2027, 1, 31), "1m", date(2027, 2, 28)),  # clamp to month end
        (date(2028, 1, 31), "1m", date(2028, 2, 29)),  # leap year
        (date(2027, 3, 31), "1m", date(2027, 4, 30)),
        (date(2027, 12, 31), "1m", date(2028, 1, 31)),  # year rollover
        (date(2027, 12, 15), "1w", date(2027, 12, 22)),
        (date(2027, 12, 28), "1w", date(2028, 1, 4)),
        (date(2027, 8, 31), "6m", date(2028, 2, 29)),
        (date(2027, 3, 13), "1d", date(2027, 3, 14)),  # across US spring-forward (Mar 14 2027)
        (date(2027, 11, 6), "1w", date(2027, 11, 13)),  # across US fall-back (Nov 7 2027)
    ],
)
def test_offset_apply(start, offset, expected):
    assert parse_offset(offset).apply(start) == expected


@pytest.mark.parametrize("bad", ["", "0d", "1y", "d", "1.5d", "-1d", "400d", "13m", "1 week"])
def test_offset_rejects(bad):
    with pytest.raises(ValueError):
        parse_offset(bad)


def test_offset_normalises():
    assert str(parse_offset(" 2W ")) == "2w"
    assert add_months(date(2027, 1, 30), 13) == date(2028, 2, 29)


def test_local_today_across_dst():
    # 23:30 local the evening before each change, and just after it.
    assert local_today(NY, datetime(2027, 3, 14, 4, 30, tzinfo=UTC)) == date(2027, 3, 13)  # EST
    assert local_today(NY, datetime(2027, 3, 15, 3, 30, tzinfo=UTC)) == date(2027, 3, 14)  # EDT
    assert local_today(NY, datetime(2027, 11, 7, 3, 30, tzinfo=UTC)) == date(2027, 11, 6)  # EDT
    assert local_today(NY, datetime(2027, 11, 8, 4, 30, tzinfo=UTC)) == date(2027, 11, 7)  # EST
    assert local_today("UTC", datetime(2027, 3, 14, 4, 30, tzinfo=UTC)) == date(2027, 3, 14)


def test_timezone_default_and_validation():
    assert CalendarSettings().timezone  # host /etc/timezone or UTC
    ZoneInfo(CalendarSettings().timezone)
    with pytest.raises(ValueError):
        CalendarSettings(timezone="Mars/Olympus")


# --- defer_entry ----------------------------------------------------------------------------


async def test_defer_writes_through_homebox(hb):
    updated = await defer_entry(hb, "item-mower", "mnt-oil", "1w", today=date(2027, 3, 10))
    assert updated.scheduled_date == date(2027, 3, 21)
    stored = hb.maintenance["mnt-oil"]
    assert stored.scheduled_date == date(2027, 3, 21)
    assert stored.description == (
        "Use 10W-30.\nDeferred by 1w on 2027-03-10 (2027-03-14 -> 2027-03-21)"
    )
    assert stored.name == "Change oil" and stored.completed_date is None

    again = await defer_entry(hb, None, "mnt-oil", "1m", today=date(2027, 3, 11))
    assert again.scheduled_date == date(2027, 4, 21)
    assert again.description.splitlines()[1:] == [
        "Deferred by 1w on 2027-03-10 (2027-03-14 -> 2027-03-21)",
        "Deferred by 1m on 2027-03-11 (2027-03-21 -> 2027-04-21)",
    ]


async def test_defer_empty_description_and_month_end(hb):
    e = await defer_entry(hb, "item-mower", "mnt-blade", "1m", today=date(2027, 1, 2))
    assert e.scheduled_date == date(2027, 2, 28)
    assert e.description == "Deferred by 1m on 2027-01-02 (2027-01-31 -> 2027-02-28)"


async def test_defer_errors(hb):
    with pytest.raises(KeyError):
        await defer_entry(hb, "item-mower", "nope", "1d")
    with pytest.raises(DeferError):
        await defer_entry(hb, "item-mower", "mnt-done", "1d")
    with pytest.raises(DeferError):
        await defer_entry(hb, "item-furnace", "mnt-log", "1d")
    with pytest.raises(ValueError):
        await defer_entry(hb, "item-mower", "mnt-oil", "1y")
    with pytest.raises(DeferError):
        await defer_entry(hb, "item-mower", "mnt-oil", "1d", expected_date=date(2027, 1, 1))
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 14)


# --- signed links ---------------------------------------------------------------------------

NOW = 1_800_000_000.0


def make_token(**kw) -> str:
    args = dict(
        entry_id="mnt-oil",
        item_id="item-mower",
        offset="1w",
        scheduled_date=date(2027, 3, 14),
        ttl_seconds=3600,
        now=NOW,
    )
    args.update(kw)
    return links.sign(SECRET, **args)


def test_link_roundtrip():
    link = links.verify(SECRET, make_token(), now=NOW + 10)
    assert (link.entry_id, link.item_id, link.offset) == ("mnt-oil", "item-mower", "1w")
    assert link.scheduled_date == date(2027, 3, 14)


def test_link_expiry():
    with pytest.raises(links.ExpiredLink):
        links.verify(SECRET, make_token(), now=NOW + 3600)


def test_link_tampering():
    token = make_token()
    body, sig = token.split(".")
    forged = links._b64(links._unb64(body).replace(b'"1w"', b'"9m"'))
    for bad in [
        f"{forged}.{sig}",
        f"{body}.{sig[:-2]}AA",
        f"{body}x.{sig}",
        token + ".x",
        "",
        "garbage",
        "@@.@@",
    ]:
        with pytest.raises(links.InvalidLink):
            links.verify(SECRET, bad, now=NOW)
    with pytest.raises(links.InvalidLink):
        links.verify("another-secret", token, now=NOW)
    with pytest.raises(links.InvalidLink):
        links.verify("", token, now=NOW)


def test_link_wrong_purpose():
    import json

    body = links._b64(
        json.dumps(
            {"p": "delete", "e": "x", "i": "y", "o": "1d", "d": "2027-01-01", "x": 2e9}
        ).encode()
    )
    token = f"{body}.{links._b64(links._mac(SECRET, body))}"
    with pytest.raises(links.InvalidLink, match="purpose"):
        links.verify(SECRET, token, now=NOW)


# --- feed -----------------------------------------------------------------------------------


async def test_build_calendar_fields(hb):
    entries = await scheduled_entries(hb)
    assert [s.entry.id for s in entries] == ["mnt-blade", "mnt-oil", "mnt-filter"]
    now = datetime(2027, 1, 1, 12, tzinfo=UTC)
    cal = build_calendar(
        entries,
        cal_settings(item_base_url="http://lan:8020/"),
        base_url="http://ignored/",
        now=now,
    )
    parsed = Calendar.from_ical(cal.to_ical())
    assert str(parsed["x-wr-timezone"]) == NY
    assert str(parsed["version"]) == "2.0"
    events = {str(e["uid"]): e for e in parsed.walk("VEVENT")}
    assert set(events) == {f"{i}@homebox-companion" for i in ("mnt-blade", "mnt-oil", "mnt-filter")}

    oil = events["mnt-oil@homebox-companion"]
    assert str(oil["summary"]) == "Change oil — Mower"
    assert str(oil["location"]) == "Shed"
    assert oil.decoded("dtstart") == date(2027, 3, 14)  # all-day (VALUE=DATE)
    assert oil.decoded("dtend") == date(2027, 3, 15)
    assert oil.decoded("dtstamp") == now
    assert str(oil["url"]) == "http://lan:8020/item/000-007"
    desc = str(oil["description"])
    assert desc.startswith("Use 10W-30.\n\nItem: http://lan:8020/item/000-007")
    urls = re.findall(r"https://cal\.example\.com/calendar/defer\?t=\S+", desc)
    assert len(urls) == 3
    offsets = [
        links.verify(SECRET, parse_qs(urlparse(u).query)["t"][0], now=now.timestamp()).offset
        for u in urls
    ]
    assert offsets == ["1d", "1w", "1m"]

    filt = events["mnt-filter@homebox-companion"]
    assert "location" not in filt
    assert str(filt["url"]) == "http://lan:8020/item/item-furnace"  # no asset id
    # Nov 7 2027 is the US fall-back day; all-day events carry plain dates, no shift.
    assert filt.decoded("dtstart") == date(2027, 11, 7)


async def test_build_calendar_without_defer_secret(hb):
    cal = build_calendar(
        await scheduled_entries(hb),
        cal_settings(defer_secret="", public_base_url=""),
        base_url="http://companion.lan:8020/",
    )
    desc = str(next(iter(cal.walk("VEVENT")))["description"])
    assert "Defer" not in desc
    assert "Item: http://companion.lan:8020/item/000-007" in desc


def test_feed_endpoint(cal_client):
    r = cal_client.get("/calendar.ics", params={"token": FEED_TOKEN})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/calendar")
    assert r.headers["cache-control"] == "no-store"
    events = parse_events(r.content)
    assert len(events) == 3


@pytest.mark.parametrize(
    "params", [{}, {"token": ""}, {"token": "wrong"}, {"token": FEED_TOKEN + "x"}]
)
def test_feed_rejects_bad_token(cal_client, params):
    assert cal_client.get("/calendar.ics", params=params).status_code == 404


def test_feed_disabled_without_token(client):
    # Default settings: empty feed token disables the feed entirely.
    assert client.get("/calendar.ics", params={"token": ""}).status_code == 404


# --- defer endpoints ------------------------------------------------------------------------


def link_from_feed(client, uid: str, offset_label: str) -> str:
    events = parse_events(client.get("/calendar.ics", params={"token": FEED_TOKEN}).content)
    desc = str(events[uid]["description"])
    url = re.search(rf"{offset_label}: (\S+)", desc).group(1)
    return parse_qs(urlparse(url).query)["t"][0]


def test_signed_link_get_confirms_post_defers(cal_client, hb):
    t = link_from_feed(cal_client, "mnt-oil@homebox-companion", "1 week")

    r = cal_client.get("/calendar/defer", params={"t": t})
    assert r.status_code == 200
    assert "Sun 21 Mar 2027" in r.text and 'method="post"' in r.text
    assert r.headers["referrer-policy"] == "no-referrer"
    # GET never changes anything (link previewers, crawlers).
    cal_client.get("/calendar/defer", params={"t": t})
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 14)

    r = cal_client.post("/calendar/defer", data={"t": t})
    assert r.status_code == 200 and "now due" in r.text
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 21)
    assert "Deferred by 1w on" in hb.maintenance["mnt-oil"].description

    # The same link cannot defer twice.
    r = cal_client.post("/calendar/defer", data={"t": t})
    assert r.status_code == 409
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 21)
    r = cal_client.get("/calendar/defer", params={"t": t})
    assert r.status_code == 409 and "already been moved" in unescape(r.text)

    # And the feed shows the new date.
    ev = parse_events(cal_client.get("/calendar.ics", params={"token": FEED_TOKEN}).content)
    assert ev["mnt-oil@homebox-companion"].decoded("dtstart") == date(2027, 3, 21)


def test_signed_link_rejects_tampered_and_expired(cal_client, hb):
    assert cal_client.get("/calendar/defer", params={"t": "x.y"}).status_code == 404
    t = link_from_feed(cal_client, "mnt-oil@homebox-companion", "1 day")
    assert cal_client.post("/calendar/defer", data={"t": t[:-3] + "AAA"}).status_code == 404
    other = links.sign(
        "wrong-secret",
        entry_id="mnt-oil",
        item_id="item-mower",
        offset="1m",
        scheduled_date=date(2027, 3, 14),
        ttl_seconds=60,
    )
    assert cal_client.post("/calendar/defer", data={"t": other}).status_code == 404
    expired = links.sign(
        SECRET,
        entry_id="mnt-oil",
        item_id="item-mower",
        offset="1m",
        scheduled_date=date(2027, 3, 14),
        ttl_seconds=60,
        now=(datetime.now(UTC) - timedelta(days=1)).timestamp(),
    )
    r = cal_client.post("/calendar/defer", data={"t": expired})
    assert r.status_code == 410 and "expired" in r.text
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 14)


def test_signed_links_disabled_without_secret(client):
    assert client.get("/calendar/defer", params={"t": "a.b"}).status_code == 404


def test_defer_button_fragment(cal_client, hb):
    r = cal_client.post("/calendar/defer/mnt-blade", data={"offset": "1m", "item_id": "item-mower"})
    assert r.status_code == 200
    assert 'id="defer-mnt-blade"' in r.text and "Sun 28 Feb 2027" in r.text
    assert "<html" not in r.text
    assert hb.maintenance["mnt-blade"].scheduled_date == date(2027, 2, 28)

    # Without item_id the entry is found by scanning items.
    r = cal_client.post("/calendar/defer/mnt-blade", data={"offset": "3d"})
    assert r.status_code == 200
    assert hb.maintenance["mnt-blade"].scheduled_date == date(2027, 3, 3)


@pytest.mark.parametrize(
    ("entry_id", "offset", "status"),
    [("nope", "1d", 404), ("mnt-done", "1d", 409), ("mnt-oil", "1y", 422)],
)
def test_defer_button_errors(cal_client, hb, entry_id, offset, status):
    r = cal_client.post(f"/calendar/defer/{entry_id}", data={"offset": offset})
    assert r.status_code == status
    assert 'class="notice error"' in r.text
    assert hb.maintenance["mnt-oil"].scheduled_date == date(2027, 3, 14)
