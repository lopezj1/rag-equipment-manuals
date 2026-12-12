"""The ``VCALENDAR`` of all scheduled (not completed) Homebox maintenance."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import quote, urlencode

from icalendar import Calendar, Event

from companion.calendar import links
from companion.calendar.offsets import PRESETS
from companion.config import CalendarSettings
from companion.homebox.client import HomeboxClient
from companion.homebox.models import Item, MaintenanceEntry

PRODID = "-//Homebox companion//Maintenance calendar//EN"
CALNAME = "Homebox maintenance"
UID_DOMAIN = "homebox-companion"
#: Concurrent ``list_maintenance`` calls while collecting entries.
_CONCURRENCY = 8


@dataclass(frozen=True)
class ScheduledEntry:
    item: Item
    entry: MaintenanceEntry


async def scheduled_entries(homebox: HomeboxClient) -> list[ScheduledEntry]:
    """Every entry with a ``scheduled_date`` and no ``completed_date``, sorted by date."""
    items = await homebox.list_items()
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def entries_of(item: Item) -> list[ScheduledEntry]:
        async with sem:
            entries = await homebox.list_maintenance(item.id)
        return [
            ScheduledEntry(item, e)
            for e in entries
            if e.scheduled_date is not None and e.completed_date is None
        ]

    found = [s for chunk in await asyncio.gather(*map(entries_of, items)) for s in chunk]
    found.sort(key=lambda s: (s.entry.scheduled_date, s.item.name, s.entry.name))
    return found


def item_url(base: str, item: Item) -> str:
    return f"{base.rstrip('/')}/item/{quote(item.asset_id or item.id, safe='')}"


def defer_url(base: str, token: str) -> str:
    return f"{base.rstrip('/')}/calendar/defer?{urlencode({'t': token})}"


def _description(
    s: ScheduledEntry, settings: CalendarSettings, base: str, item_base: str, now: datetime
) -> str:
    parts = []
    if s.entry.description.strip():
        parts.append(s.entry.description.strip())
    parts.append(f"Item: {item_url(item_base, s.item)}")
    secret = settings.defer_secret.get_secret_value()
    if secret:
        lines = ["Defer:"]
        for offset, label in PRESETS.items():
            token = links.sign(
                secret,
                entry_id=s.entry.id,
                item_id=s.item.id,
                offset=offset,
                scheduled_date=s.entry.scheduled_date,
                ttl_seconds=settings.defer_link_ttl_days * 86400,
                now=now.timestamp(),
            )
            lines.append(f"{label}: {defer_url(base, token)}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_calendar(
    entries: list[ScheduledEntry],
    settings: CalendarSettings,
    *,
    base_url: str,
    now: datetime | None = None,
) -> Calendar:
    """All-day events, one per entry. ``base_url`` is the origin used for links when
    ``settings.public_base_url`` is empty."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    base = settings.public_base_url or base_url
    item_base = settings.item_base_url or base

    cal = Calendar()
    cal.add("prodid", PRODID)
    cal.add("version", "2.0")
    cal.add("calscale", "GREGORIAN")
    cal.add("method", "PUBLISH")
    cal.add("x-wr-calname", CALNAME)
    cal.add("x-wr-timezone", settings.timezone)
    # Hints only: Google Calendar ignores them and refreshes on its own schedule.
    cal.add("refresh-interval", timedelta(hours=1), parameters={"VALUE": "DURATION"})
    cal.add("x-published-ttl", "PT1H")

    for s in entries:
        day = s.entry.scheduled_date
        ev = Event()
        ev.add("uid", f"{s.entry.id}@{UID_DOMAIN}")
        ev.add("dtstamp", now)
        ev.add("dtstart", day)
        ev.add("dtend", day + timedelta(days=1))
        ev.add("summary", f"{s.entry.name} — {s.item.name}")
        if s.item.location:
            ev.add("location", s.item.location)
        ev.add("description", _description(s, settings, base, item_base, now))
        ev.add("url", item_url(item_base, s.item))
        ev.add("transp", "TRANSPARENT")
        cal.add_component(ev)
    return cal
