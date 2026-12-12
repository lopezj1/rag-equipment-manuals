"""Move a scheduled maintenance entry in Homebox by an offset and log it in its notes."""

from __future__ import annotations

from datetime import date

from companion.calendar.offsets import Offset, parse_offset
from companion.homebox.client import HomeboxClient
from companion.homebox.models import MaintenanceEntry, MaintenanceEntryIn


class DeferError(ValueError):
    """The entry cannot be deferred (not scheduled, completed, or moved since the link)."""


async def find_entry(
    homebox: HomeboxClient, entry_id: str, item_id: str | None = None
) -> MaintenanceEntry:
    """The entry ``entry_id``, looked up on ``item_id`` or, without it, on every item.

    Raises ``KeyError`` if it does not exist.
    """
    items = [item_id] if item_id else [i.id for i in await homebox.list_items()]
    for iid in items:
        for entry in await homebox.list_maintenance(iid):
            if entry.id == entry_id:
                return entry
    raise KeyError(entry_id)


def deferral_note(offset: Offset, on: date, old: date, new: date) -> str:
    return f"Deferred by {offset} on {on.isoformat()} ({old.isoformat()} -> {new.isoformat()})"


async def defer_entry(
    homebox: HomeboxClient,
    item_id: str | None,
    entry_id: str,
    offset: str | Offset,
    *,
    today: date | None = None,
    expected_date: date | None = None,
) -> MaintenanceEntry:
    """Move the entry's ``scheduled_date`` by ``offset`` and append a line to its description.

    ``today`` is the date written in the note (callers pass it in the configured time zone).
    With ``expected_date``, the entry must still be scheduled on that date: a signed link
    therefore defers at most once. Raises ``KeyError`` (unknown entry), ``ValueError`` (bad
    offset) or ``DeferError``.
    """
    off = offset if isinstance(offset, Offset) else parse_offset(offset)
    entry = await find_entry(homebox, entry_id, item_id)
    if entry.completed_date is not None:
        raise DeferError("this maintenance is already completed")
    if entry.scheduled_date is None:
        raise DeferError("this maintenance has no scheduled date")
    if expected_date is not None and entry.scheduled_date != expected_date:
        raise DeferError(
            f"this maintenance has moved to {entry.scheduled_date.isoformat()} since the link "
            "was made"
        )

    old = entry.scheduled_date
    new = off.apply(old)
    note = deferral_note(off, today or date.today(), old, new)
    description = f"{entry.description.rstrip()}\n{note}" if entry.description.strip() else note
    update = MaintenanceEntryIn(
        name=entry.name,
        description=description,
        scheduled_date=new,
        completed_date=entry.completed_date,
        cost=entry.cost,
    )
    return await homebox.update_maintenance(entry.id, update)
