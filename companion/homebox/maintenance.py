"""Maintenance helpers shared by the maintenance (#6) and calendar (#7) features.

Homebox stores maintenance as plain entries (no recurrence, no notes field, full-replace
updates; see ``docs/homebox-api.md``), so these helpers always send every field back.
"""

from __future__ import annotations

from datetime import date

from companion.homebox.client import HomeboxClient
from companion.homebox.models import MaintenanceEntry, MaintenanceEntryIn


def as_input(entry: MaintenanceEntry, **changes) -> MaintenanceEntryIn:
    """The writable fields of ``entry`` with ``changes`` applied."""
    fields = entry.model_dump(include=set(MaintenanceEntryIn.model_fields))
    return MaintenanceEntryIn(**{**fields, **changes})


def is_scheduled(entry: MaintenanceEntry, today: date | None = None) -> bool:
    """Homebox semantics: scheduled while not completed, or completed in the future."""
    today = today or date.today()
    return entry.completed_date is None or entry.completed_date > today


async def list_scheduled(homebox: HomeboxClient) -> list[MaintenanceEntry]:
    """Scheduled entries of all items, earliest ``scheduled_date`` first (undated last)."""
    entries = await homebox.list_scheduled_maintenance()
    return sorted(entries, key=lambda e: (e.scheduled_date or date.max, e.name, e.id))


async def reschedule(
    homebox: HomeboxClient, entry: MaintenanceEntry, new_date: date
) -> MaintenanceEntry:
    """Move ``entry`` to ``new_date``, keeping everything else."""
    return await homebox.update_maintenance(entry.id, as_input(entry, scheduled_date=new_date))


async def append_note(
    homebox: HomeboxClient, entry: MaintenanceEntry, note: str
) -> MaintenanceEntry:
    """Add a line to the entry's description (Homebox has no separate notes field)."""
    note = note.strip()
    if not note:
        return entry
    description = f"{entry.description.rstrip()}\n{note}" if entry.description.strip() else note
    return await homebox.update_maintenance(entry.id, as_input(entry, description=description))
