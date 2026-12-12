"""Template context for the item-page partials owned by #8.

``item.html`` (owned by #5) includes ``partials/next_maintenance.html`` and
``partials/item_actions.html``. They read these variables; #5's ``/item/{asset_id}`` route
can build all of them except ``item`` with one call::

    from companion.labels.context import item_page_context

    ctx = {"item": item, **await item_page_context(item, services.homebox, services.settings)}

| Variable              | Type                         | Used by           |
|-----------------------|------------------------------|-------------------|
| ``item``              | ``Item`` (required)          | both              |
| ``next_entry``        | ``MaintenanceEntry | None``  | next_maintenance  |
| ``next_entry_overdue``| ``bool``                     | next_maintenance  |
| ``manual_url``        | ``str | None``               | item_actions      |
| ``homebox_item_url``  | ``str | None``               | item_actions      |
| ``label_url``         | ``str | None``               | item_actions      |
| ``quick_questions``   | ``list[QuickQuestion]``      | item_actions      |

Every variable but ``item`` is optional in the templates: a missing one hides its part.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import urlencode

from companion.config import Settings
from companion.homebox.client import HomeboxClient
from companion.homebox.models import Attachment, Item, MaintenanceEntry
from companion.labels.urls import homebox_item_url, manual_url

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuickQuestion:
    label: str
    question: str


#: Quick-question buttons on the item page; ``{name}`` is the item name.
QUICK_QUESTIONS = [
    ("Oil", "What oil does the {name} take, and how much?"),
    ("Filters", "Which filters does the {name} use (part numbers), and when do I replace them?"),
    ("Belts", "Which belts does the {name} use (part numbers), and how do I check them?"),
]


def quick_questions(item: Item) -> list[QuickQuestion]:
    return [QuickQuestion(label, q.format(name=item.name)) for label, q in QUICK_QUESTIONS]


def next_scheduled(entries: Iterable[MaintenanceEntry]) -> MaintenanceEntry | None:
    """The earliest scheduled entry that is not completed yet (overdue ones included)."""
    open_entries = [e for e in entries if e.scheduled_date and not e.completed_date]
    return min(open_entries, key=lambda e: e.scheduled_date, default=None)


def pick_manual(attachments: Iterable[Attachment]) -> Attachment | None:
    """The item's manual: the primary ``manual`` attachment, else the first one."""
    manuals = [a for a in attachments if a.type == "manual"]
    return next((a for a in manuals if a.primary), manuals[0] if manuals else None)


def label_page_url(item: Item) -> str | None:
    """The label picker with this item preselected."""
    return f"/labels?{urlencode({'asset_id': item.asset_id})}" if item.asset_id else None


async def item_page_context(
    item: Item,
    homebox: HomeboxClient | None,
    settings: Settings,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Everything the two partials need besides ``item``. Homebox errors hide that part."""
    today = today or date.today()
    entry = attachment = None
    if homebox is not None:
        try:
            entry = next_scheduled(await homebox.list_maintenance(item.id))
        except Exception:
            log.exception("could not load maintenance for item %s", item.id)
        try:
            attachment = pick_manual(await homebox.list_attachments(item.id))
        except Exception:
            log.exception("could not load attachments for item %s", item.id)
    return {
        "next_entry": entry,
        "next_entry_overdue": bool(entry and entry.scheduled_date < today),
        "manual_url": manual_url(attachment.id) if attachment else None,
        "homebox_item_url": homebox_item_url(settings.labels.homebox_public_url, item.id),
        "label_url": label_page_url(item),
        "quick_questions": quick_questions(item),
    }
