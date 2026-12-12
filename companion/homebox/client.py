"""The ``HomeboxClient`` protocol: everything the companion asks of Homebox."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Protocol, runtime_checkable

from companion.homebox.models import Attachment, Item, MaintenanceEntry, MaintenanceEntryIn


@runtime_checkable
class HomeboxClient(Protocol):
    """Async access to a Homebox instance.

    Implementations raise ``KeyError`` for an unknown item, attachment or entry id.
    """

    async def list_items(self, query: str | None = None) -> list[Item]:
        """All items, or those matching a free-text ``query`` (Homebox search semantics)."""
        ...

    async def get_item(self, item_id: str) -> Item:
        """One item by id."""
        ...

    async def list_attachments(self, item_id: str) -> list[Attachment]:
        """Attachments of an item (all types; filter on ``Attachment.type``)."""
        ...

    async def download_attachment(self, item_id: str, attachment_id: str, dest: Path) -> Path:
        """Write the attachment's bytes to ``dest`` and return ``dest``."""
        ...

    async def upload_attachment(
        self, item_id: str, path: Path, *, title: str, type: str = "manual"
    ) -> Attachment:
        """Attach a local file to an item and return the new attachment."""
        ...

    async def list_maintenance(self, item_id: str) -> list[MaintenanceEntry]:
        """Maintenance entries of an item, scheduled and completed."""
        ...

    async def create_maintenance(self, item_id: str, entry: MaintenanceEntryIn) -> MaintenanceEntry:
        """Create a maintenance entry on an item."""
        ...

    async def update_maintenance(
        self, entry_id: str, entry: MaintenanceEntryIn
    ) -> MaintenanceEntry:
        """Replace the fields of an existing maintenance entry."""
        ...

    # --- added in #3 (additive) ------------------------------------------------------------

    async def get_item_by_asset_id(self, asset_id: str) -> Item | None:
        """The item with this asset id (``"000-123"``; the dash is optional), or ``None``."""
        ...

    async def list_scheduled_maintenance(self) -> list[MaintenanceEntry]:
        """Not yet completed entries of all items, by ``scheduled_date`` ascending.

        Homebox counts an entry as scheduled while ``completed_date`` is empty or in the future.
        """
        ...

    async def complete_maintenance(
        self, entry_id: str, completed: date | None = None
    ) -> MaintenanceEntry:
        """Mark an entry done on ``completed`` (default today), keeping its other fields.

        Homebox has no recurrence: creating the next entry is the caller's job.
        """
        ...

    async def delete_maintenance(self, entry_id: str) -> None:
        """Delete a maintenance entry."""
        ...

    async def append_item_notes(self, item_id: str, text: str) -> Item:
        """Append a line to the item's notes (e.g. a manual's source URL) and return the item.

        Other item fields are kept as they are.
        """
        ...
