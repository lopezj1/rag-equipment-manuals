"""Domain models for the Homebox objects the companion uses.

They mirror the subset of the Homebox API (v0.27) that later features need. Field names are
snake_case; the #3 client maps the API's camelCase onto them. Ids are Homebox UUID strings.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class Item(BaseModel):
    """An inventory item (a piece of equipment)."""

    id: str
    name: str
    description: str = ""
    #: Homebox asset id, e.g. ``"000-123"``; printed on Homebox labels and used in QR URLs.
    asset_id: str | None = None
    location: str | None = None
    labels: list[str] = Field(default_factory=list)
    manufacturer: str | None = None
    model_number: str | None = None
    serial_number: str | None = None
    #: Free-text notes of the item (Homebox ``notes``); e.g. where a manual was found.
    notes: str = ""


class Attachment(BaseModel):
    """A file attached to an item. Manuals are attachments with ``type == "manual"``."""

    id: str
    item_id: str
    title: str
    #: Homebox attachment type: ``manual``, ``photo``, ``warranty``, ``receipt``, ``attachment``.
    type: str = "attachment"
    mime_type: str | None = None
    primary: bool = False
    #: Changes exactly when the file's bytes change (Homebox: the content-addressed storage
    #: path). ``None`` when unknown; the sync then compares content hashes after download.
    fingerprint: str | None = None


class MaintenanceEntryIn(BaseModel):
    """Fields to create or update a maintenance entry."""

    name: str
    description: str = ""
    scheduled_date: date | None = None
    completed_date: date | None = None
    cost: float | None = None


class MaintenanceEntry(MaintenanceEntryIn):
    """A maintenance entry stored in Homebox (scheduled or completed)."""

    id: str
    item_id: str
