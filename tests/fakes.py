"""In-memory fakes of the companion's protocols, for tests and for features built before
the real implementations exist.

- ``FakeHomebox``  -> ``companion.homebox.HomeboxClient``
- ``FakeIndexer``  -> ``companion.ingest.Indexer`` (records every call in ``calls``)
- ``FakeRetriever``-> ``companion.retrieval.Retriever`` (keyword overlap over given chunks)
- ``FakeLLM``      -> ``companion.llm.LLM`` (canned replies; records prompts in ``calls``)
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from companion.homebox.models import Attachment, Item, MaintenanceEntry, MaintenanceEntryIn
from companion.llm.base import Message
from companion.retrieval.base import Chunk

T = TypeVar("T", bound=BaseModel)
_ids = itertools.count(1)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{next(_ids)}"


@dataclass
class FakeHomebox:
    """Items, attachments (with bytes) and maintenance entries held in dicts.

    Seed it with ``add_item`` / ``add_attachment`` or by filling the dicts directly.
    """

    items: dict[str, Item] = field(default_factory=dict)
    attachments: dict[str, Attachment] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    maintenance: dict[str, MaintenanceEntry] = field(default_factory=dict)

    # --- seeding helpers -------------------------------------------------------------------

    def add_item(self, name: str, **fields) -> Item:
        item = Item(id=fields.pop("id", None) or _new_id("item"), name=name, **fields)
        self.items[item.id] = item
        return item

    def add_attachment(
        self, item_id: str, title: str, data: bytes = b"%PDF-1.4\n", **fields
    ) -> Attachment:
        fields.setdefault("type", "manual")
        fields.setdefault("mime_type", "application/pdf")
        fields.setdefault("fingerprint", hashlib.sha256(data).hexdigest())
        att = Attachment(
            id=fields.pop("id", None) or _new_id("att"), item_id=item_id, title=title, **fields
        )
        self.attachments[att.id] = att
        self.files[att.id] = data
        return att

    # --- HomeboxClient ---------------------------------------------------------------------

    async def list_items(self, query: str | None = None) -> list[Item]:
        items = list(self.items.values())
        if query:
            q = query.lower()
            items = [i for i in items if q in i.name.lower() or q in i.description.lower()]
        return items

    async def get_item(self, item_id: str) -> Item:
        return self.items[item_id]

    async def list_attachments(self, item_id: str) -> list[Attachment]:
        self.items[item_id]  # noqa: B018 - KeyError for unknown items
        return [a for a in self.attachments.values() if a.item_id == item_id]

    async def download_attachment(self, item_id: str, attachment_id: str, dest: Path) -> Path:
        att = self.attachments[attachment_id]
        if att.item_id != item_id:
            raise KeyError(attachment_id)
        dest.write_bytes(self.files[attachment_id])
        return dest

    async def upload_attachment(
        self, item_id: str, path: Path, *, title: str, type: str = "manual"
    ) -> Attachment:
        self.items[item_id]  # noqa: B018
        return self.add_attachment(item_id, title, path.read_bytes(), type=type)

    async def list_maintenance(self, item_id: str) -> list[MaintenanceEntry]:
        self.items[item_id]  # noqa: B018
        return [m for m in self.maintenance.values() if m.item_id == item_id]

    async def create_maintenance(self, item_id: str, entry: MaintenanceEntryIn) -> MaintenanceEntry:
        self.items[item_id]  # noqa: B018
        created = MaintenanceEntry(id=_new_id("mnt"), item_id=item_id, **entry.model_dump())
        self.maintenance[created.id] = created
        return created

    async def update_maintenance(
        self, entry_id: str, entry: MaintenanceEntryIn
    ) -> MaintenanceEntry:
        old = self.maintenance[entry_id]
        updated = MaintenanceEntry(id=old.id, item_id=old.item_id, **entry.model_dump())
        self.maintenance[entry_id] = updated
        return updated

    async def append_item_notes(self, item_id: str, text: str) -> Item:
        item = self.items[item_id]
        text = text.strip()
        if text:
            notes = item.notes.rstrip()
            item = item.model_copy(update={"notes": f"{notes}\n{text}" if notes else text})
            self.items[item_id] = item
        return item

    async def get_item_by_asset_id(self, asset_id: str) -> Item | None:
        want = asset_id.replace("-", "")
        return next(
            (i for i in self.items.values() if (i.asset_id or "").replace("-", "") == want), None
        )

    async def list_scheduled_maintenance(self) -> list[MaintenanceEntry]:
        today = date.today()
        entries = [
            m
            for m in self.maintenance.values()
            if m.completed_date is None or m.completed_date > today
        ]
        return sorted(entries, key=lambda m: (m.scheduled_date or date.max, m.name))

    async def complete_maintenance(
        self, entry_id: str, completed: date | None = None
    ) -> MaintenanceEntry:
        old = self.maintenance[entry_id]
        done = old.model_copy(update={"completed_date": completed or date.today()})
        self.maintenance[entry_id] = done
        return done

    async def delete_maintenance(self, entry_id: str) -> None:
        del self.maintenance[entry_id]

    # --- test helpers ----------------------------------------------------------------------

    def remove_attachment(self, attachment_id: str) -> None:
        """Delete an attachment as a Homebox user would."""
        del self.attachments[attachment_id]
        self.files.pop(attachment_id, None)


@dataclass
class IndexCall:
    attachment_id: str
    item_id: str | None
    pdf_path: Path
    metadata: dict[str, str]


@dataclass
class FakeIndexer:
    """Records ``index`` calls (``calls``) and ``delete`` calls (``deleted``).
    Set ``fail_with`` to make ``index`` raise."""

    calls: list[IndexCall] = field(default_factory=list)
    indexed: dict[str, str] = field(default_factory=dict)  # attachment_id -> content_hash
    fail_with: Exception | None = None
    #: attachment ids passed to ``delete``, in order.
    deleted: list[str] = field(default_factory=list)

    async def index(
        self, attachment_id: str, item_id: str | None, pdf_path: Path, metadata: dict[str, str]
    ) -> None:
        self.calls.append(IndexCall(attachment_id, item_id, pdf_path, dict(metadata)))
        if self.fail_with is not None:
            raise self.fail_with
        self.indexed[attachment_id] = metadata["content_hash"]

    async def delete(self, attachment_id: str) -> None:
        self.deleted.append(attachment_id)
        self.indexed.pop(attachment_id, None)

    async def is_indexed(self, content_hash: str) -> bool:
        return content_hash in self.indexed.values()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class FakeRetriever:
    """Scores ``chunks`` by word overlap with the query; zero-overlap chunks are dropped."""

    chunks: list[Chunk] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)

    async def search(self, query: str, *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        self.queries.append(query)
        q = _words(query)
        scored = []
        for c in self.chunks:
            if item_id is not None and c.item_id != item_id:
                continue
            overlap = len(q & _words(c.text))
            if overlap:
                scored.append(c.model_copy(update={"score": float(overlap)}))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:k]


@dataclass
class FakeLLM:
    """Returns ``reply`` (or the next of ``replies``); ``structured`` returns
    ``structured_result`` or validates ``reply`` as JSON."""

    reply: str = "fake answer"
    replies: list[str] = field(default_factory=list)
    structured_result: BaseModel | None = None
    calls: list[tuple[str | None, list[Message]]] = field(default_factory=list)

    def _next(self) -> str:
        return self.replies.pop(0) if self.replies else self.reply

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        self.calls.append((system, list(messages)))
        return self._next()

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        self.calls.append((system, list(messages)))
        for word in re.findall(r"\S+\s*", self._next()):
            yield word

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        self.calls.append((system, list(messages)))
        if self.structured_result is not None:
            return schema.model_validate(self.structured_result.model_dump())
        return schema.model_validate_json(self._next())
