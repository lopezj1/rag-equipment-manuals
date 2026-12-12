"""Which item is the question about? Fuzzy matching of item names against the question.

"what oil does my tractor take?" -> the one item whose name contains "tractor". Two tractors
-> ambiguous, and the UI asks which one. Matching is token based and forgiving about
plurals and small typos ("mowers", "tracter").
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from companion.homebox.client import HomeboxClient
from companion.homebox.models import Item, MaintenanceEntry

#: Words that say nothing about which item is meant.
_STOP = {
    "and", "the", "for", "with", "my", "our", "your", "what", "which", "how", "when", "does",
    "did", "take", "use", "need", "needs", "should", "can", "this", "that", "its", "new", "old",
    "manual", "owner", "owners", "series", "model", "inch", "small", "large", "big",
}  # fmt: skip


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _stem(word: str) -> str:
    for suffix in ("ies", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _key_tokens(text: str) -> set[str]:
    return {_stem(t) for t in _tokens(text) if len(t) >= 3 and t not in _STOP}


def _similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) < 5 or len(b) < 5 or not a.isalpha() or not b.isalpha():
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.83


def match_score(question: str, item: Item) -> float:
    """How strongly ``question`` refers to ``item`` (0 = not at all)."""
    q_raw = set(_tokens(question))
    q = {_stem(t) for t in q_raw}
    score = 0.0
    if item.asset_id and item.asset_id.lower() in q_raw:
        score += 10
    name = item.name.lower().strip()
    if len(name) >= 3 and re.search(rf"\b{re.escape(name)}\b", question.lower()):
        score += 3
    for tok in _key_tokens(item.name):
        if tok in q:
            score += 1
        elif any(_similar(tok, w) for w in q):
            score += 0.8
    for extra in (item.manufacturer, item.model_number):
        for tok in _key_tokens(extra or ""):
            if tok in q:
                score += 1
    return score


@dataclass
class Resolution:
    """``item`` when exactly one item matches; ``candidates`` when the user must choose."""

    item: Item | None = None
    candidates: list[Item] = field(default_factory=list)

    @property
    def ambiguous(self) -> bool:
        return self.item is None and len(self.candidates) > 1


class ItemResolver:
    """Resolves questions to Homebox items. Caches the item list for ``ttl`` seconds."""

    def __init__(self, homebox: HomeboxClient | None, *, ttl: float = 60.0) -> None:
        self.homebox = homebox
        self.ttl = ttl
        self._items: list[Item] = []
        self._fetched = 0.0

    async def items(self) -> list[Item]:
        if self.homebox is None:
            return []
        if not self._items or time.monotonic() - self._fetched > self.ttl:
            self._items = sorted(await self.homebox.list_items(), key=lambda i: i.name.lower())
            self._fetched = time.monotonic()
        return self._items

    async def get(self, item_id: str) -> Item | None:
        for item in await self.items():
            if item.id == item_id:
                return item
        if self.homebox is None:
            return None
        try:
            return await self.homebox.get_item(item_id)
        except KeyError:
            return None

    async def by_asset_id(self, asset_id: str) -> Item | None:
        """Item by Homebox asset id (``000-123``; leading zeros optional), else by item id."""
        want = asset_id.strip().lower()
        norm = want.replace("-", "").lstrip("0")
        for item in await self.items():
            if item.asset_id and (
                item.asset_id.lower() == want or item.asset_id.replace("-", "").lstrip("0") == norm
            ):
                return item
        return await self.get(asset_id)

    async def resolve(
        self,
        question: str,
        *,
        item_id: str | None = None,
        current_item_id: str | None = None,
    ) -> Resolution:
        """Explicit choice first, then names in the question, then the conversation's item."""
        if item_id:
            return Resolution(item=await self.get(item_id))
        scored = [(match_score(question, i), i) for i in await self.items()]
        scored = [(s, i) for s, i in scored if s > 0]
        if scored:
            best = max(s for s, _ in scored)
            top = [i for s, i in scored if s >= best - 1e-9]
            if len(top) == 1:
                return Resolution(item=top[0])
            # A follow-up that names the kind of item already being discussed stays on it.
            if current_item_id and any(i.id == current_item_id for i in top):
                return Resolution(item=next(i for i in top if i.id == current_item_id))
            return Resolution(candidates=top)
        if current_item_id:
            return Resolution(item=await self.get(current_item_id))
        return Resolution()


def item_facts(item: Item, maintenance: list[MaintenanceEntry]) -> str:
    """The item block of the prompt: identity facts and maintenance history."""
    lines = [f"Name: {item.name}"]
    purchase_date = getattr(item, "purchase_date", None)  # added by #3 if Homebox has it
    for label, value in (
        ("Asset ID", item.asset_id),
        ("Manufacturer", item.manufacturer),
        ("Model number", item.model_number),
        ("Serial number", item.serial_number),
        ("Purchase date", purchase_date),
        ("Location", item.location),
        ("Labels", ", ".join(item.labels) or None),
        ("Description", item.description or None),
    ):
        if value:
            lines.append(f"{label}: {value}")
    done = sorted(
        (m for m in maintenance if m.completed_date),
        key=lambda m: m.completed_date,
        reverse=True,
    )
    planned = sorted(
        (m for m in maintenance if not m.completed_date and m.scheduled_date),
        key=lambda m: m.scheduled_date,
    )
    history = [_entry(m, f"done {m.completed_date}") for m in done[:15]]
    upcoming = [_entry(m, f"scheduled {m.scheduled_date}") for m in planned[:10]]
    parts = ["<item>\n" + "\n".join(lines) + "\n</item>"]
    parts.append(
        "<maintenance_history>\n"
        + ("\n".join(history) if history else "No completed maintenance recorded.")
        + "\n</maintenance_history>"
    )
    if upcoming:
        parts.append(
            "<scheduled_maintenance>\n" + "\n".join(upcoming) + "\n</scheduled_maintenance>"
        )
    return "The question is about this item from the user's Homebox inventory.\n" + "\n".join(parts)


def _entry(m: MaintenanceEntry, when: str) -> str:
    text = f"- {when}: {m.name}"
    if m.description:
        text += f" ({m.description.strip()})"
    return text
