"""Section-aware chunking with page provenance.

Rules:
- Text accumulates under the current heading path ("Maintenance > Engine oil") and is cut at
  every heading, at every page break (so each chunk has exactly one page to cite) and at
  ``max_chars`` (on a sentence or word boundary where possible).
- Each table is its own chunk (markdown). A table larger than ``max_chars`` is split by rows,
  repeating its header row in every part.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from companion.ingest.parse import Element, ElementKind

SECTION_SEPARATOR = " > "


@dataclass(frozen=True)
class ChunkDraft:
    text: str
    page: int
    section: str
    kind: ElementKind

    @property
    def embedding_text(self) -> str:
        """What gets embedded: the section path gives short chunks and tables their context."""
        return f"{self.section}\n\n{self.text}" if self.section else self.text

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.page}\x00{self.section}\x00{self.text}".encode()).hexdigest()


def chunk_elements(elements: list[Element], *, max_chars: int = 1500) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    headings: list[tuple[int, str]] = []  # (level, text) stack
    buffer: list[str] = []
    buffer_page = 0

    def section() -> str:
        return SECTION_SEPARATOR.join(text for _, text in headings)

    def flush() -> None:
        nonlocal buffer
        if buffer:
            for part in _split_text("\n\n".join(buffer), max_chars):
                chunks.append(ChunkDraft(part, buffer_page, section(), "text"))
        buffer = []

    for el in elements:
        if el.kind == "heading":
            flush()
            while headings and headings[-1][0] >= el.level:
                headings.pop()
            headings.append((el.level, el.text))
        elif el.kind == "table":
            flush()
            for part in _split_table(el.text, max_chars):
                chunks.append(ChunkDraft(part, el.page, section(), "table"))
        else:
            if buffer and el.page != buffer_page:
                flush()
            if not buffer:
                buffer_page = el.page
            buffer.append(el.text)
    flush()
    return chunks


def _split_text(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    while len(text) > max_chars:
        window = text[:max_chars]
        cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("; "))
        if cut < max_chars // 2:
            cut = window.rfind(" ")
        if cut < max_chars // 2:
            cut = max_chars - 1
        parts.append(text[: cut + 1].strip())
        text = text[cut + 1 :].strip()
    if text.strip():
        parts.append(text.strip())
    return parts


_SEPARATOR_ROW = re.compile(r"^\|?\s*:?-{3,}")


def _split_table(markdown: str, max_chars: int) -> list[str]:
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.splitlines()
    header_len = 2 if len(lines) > 1 and _SEPARATOR_ROW.match(lines[1]) else 0
    header, rows = lines[:header_len], lines[header_len:]
    parts: list[str] = []
    current: list[str] = []
    size = sum(len(h) + 1 for h in header)
    for row in rows:
        if current and size + len(row) + 1 > max_chars:
            parts.append("\n".join(header + current))
            current, size = [], sum(len(h) + 1 for h in header)
        current.append(row)
        size += len(row) + 1
    if current:
        parts.append("\n".join(header + current))
    return parts
