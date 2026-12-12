"""Extract maintenance tasks for an item: retrieve maintenance chunks, then ask the LLM."""

from __future__ import annotations

import math
from collections.abc import Sequence

from companion.llm.base import LLM, Message
from companion.maintenance.prompts import RETRIEVAL_QUERIES, SYSTEM_PROMPT, build_user_prompt
from companion.maintenance.schema import ExtractedTask, ExtractionResult
from companion.retrieval.base import Chunk, Retriever

#: Chunks per retrieval query, and the most chunks sent to the LLM in total.
K_PER_QUERY = 6
MAX_CHUNKS = 24
MAX_TOKENS = 8192


async def gather_chunks(
    retriever: Retriever,
    item_id: str,
    *,
    queries: Sequence[str] = RETRIEVAL_QUERIES,
    k: int = K_PER_QUERY,
    limit: int = MAX_CHUNKS,
) -> list[Chunk]:
    """Maintenance-related chunks of the item's manuals, deduplicated, best first."""
    best: dict[tuple[str, int | None, str], Chunk] = {}
    for q in queries:
        for c in await retriever.search(q, item_id=item_id, k=k):
            key = (c.attachment_id, c.page, c.text)
            if key not in best or c.score > best[key].score:
                best[key] = c
    chunks = sorted(best.values(), key=lambda c: c.score, reverse=True)[:limit]
    # Present them in manual order so tables split across chunks read naturally.
    return sorted(chunks, key=lambda c: (c.attachment_id, c.page or 0))


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def clean_tasks(tasks: Sequence[ExtractedTask], chunks: Sequence[Chunk]) -> list[ExtractedTask]:
    """Drop invalid or duplicate tasks and citations that point outside the given chunks."""
    known_pages: dict[str, set[int | None]] = {}
    for c in chunks:
        known_pages.setdefault(c.attachment_id, set()).add(c.page)
    seen: set[tuple[str, float, str]] = set()
    out = []
    for t in tasks:
        name = t.task.strip()
        if not name or not math.isfinite(t.interval_value) or t.interval_value <= 0:
            continue
        key = (_norm(name), t.interval_value, t.interval_unit)
        if key in seen:
            continue
        seen.add(key)
        update: dict = {"task": name}
        if t.attachment_id not in known_pages:
            # A made-up source is worse than none; the reviewer sees the task without a citation.
            update |= {"attachment_id": "", "page": None}
        out.append(t.model_copy(update=update))
    return out


async def extract_tasks(
    retriever: Retriever, llm: LLM, item_id: str, item_name: str
) -> list[ExtractedTask]:
    """Proposed maintenance tasks for one item; empty without maintenance content (no LLM call)."""
    chunks = await gather_chunks(retriever, item_id)
    if not chunks:
        return []
    result = await llm.structured(
        [Message(role="user", content=build_user_prompt(item_name, chunks))],
        ExtractionResult,
        system=SYSTEM_PROMPT,
        max_tokens=MAX_TOKENS,
    )
    return clean_tasks(result.tasks, chunks)
