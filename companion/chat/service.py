"""Answer a question about equipment: resolve the item, retrieve, then stream a cited answer.

Flow for one question:

1. The route resolves the item (``ItemResolver``): explicit choice, a name in the question, or
   the conversation's item; ambiguous names are sent back to the user as a choice.
2. Retrieval is scoped to the item's manuals first and falls back to all manuals.
3. The item's facts and maintenance history from Homebox go into a cached system block.
4. A ``GroundedLLM`` (Claude) gets the chunks as citable ``search_result`` blocks; any other
   ``LLM`` gets numbered excerpts and is asked to cite them as ``[n]``.
5. Citations become numbered markers in the text plus links to
   ``/manuals/{attachment_id}.pdf#page=N`` with the manual's name.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from companion.chat.items import ItemResolver, item_facts
from companion.chat.sessions import ChatSessions
from companion.homebox.client import HomeboxClient
from companion.homebox.models import Item
from companion.llm.base import LLM, Message
from companion.llm.grounded import (
    Cited,
    FellBack,
    GroundedLLM,
    LLMRefusalError,
    Refused,
    Source,
    TextDelta,
)
from companion.retrieval.base import Chunk, Retriever

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You answer questions about the user's own equipment (tractors, mowers, generators, \
appliances and the like) using excerpts from its manuals and, when given, facts about the \
item from the user's Homebox inventory.

- Base specifications, quantities, part numbers, intervals and procedures only on the manual \
excerpts, and give numbers and units exactly as written.
- Use the item facts and maintenance history for questions about this particular unit, such \
as its model, serial number or when a service was last done.
- If an excerpt is for a different model than the item, say so.
- If the excerpts do not contain the answer, say so plainly instead of guessing.
- Be brief and practical: the answer is read on a phone next to the machine. Plain text, \
short paragraphs or a short list, no headings."""

PLAIN_CITATION_RULE = """
- The excerpts are numbered. After each statement taken from an excerpt, cite it as [n]."""

NO_CONTEXT_ANSWER = "I could not find anything about that in the indexed manuals."
REFUSAL_ANSWER = (
    "The model declined to answer this question. Try rephrasing it, or open the manual directly."
)

_MARKER = re.compile(r"\[(\d{1,2})\]")


class SourceRef(BaseModel):
    """A cited manual page, numbered as in the answer's ``[n]`` markers."""

    number: int
    attachment_id: str
    page: int | None = None
    title: str

    @property
    def url(self) -> str:
        return manual_url(self.attachment_id, self.page)


def manual_url(attachment_id: str, page: int | None = None) -> str:
    """Link to a manual PDF (served by #4's ``/manuals`` route), opened at ``page``."""
    return f"/manuals/{attachment_id}.pdf" + (f"#page={page}" if page else "")


class Answer(BaseModel):
    text: str
    chunks: list[Chunk] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    item: Item | None = None
    #: ``item``: from the item's manuals; ``all``: fell back to all manuals; ``none``: no chunks.
    scope: Literal["item", "all", "none"] = "none"
    refused: bool = False
    notice: str | None = None


@dataclass
class Delta:
    """Streamed answer text (including ``[n]`` markers)."""

    text: str


@dataclass
class Final:
    answer: Answer


ChatEvent = Delta | Final


@dataclass
class _Prepared:
    question: str
    item: Item | None
    chunks: list[Chunk]
    scope: Literal["item", "all", "none"]
    titles: list[str]
    context: str | None
    notice: str | None = None
    sources: list[Source] = field(default_factory=list)


def build_prompt(question: str, chunks: list[Chunk], titles: list[str] | None = None) -> str:
    """Plain-text prompt with numbered excerpts, for LLMs without native citations."""
    parts = []
    for i, c in enumerate(chunks, 1):
        title = titles[i - 1] if titles else c.attachment_id
        where = title + (f", page {c.page}" if c.page else "")
        parts.append(f'<excerpt index="{i}" source="{where}">\n{c.text}\n</excerpt>')
    return "\n\n".join(parts) + f"\n\nQuestion: {question}"


def strip_markers(text: str) -> str:
    return re.sub(r"\s?\[\d{1,2}\]", "", text)


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        homebox: HomeboxClient | None = None,
        *,
        k: int = 5,
        max_tokens: int = 16000,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.homebox = homebox
        self.k = k
        self.max_tokens = max_tokens
        self.items = ItemResolver(homebox)
        self.sessions = ChatSessions()

    # --- preparation ---------------------------------------------------------------------

    async def _retrieve(self, question: str, item: Item | None) -> tuple[list[Chunk], str]:
        if item is not None:
            chunks = await self.retriever.search(question, item_id=item.id, k=self.k)
            if chunks:
                return chunks, "item"
        chunks = await self.retriever.search(question, k=self.k)
        return chunks, ("all" if chunks else "none")

    async def _titles(self, chunks: list[Chunk]) -> list[str]:
        """Manual names: from chunk metadata, else from the item's Homebox attachments."""
        known: dict[str, str] = {}
        for item_id in {c.item_id for c in chunks if c.item_id}:
            if self.homebox is None:
                break
            try:
                for att in await self.homebox.list_attachments(item_id):
                    known[att.id] = att.title
            except Exception:  # noqa: BLE001 - a missing title must not break the answer
                log.warning("could not list attachments of %s", item_id, exc_info=True)
        return [
            c.metadata.get("title")
            or known.get(c.attachment_id)
            or c.metadata.get("filename")
            or c.attachment_id
            for c in chunks
        ]

    async def _context(self, item: Item | None) -> str | None:
        if item is None:
            return None
        maintenance = []
        if self.homebox is not None:
            try:
                maintenance = await self.homebox.list_maintenance(item.id)
            except Exception:  # noqa: BLE001
                log.warning("could not load maintenance of %s", item.id, exc_info=True)
        return item_facts(item, maintenance)

    async def _prepare(self, question: str, item: Item | None) -> _Prepared:
        chunks, scope = await self._retrieve(question, item)
        titles = await self._titles(chunks)
        notice = None
        if item is not None and scope == "all":
            notice = (
                f"Nothing matched in the manuals of {item.name}; "
                "these sources come from all manuals."
            )
        sources = [
            Source(url=manual_url(c.attachment_id, c.page), title=t, text=c.text)
            for c, t in zip(chunks, titles, strict=True)
        ]
        return _Prepared(
            question=question,
            item=item,
            chunks=chunks,
            scope=scope,
            titles=titles,
            context=await self._context(item),
            notice=notice,
            sources=sources,
        )

    # --- answering -----------------------------------------------------------------------

    async def stream(
        self,
        question: str,
        *,
        item: Item | None = None,
        history: list[Message] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        """Stream the answer as ``Delta`` events, then one ``Final`` with the full ``Answer``."""
        p = await self._prepare(question, item)
        base = {"chunks": p.chunks, "item": item, "scope": p.scope, "notice": p.notice}
        if not p.chunks and item is None:
            yield Final(Answer(text=NO_CONTEXT_ANSWER, **base))
            return

        text: list[str] = []
        numbers: dict[int, int] = {}  # source index -> citation number
        refused = False

        if isinstance(self.llm, GroundedLLM):
            messages = [*(history or []), Message(role="user", content=question)]
            async for ev in self.llm.stream_grounded(
                messages,
                p.sources,
                system=SYSTEM_PROMPT,
                context=p.context,
                max_tokens=self.max_tokens,
            ):
                if isinstance(ev, TextDelta):
                    text.append(ev.text)
                    yield Delta(ev.text)
                elif isinstance(ev, Cited):
                    n = numbers.setdefault(ev.index, len(numbers) + 1)
                    marker = f"[{n}]"
                    text.append(marker)
                    yield Delta(marker)
                elif isinstance(ev, Refused):
                    log.warning("chat refused (category=%s)", ev.category)
                    refused = True
                elif isinstance(ev, FellBack):
                    log.info("chat answer continued on fallback model %s", ev.model)
        else:
            system = SYSTEM_PROMPT + PLAIN_CITATION_RULE
            if p.context:
                system += "\n\n" + p.context
            prompt = build_prompt(question, p.chunks, p.titles) if p.chunks else question
            messages = [*(history or []), Message(role="user", content=prompt)]
            try:
                async for d in self.llm.stream(messages, system=system, max_tokens=self.max_tokens):
                    text.append(d)
                    yield Delta(d)
            except LLMRefusalError as e:
                log.warning("chat refused (category=%s)", e.category)
                refused = True
            if not refused:
                cited = [int(m) - 1 for m in _MARKER.findall("".join(text))]
                cited = [i for i in dict.fromkeys(cited) if 0 <= i < len(p.chunks)]
                # Excerpt numbers are kept as written; uncited answers list every excerpt.
                numbers = {i: i + 1 for i in (cited or range(len(p.chunks)))}

        if refused:
            yield Final(Answer(text=REFUSAL_ANSWER, refused=True, **base))
            return
        sources = [
            SourceRef(
                number=n,
                attachment_id=p.chunks[i].attachment_id,
                page=p.chunks[i].page,
                title=p.titles[i],
            )
            for i, n in sorted(numbers.items(), key=lambda kv: kv[1])
        ]
        yield Final(Answer(text="".join(text).strip(), sources=sources, **base))

    async def answer(
        self,
        question: str,
        *,
        item_id: str | None = None,
        history: list[Message] | None = None,
    ) -> Answer:
        """Non-streaming convenience: resolve ``item_id`` and return the final answer."""
        item = await self.items.get(item_id) if item_id else None
        final = None
        async for ev in self.stream(question, item=item, history=history):
            if isinstance(ev, Final):
                final = ev.answer
        assert final is not None
        return final
