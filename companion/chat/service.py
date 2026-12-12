"""Retrieve, then answer with the LLM. Stateless: the caller passes any history."""

from __future__ import annotations

from pydantic import BaseModel, Field

from companion.llm.base import LLM, Message
from companion.retrieval.base import Chunk, Retriever

SYSTEM_PROMPT = """\
You answer questions about equipment using excerpts from its manuals.
Use only the excerpts. If they do not contain the answer, say so plainly.
Be brief and practical; give part numbers, quantities and intervals exactly as written."""

NO_CONTEXT_ANSWER = "I could not find anything about that in the indexed manuals."


class Answer(BaseModel):
    text: str
    chunks: list[Chunk] = Field(default_factory=list)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        where = c.attachment_id + (f", page {c.page}" if c.page else "")
        parts.append(f'<excerpt index="{i}" source="{where}">\n{c.text}\n</excerpt>')
    return "\n\n".join(parts) + f"\n\nQuestion: {question}"


class ChatService:
    def __init__(self, retriever: Retriever, llm: LLM, *, k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k

    async def answer(
        self,
        question: str,
        *,
        item_id: str | None = None,
        history: list[Message] | None = None,
    ) -> Answer:
        chunks = await self.retriever.search(question, item_id=item_id, k=self.k)
        if not chunks:
            return Answer(text=NO_CONTEXT_ANSWER)
        messages = [*(history or []), Message(role="user", content=build_prompt(question, chunks))]
        text = await self.llm.complete(messages, system=SYSTEM_PROMPT)
        return Answer(text=text, chunks=chunks)
