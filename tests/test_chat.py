from __future__ import annotations

from companion.chat import ChatService
from companion.llm import Message


async def test_item_filter_is_passed_to_retriever(retriever, llm):
    svc = ChatService(retriever, llm)
    ans = await svc.answer("clean the deck", item_id="item-tractor")
    assert ans.chunks == []
    ans = await svc.answer("clean the deck", item_id="item-mower")
    assert [c.attachment_id for c in ans.chunks] == ["att-mower"]


async def test_history_is_forwarded(retriever, llm):
    svc = ChatService(retriever, llm)
    history = [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    await svc.answer("engine oil", history=history)
    _, messages = llm.calls[0]
    assert messages[:2] == history and messages[-1].role == "user"
