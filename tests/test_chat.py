from __future__ import annotations

from datetime import date

import pytest

from companion.chat import ChatService, ItemResolver
from companion.chat.items import item_facts, match_score
from companion.chat.service import NO_CONTEXT_ANSWER, REFUSAL_ANSWER, strip_markers
from companion.config import LLMSettings
from companion.homebox.models import MaintenanceEntryIn
from companion.llm import Message
from companion.llm.anthropic import AnthropicLLM
from companion.llm.grounded import LLMRefusalError
from tests.anthropic_fake import FakeAnthropic, cited_text, message, text
from tests.fakes import FakeHomebox, FakeLLM


@pytest.fixture
def hb() -> FakeHomebox:
    hb = FakeHomebox()
    hb.add_item(
        "John Deere 1025R Tractor",
        id="item-tractor",
        asset_id="000-001",
        manufacturer="John Deere",
        model_number="1025R",
        serial_number="1LV1025RJJ123",
    )
    hb.add_item("Honda HRX217 Mower", id="item-mower", asset_id="000-002", manufacturer="Honda")
    hb.add_attachment("item-tractor", "1025R Operator's Manual", id="att-tractor")
    hb.add_attachment("item-mower", "HRX217 Owner's Manual", id="att-mower")
    return hb


# --- item resolution -------------------------------------------------------------------------


async def test_resolves_single_item_by_name(hb):
    r = ItemResolver(hb)
    assert (await r.resolve("what oil does my tractor take?")).item.id == "item-tractor"
    assert (await r.resolve("How do I clean the mowers deck")).item.id == "item-mower"
    assert (await r.resolve("tracter oil capacity")).item.id == "item-tractor"  # typo
    assert (await r.resolve("Deere hydraulic fluid")).item.id == "item-tractor"
    assert (await r.resolve("anything for 000-002?")).item.id == "item-mower"


async def test_ambiguous_names_ask_the_user(hb):
    hb.add_item("Kubota BX2380 Tractor", id="item-kubota", manufacturer="Kubota")
    r = ItemResolver(hb)
    res = await r.resolve("what oil does the tractor take?")
    assert res.ambiguous and res.item is None
    assert {i.id for i in res.candidates} == {"item-tractor", "item-kubota"}
    # A more specific question picks one; so does the item the conversation is about.
    assert (await r.resolve("kubota tractor oil")).item.id == "item-kubota"
    res = await r.resolve("tractor oil?", current_item_id="item-kubota")
    assert res.item.id == "item-kubota"


async def test_explicit_choice_and_follow_ups(hb):
    r = ItemResolver(hb)
    assert (await r.resolve("tractor oil", item_id="item-mower")).item.id == "item-mower"
    assert (await r.resolve("and the capacity?", current_item_id="item-mower")).item.id == (
        "item-mower"
    )
    assert (await r.resolve("what is a spark plug")).item is None
    assert (await ItemResolver(None).resolve("tractor")).item is None


async def test_by_asset_id(hb):
    r = ItemResolver(hb)
    assert (await r.by_asset_id("000-001")).id == "item-tractor"
    assert (await r.by_asset_id("1")).id == "item-tractor"
    assert (await r.by_asset_id("item-mower")).id == "item-mower"
    assert await r.by_asset_id("999") is None


def test_match_score_ignores_filler_words(hb):
    tractor = hb.items["item-tractor"]
    assert match_score("what should I use for the oil", tractor) == 0


async def test_item_facts_include_identity_and_maintenance(hb):
    await hb.create_maintenance(
        "item-tractor",
        MaintenanceEntryIn(
            name="Oil change", completed_date=date(2026, 5, 2), description="10W-30"
        ),
    )
    await hb.create_maintenance(
        "item-tractor", MaintenanceEntryIn(name="Oil change", completed_date=date(2025, 5, 1))
    )
    await hb.create_maintenance(
        "item-tractor", MaintenanceEntryIn(name="Grease fittings", scheduled_date=date(2027, 1, 5))
    )
    facts = item_facts(hb.items["item-tractor"], await hb.list_maintenance("item-tractor"))
    assert "Model number: 1025R" in facts and "Serial number: 1LV1025RJJ123" in facts
    assert "Manufacturer: John Deere" in facts
    assert facts.index("done 2026-05-02: Oil change (10W-30)") < facts.index("done 2025-05-01")
    assert "scheduled 2027-01-05: Grease fittings" in facts


# --- the service -----------------------------------------------------------------------------


async def test_scoped_retrieval_falls_back_to_all_manuals(retriever, llm, hb):
    svc = ChatService(retriever, llm, hb)
    tractor = hb.items["item-tractor"]
    ans = [e async for e in svc.stream("clean the deck", item=tractor)][-1].answer
    assert ans.scope == "all"
    assert [c.attachment_id for c in ans.chunks] == ["att-mower"]
    assert "Nothing matched in the manuals of John Deere 1025R Tractor" in ans.notice
    ans = await svc.answer("clean the deck", item_id="item-mower")
    assert ans.scope == "item" and ans.notice is None


async def test_no_chunks_and_no_item_skips_llm(retriever, llm):
    ans = await ChatService(retriever, llm).answer("zzz qqq")
    assert ans.text == NO_CONTEXT_ANSWER and llm.calls == []


async def test_item_without_chunks_still_answers_from_facts(retriever, llm, hb):
    await hb.create_maintenance(
        "item-tractor", MaintenanceEntryIn(name="Oil change", completed_date=date(2026, 5, 2))
    )
    llm.reply = "The last oil change was on 2026-05-02."
    ans = await ChatService(retriever, llm, hb).answer("zzz when?", item_id="item-tractor")
    assert ans.text == "The last oil change was on 2026-05-02."
    system, _ = llm.calls[0]
    assert "done 2026-05-02: Oil change" in system


async def test_plain_llm_cites_numbered_excerpts(retriever, llm, hb):
    llm.reply = "Use SAE 10W-30 [1]."
    svc = ChatService(retriever, llm, hb)
    ans = await svc.answer("engine oil", item_id="item-tractor")
    assert [(s.number, s.attachment_id, s.page, s.title) for s in ans.sources] == [
        (1, "att-tractor", 42, "1025R Operator's Manual")
    ]
    system, messages = llm.calls[0]
    assert "cite it as [n]" in system and "Model number: 1025R" in system
    assert '<excerpt index="1" source="1025R Operator\'s Manual, page 42">' in messages[-1].content


async def test_history_is_forwarded(retriever, llm):
    svc = ChatService(retriever, llm)
    history = [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    await svc.answer("engine oil", history=history)
    _, messages = llm.calls[0]
    assert messages[:2] == history and messages[-1].role == "user"


async def test_plain_llm_refusal(retriever, hb):
    class RefusingLLM(FakeLLM):
        async def stream(self, messages, *, system=None, max_tokens=2048):
            yield "partial"
            raise LLMRefusalError("cyber")

    ans = await ChatService(retriever, RefusingLLM(), hb).answer("engine oil")
    assert ans.refused and ans.text == REFUSAL_ANSWER and ans.sources == []


async def test_acceptance_tractor_oil_with_claude_citations(retriever, hb):
    """'What oil does my tractor take?' -> spec and capacity, cited to manual page 42."""
    client = FakeAnthropic().script(
        [
            *text(0, "Your 1025R takes "),
            *cited_text(
                1,
                "SAE 10W-30 engine oil, 2.5 quarts with filter",
                source="/manuals/att-tractor.pdf#page=42",
                result_index=0,
            ),
            *text(2, "."),
        ]
    )
    llm = AnthropicLLM(LLMSettings(), client=client)  # type: ignore[arg-type]
    svc = ChatService(retriever, llm, hb)
    item = (await svc.items.resolve("What oil does my tractor take?")).item
    events = [e async for e in svc.stream("What oil does my tractor take?", item=item)]
    ans = events[-1].answer
    assert "".join(e.text for e in events[:-1]) == ans.text
    assert ans.text == "Your 1025R takes SAE 10W-30 engine oil, 2.5 quarts with filter[1]."
    [src] = ans.sources
    assert src.url == "/manuals/att-tractor.pdf#page=42"
    assert src.title == "1025R Operator's Manual"
    # The request scoped retrieval to the tractor and carried its facts as cached context.
    call = client.calls[0]
    assert "Serial number: 1LV1025RJJ123" in call["system"][1]["text"]
    assert call["messages"][-1]["content"][0]["source"] == "/manuals/att-tractor.pdf#page=42"
    assert (
        strip_markers(ans.text) == "Your 1025R takes SAE 10W-30 engine oil, 2.5 quarts with filter."
    )


async def test_claude_refusal_discards_partial_answer(retriever, hb):
    client = FakeAnthropic().script(text(0, "Partial"), message(stop_reason="refusal"))
    llm = AnthropicLLM(LLMSettings(), client=client)  # type: ignore[arg-type]
    ans = await ChatService(retriever, llm, hb).answer("engine oil", item_id="item-tractor")
    assert ans.refused and ans.text == REFUSAL_ANSWER and ans.sources == []
