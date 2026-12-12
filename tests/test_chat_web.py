"""Chat and item pages over HTTP: item picker, ambiguity prompt, sessions, streaming."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from companion.config import LLMSettings
from companion.homebox.models import MaintenanceEntryIn
from companion.llm.anthropic import AnthropicLLM
from companion.web import create_app
from tests.anthropic_fake import FakeAnthropic, cited_text, message, text
from tests.chat_support import ask


@pytest.fixture(autouse=True)
def seeded(homebox):
    homebox.add_item(
        "John Deere 1025R Tractor",
        id="item-tractor",
        asset_id="000-001",
        manufacturer="John Deere",
        model_number="1025R",
        serial_number="SN-1025",
    )
    homebox.add_item("Honda HRX217 Mower", id="item-mower", asset_id="000-002")
    homebox.add_attachment("item-tractor", "1025R Operator's Manual", id="att-tractor")
    homebox.add_attachment("item-tractor", "Parts photo", id="att-photo", type="photo")
    return homebox


@pytest.fixture
def claude():
    return FakeAnthropic()


@pytest.fixture
def claude_client(settings, indexer, retriever, homebox, claude):
    llm = AnthropicLLM(LLMSettings(), client=claude)  # type: ignore[arg-type]
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm, homebox=homebox)
    with TestClient(app) as c:
        yield c


def test_acceptance_tractor_oil_cites_the_manual_page(claude_client, claude):
    claude.script(
        [
            *text(0, "Use "),
            *cited_text(
                1,
                "SAE 10W-30 engine oil; capacity 2.5 quarts",
                source="/manuals/att-tractor.pdf#page=42",
                result_index=0,
            ),
            *text(2, "."),
        ]
    )
    ex = ask(claude_client, "What oil does my tractor take?")
    assert 'About: <a href="/item/000-001">John Deere 1025R Tractor</a>' in ex.fragment
    assert "SAE 10W-30" in ex.streamed and "2.5 quarts" in ex.streamed
    assert '<a class="cite" href="/manuals/att-tractor.pdf#page=42"' in ex.done
    assert "1025R Operator&#39;s Manual, page 42</a>" in ex.done
    # Retrieval was scoped to the tractor; its facts went into the cached system block.
    call = claude.calls[0]
    assert "Serial number: SN-1025" in call["system"][1]["text"]
    assert [b["source"] for b in call["messages"][-1]["content"][:-1]] == [
        "/manuals/att-tractor.pdf#page=42"
    ]


def test_refusal_shows_a_notice(claude_client, claude):
    claude.script(text(0, "Part"), message(stop_reason="refusal", category="cyber"))
    ex = ask(claude_client, "tractor engine oil")
    assert "declined" in ex.done and "Part" not in ex.done


def test_history_is_kept_per_session(client, llm):
    llm.replies = ["Use SAE 10W-30 [1].", "Capacity is 2.5 quarts."]
    ask(client, "tractor engine oil")
    ask(client, "and capacity of engine oil?")
    _, messages = llm.calls[1]
    assert [m.content for m in messages[:2]] == ["tractor engine oil", "Use SAE 10W-30."]
    # The follow-up stayed on the tractor (nothing in it names an item).
    system, _ = llm.calls[1]
    assert "Serial number: SN-1025" in system
    # Another browser starts fresh.
    client.cookies.clear()
    ask(client, "engine oil")
    _, messages = llm.calls[2]
    assert len(messages) == 1


def test_reset_clears_history(client, llm):
    ask(client, "tractor engine oil")
    assert client.post("/chat/reset").status_code == 200
    ask(client, "engine oil")
    assert len(llm.calls[1][1]) == 1


def test_ambiguous_item_asks_which_one(client, homebox, llm):
    homebox.add_item("Kubota BX2380 Tractor", id="item-kubota")
    r = client.post("/chat", data={"question": "what oil does the tractor take?"})
    assert "Which one do you mean?" in r.text
    assert '"item_id": "item-tractor"' in r.text and '"item_id": "item-kubota"' in r.text
    # No extra question inputs: QR quick-question buttons fill the first one (the chat box).
    assert 'name="question"' not in r.text
    assert "data-stream" not in r.text and llm.calls == []
    # Choosing one answers the same question about that item.
    ex = ask(client, "what oil does the tractor take?", item_id="item-tractor")
    assert ex.done is not None
    system, _ = llm.calls[0]
    assert "John Deere 1025R Tractor" in system


def test_falls_back_to_all_manuals(client, llm):
    ex = ask(client, "clean the deck", item_id="item-tractor")
    assert "Nothing matched in the manuals of John Deere 1025R Tractor" in ex.done
    assert "att-mower" in ex.done


def test_stream_is_single_use(client):
    r = client.post("/chat", data={"question": "engine oil"})
    url = r.text.split('data-stream="')[1].split('"')[0]
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 404


def test_chat_page_has_item_picker(client):
    r = client.get("/", params={"item": "item-mower"})
    assert '<select name="item_id"' in r.text
    assert '<option value="item-mower" selected>Honda HRX217 Mower (000-002)</option>' in r.text
    assert "chat.js" in r.text
    assert client.get("/static/chat.js").status_code == 200


def test_item_page(client, homebox):
    r = client.get("/item/000-001")
    assert r.status_code == 200
    assert "<h1>John Deere 1025R Tractor</h1>" in r.text
    assert "SN-1025" in r.text and "1025R" in r.text
    assert 'href="/manuals/att-tractor.pdf"' in r.text and "Open manual" in r.text
    assert "att-photo" not in r.text
    assert '<option value="item-tractor" selected>' in r.text
    assert 'name="viewport"' in r.text
    assert client.get("/item/999").status_code == 404


def test_item_page_template_includes_qr_partials():
    from companion.web.deps import TEMPLATES_DIR

    src = (TEMPLATES_DIR / "item.html").read_text()
    assert '{% extends "base.html" %}' in src
    assert '{% include "partials/next_maintenance.html" ignore missing %}' in src
    assert '{% include "partials/item_actions.html" ignore missing %}' in src


def test_item_page_question_uses_maintenance_history(client, homebox, llm):
    homebox.maintenance.clear()
    import asyncio

    asyncio.run(
        homebox.create_maintenance(
            "item-tractor", MaintenanceEntryIn(name="Oil change", completed_date=date(2026, 5, 2))
        )
    )
    ask(client, "when was the last oil change?", item_id="item-tractor")
    system, _ = llm.calls[0]
    assert "done 2026-05-02: Oil change" in system


def test_item_page_without_homebox(settings, indexer, retriever, llm):
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm)
    with TestClient(app) as c:
        assert c.get("/item/000-001").status_code == 503
        assert c.get("/").status_code == 200


def test_question_prefill_and_single_question_input(client):
    r = client.get("/", params={"q": "How do I <change> the oil?"})
    assert 'value="How do I &lt;change&gt; the oil?"' in r.text
    r = client.get("/item/000-001", params={"q": "Oil?"})
    assert r.text.count('name="question"') == 1 and 'value="Oil?"' in r.text


def test_item_page_uses_labels_context(client, monkeypatch, tmp_path):
    from companion.web.routes import items as items_route

    seen = {}

    async def fake_ctx(item, homebox, settings):
        seen["args"] = (item.id, homebox is not None, settings is not None)
        return {"next_due": "2027-01-05"}

    monkeypatch.setattr(items_route, "item_page_context", fake_ctx)
    tpl = items_route.templates.env.loader.searchpath[0]
    partial = tmp_path / "next_maintenance.html"
    partial.write_text("NEXT={{ next_due }} ITEM={{ item.name }}")
    monkeypatch.setattr(items_route.templates.env.loader, "searchpath", [str(tmp_path / "t"), tpl])
    (tmp_path / "t" / "partials").mkdir(parents=True)
    partial.rename(tmp_path / "t" / "partials" / "next_maintenance.html")
    items_route.templates.env.cache.clear()
    try:
        r = client.get("/item/000-001")
    finally:
        items_route.templates.env.cache.clear()
    assert seen["args"] == ("item-tractor", True, True)
    assert "NEXT=2027-01-05 ITEM=John Deere 1025R Tractor" in r.text


def test_chat_page_links_item_uploads(client):
    r = client.get("/")
    assert 'href="/documents/upload"' in r.text and 'hx-post="/documents"' not in r.text


def test_upload_form_without_homebox(settings, indexer, retriever, llm):
    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm)
    with TestClient(app) as c:
        assert 'hx-post="/documents"' in c.get("/").text


def test_item_without_manual_links_finder(client):
    r = client.get("/item/000-002")
    assert 'href="/finder/000-002"' in r.text and "Find manual online" in r.text
    assert "Find manual online" not in client.get("/item/000-001").text
