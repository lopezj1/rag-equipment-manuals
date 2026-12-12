from __future__ import annotations

from companion.web.factory import ROUTERS


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_every_feature_router_is_registered(client):
    names = {m.__name__.rsplit(".", 1)[-1] for m in ROUTERS}
    assert {"chat", "items", "calendar", "finder", "maintenance", "labels", "health"} <= names


def test_chat_page_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'name="viewport"' in r.text
    assert "htmx.min.js" in r.text
    assert client.get("/static/htmx.min.js").status_code == 200


def test_chat_answers_with_sources(client, llm):
    r = client.post("/chat", data={"question": "What engine oil does it need?"})
    assert r.status_code == 200
    assert "Use SAE 10W-30, 2.5 quarts." in r.text
    assert "att-tractor" in r.text and "page 42" in r.text
    system, messages = llm.calls[0]
    assert "excerpts" in system
    assert "Capacity 2.5 quarts" in messages[-1].content


def test_chat_without_matches_skips_llm(client, llm):
    r = client.post("/chat", data={"question": "zzz qqq"})
    assert "could not find" in r.text
    assert llm.calls == []


def test_chat_escapes_html(client, llm):
    llm.reply = "<script>alert(1)</script>"
    r = client.post("/chat", data={"question": "<b>oil</b>"})
    assert "<script>alert(1)" not in r.text
    assert "&lt;b&gt;oil" in r.text


def test_chat_error_is_reported(client, retriever):
    async def boom(*a, **k):
        raise RuntimeError("index offline")

    retriever.search = boom
    r = client.post("/chat", data={"question": "oil"})
    assert r.status_code == 200
    assert "went wrong" in r.text


def test_uvicorn_target_is_the_app():
    """``uvicorn companion.web:app`` must resolve to a FastAPI app, not a submodule."""
    import importlib

    from fastapi import FastAPI

    web = importlib.import_module("companion.web")
    web._app = None
    try:
        assert isinstance(web.app, FastAPI)
    finally:
        web._app = None
