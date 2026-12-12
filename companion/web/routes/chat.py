"""Chat page, question endpoint and the SSE stream that answers it.

``POST /chat`` resolves the item and either asks which item is meant or returns the exchange
fragment, whose answer placeholder points at ``GET /chat/stream/{turn_id}``. ``chat.js`` reads
that event stream (``delta`` events with text, then ``done`` with the final HTML including
source links). History lives server-side per browser (``companion_chat`` cookie).
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from companion.chat.render import answer_html
from companion.chat.service import Delta, Final, strip_markers
from companion.chat.sessions import COOKIE, PendingTurn
from companion.web.deps import ServicesDep, templates

log = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


def _set_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        COOKIE, session_id, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 30
    )


@router.get("/", response_class=HTMLResponse)
async def chat_page(
    request: Request, services: ServicesDep, item: str | None = None, q: str | None = None
) -> Response:
    """``?item=<id>`` preselects an item, ``?q=<text>`` prefills the question."""
    items = []
    try:
        items = await services.chat.items.items()
    except Exception:
        log.exception("could not list Homebox items")
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "documents": services.ingest.documents(),
            "items": items,
            "selected_item_id": item,
            "question_prefill": (q or "")[:2000],
        },
    )


@router.post("/chat", response_class=HTMLResponse)
async def ask(
    request: Request,
    services: ServicesDep,
    question: Annotated[str, Form(min_length=1, max_length=2000)],
    item_id: Annotated[str | None, Form()] = None,
) -> Response:
    """Accept a question; returns the exchange fragment (or an item choice) to append."""
    chat = services.chat
    session = chat.sessions.get_or_create(request.cookies.get(COOKIE))
    question = question.strip()
    ctx: dict = {"question": question}
    try:
        res = await chat.items.resolve(
            question, item_id=item_id or None, current_item_id=session.item_id
        )
    except Exception:
        log.exception("item resolution failed")
        res = None
    if res is not None and res.ambiguous:
        response = templates.TemplateResponse(
            request, "partials/chat_choose.html", {**ctx, "candidates": res.candidates}
        )
    else:
        item = res.item if res else None
        if item is not None:
            session.item_id = item.id
        turn_id = session.add_pending(PendingTurn(question, item.id if item else None))
        response = templates.TemplateResponse(
            request,
            "partials/chat_exchange.html",
            {**ctx, "item": item, "stream_url": f"/chat/stream/{turn_id}"},
        )
    _set_cookie(response, session.id)
    return response


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.get("/chat/stream/{turn_id}")
async def stream(request: Request, services: ServicesDep, turn_id: str) -> StreamingResponse:
    chat = services.chat
    session = chat.sessions.get(request.cookies.get(COOKIE))
    turn = session.pending.pop(turn_id, None) if session else None
    if session is None or turn is None:
        raise HTTPException(404, "unknown or already answered question")
    history = list(session.history)
    answer_tpl = templates.get_template("partials/chat_answer.html")

    async def events() -> AsyncIterator[str]:
        try:
            item = await chat.items.get(turn.item_id) if turn.item_id else None
            async for ev in chat.stream(turn.question, item=item, history=history):
                if isinstance(ev, Delta):
                    yield _sse("delta", ev.text)
                elif isinstance(ev, Final):
                    answer = ev.answer
                    if not answer.refused:
                        session.record(
                            turn.question, strip_markers(answer.text), chat.sessions.max_messages
                        )
                    html = answer_tpl.render(answer=answer, answer_html=answer_html(answer))
                    yield _sse("done", html)
        except Exception:
            log.exception("chat failed")
            yield _sse("failed", "Something went wrong while answering. Check the server logs.")

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/reset", response_class=HTMLResponse)
async def reset(request: Request, services: ServicesDep) -> HTMLResponse:
    services.chat.sessions.reset(request.cookies.get(COOKIE))
    return HTMLResponse('<p class="hint">New conversation.</p>')
