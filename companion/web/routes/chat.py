"""Chat page and the HTMX endpoint that answers one question."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from companion.web.deps import ServicesDep, templates

log = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.get("/", response_class=HTMLResponse)
async def chat_page(request: Request, services: ServicesDep) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "chat.html", {"documents": services.ingest.documents()}
    )


@router.post("/chat", response_class=HTMLResponse)
async def ask(
    request: Request,
    services: ServicesDep,
    question: Annotated[str, Form(min_length=1, max_length=2000)],
    item_id: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Answer one question; returns the question + answer fragment to append."""
    error = None
    answer = None
    try:
        answer = await services.chat.answer(question.strip(), item_id=item_id or None)
    except Exception:
        log.exception("chat failed")
        error = "Something went wrong while answering. Check the server logs."
    return templates.TemplateResponse(
        request,
        "partials/exchange.html",
        {"question": question, "answer": answer, "error": error},
    )
