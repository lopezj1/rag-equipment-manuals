"""Service container shared by the routers (``request.app.state.services``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request
from fastapi.templating import Jinja2Templates

from companion.chat.service import ChatService
from companion.config import Settings
from companion.homebox.client import HomeboxClient
from companion.homebox.sync import HomeboxSync
from companion.ingest.service import IngestService

TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

templates = Jinja2Templates(directory=TEMPLATES_DIR)


@dataclass
class Services:
    settings: Settings
    ingest: IngestService
    chat: ChatService
    #: ``None`` when Homebox is not configured (no ``HOMEBOX_API_KEY``/``HOMEBOX_USERNAME``).
    homebox: HomeboxClient | None = None
    #: Item/manual sync (#3); ``None`` without ``homebox``. Its ``cache`` is the item cache.
    homebox_sync: HomeboxSync | None = None


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]
