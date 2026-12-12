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
from companion.ingest.service import IngestService
from companion.maintenance.service import MaintenanceService

TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

templates = Jinja2Templates(directory=TEMPLATES_DIR)


@dataclass
class Services:
    settings: Settings
    ingest: IngestService
    chat: ChatService
    #: ``None`` until #3 adds the real client.
    homebox: HomeboxClient | None = None
    #: Maintenance extraction, review and scheduling (#6).
    maintenance: MaintenanceService | None = None


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]
