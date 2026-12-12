"""Search provider contract for the manual finder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, computed_field


class SearchError(RuntimeError):
    """The search could not be run (missing key, API error, every search failed)."""


class Candidate(BaseModel):
    """One web page or PDF that may be the manual."""

    title: str
    url: str
    snippet: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def domain(self) -> str:
        """Host of ``url`` without a leading ``www.``."""
        host = (urlsplit(self.url).hostname or "").lower()
        return host.removeprefix("www.")


@runtime_checkable
class SearchProvider(Protocol):
    """Finds candidate manuals on the web.

    ``queries`` are alternatives for the same manual, best first (see
    ``companion.finder.query.build_queries``). A provider may run all of them or fold them into
    one request. Raises ``SearchError`` when nothing could be searched.
    """

    async def search(self, queries: Sequence[str], *, limit: int) -> list[Candidate]: ...
