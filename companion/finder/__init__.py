"""Manual finder (#9): search the web for an item's manual, check and preview it, attach it to
the Homebox item; plus direct uploads to Homebox. See ``docs/finder.md``."""

from companion.finder.base import Candidate, SearchError, SearchProvider
from companion.finder.service import FinderError, FinderService, build_search_provider

__all__ = [
    "Candidate",
    "FinderError",
    "FinderService",
    "SearchError",
    "SearchProvider",
    "build_search_provider",
]
