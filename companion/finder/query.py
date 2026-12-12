"""Query building and ranking: from an item's make and model to an ordered candidate list."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from companion.finder.base import Candidate
from companion.homebox.models import Item

#: Words in company names that never appear in their domain.
_CORPORATE = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "llc",
    "gmbh",
    "ag",
    "sa",
    "plc",
    "the",
    "group",
    "manufacturing",
    "mfg",
    "industries",
    "usa",
    "international",
}
#: Host labels that say nothing about the owner.
_GENERIC_LABELS = {"www", "www2", "m", "en", "us", "docs", "support", "manuals", "media", "cdn"}


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def build_queries(item: Item) -> list[str]:
    """Search queries for the item's manual, best first.

    Uses manufacturer and model number; falls back to the item name when either is missing.
    """
    make = _clean(item.manufacturer)
    model = _clean(item.model_number)
    if make and model:
        subject = f"{make} {model}"
    elif model:
        subject = f"{_clean(item.name)} {model}"
    elif make:
        subject = f"{make} {_clean(item.name)}"
    else:
        subject = _clean(item.name)
    return [
        f"{subject} owner's manual filetype:pdf",
        f"{subject} operator's manual pdf",
    ]


def manufacturer_tokens(manufacturer: str | None) -> list[str]:
    """Lower-case words of a company name without corporate suffixes."""
    words = re.findall(r"[a-z0-9]+", (manufacturer or "").lower())
    return [w for w in words if w not in _CORPORATE]


def is_manufacturer_domain(url_or_host: str, manufacturer: str | None) -> bool:
    """Whether a URL's host looks like the manufacturer's own site.

    ``deere.com`` and ``johndeere.com`` both match "John Deere"; ``manualslib.com`` does not.
    """
    tokens = manufacturer_tokens(manufacturer)
    if not tokens:
        return False
    host = urlsplit(url_or_host).hostname if "//" in url_or_host else url_or_host
    labels = [lbl for lbl in (host or "").lower().split(".")[:-1] if lbl not in _GENERIC_LABELS]
    compact = "".join(tokens)
    for label in labels:
        label = label.replace("-", "")
        if len(label) < 3:
            continue
        if label == compact or (len(compact) >= 3 and compact in label):
            return True
        if len(label) >= 4 and label in compact:
            return True
        if label == tokens[0]:
            return True
    return False


def _is_pdf_url(url: str) -> bool:
    return urlsplit(url).path.lower().endswith(".pdf")


def rank_candidates(candidates: list[Candidate], manufacturer: str | None) -> list[Candidate]:
    """Drop duplicate and non-http(s) URLs, then order: manufacturer's own domain first,
    direct PDF links next, provider order otherwise (the sort is stable)."""
    seen: set[str] = set()
    unique = []
    for c in candidates:
        key = c.url.split("#", 1)[0]
        if urlsplit(c.url).scheme in ("http", "https") and key not in seen:
            seen.add(key)
            unique.append(c)
    return sorted(
        unique,
        key=lambda c: (not is_manufacturer_domain(c.url, manufacturer), not _is_pdf_url(c.url)),
    )
