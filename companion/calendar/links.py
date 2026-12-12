"""HMAC-signed, single-purpose defer links for calendar event descriptions.

A token is ``base64url(json payload) "." base64url(HMAC-SHA256)``. The payload names its
purpose (``defer``), the entry and item, the offset, the date the entry was scheduled on when
the link was made (so a link defers at most once) and an expiry (unix seconds).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from datetime import date

from companion.calendar.offsets import parse_offset

PURPOSE = "defer"
_DOMAIN = b"homebox-companion/calendar-defer/v1\x00"


class InvalidLink(ValueError):
    """Bad signature or malformed token."""


class ExpiredLink(InvalidLink):
    """Well-signed but past its expiry."""


@dataclass(frozen=True)
class DeferLink:
    entry_id: str
    item_id: str
    offset: str
    scheduled_date: date
    expires: int


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _mac(secret: str, body: str) -> bytes:
    return hmac.new(secret.encode(), _DOMAIN + body.encode("ascii"), hashlib.sha256).digest()


def sign(
    secret: str,
    *,
    entry_id: str,
    item_id: str,
    offset: str,
    scheduled_date: date,
    ttl_seconds: int,
    now: float | None = None,
) -> str:
    if not secret:
        raise ValueError("defer secret is empty")
    parse_offset(offset)
    payload = {
        "p": PURPOSE,
        "e": entry_id,
        "i": item_id,
        "o": offset,
        "d": scheduled_date.isoformat(),
        "x": int((time.time() if now is None else now) + ttl_seconds),
    }
    body = _b64(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return f"{body}.{_b64(_mac(secret, body))}"


def verify(secret: str, token: str, *, now: float | None = None) -> DeferLink:
    """Check signature, purpose and expiry; ``InvalidLink`` / ``ExpiredLink`` otherwise."""
    if not secret or not token or token.count(".") != 1:
        raise InvalidLink("malformed token")
    body, sig = token.split(".")
    try:
        given = _unb64(sig)
        expected = _mac(secret, body)
    except (ValueError, UnicodeEncodeError) as e:
        raise InvalidLink("malformed token") from e
    if not hmac.compare_digest(given, expected):
        raise InvalidLink("bad signature")
    try:
        p = json.loads(_unb64(body))
        link = DeferLink(
            entry_id=str(p["e"]),
            item_id=str(p["i"]),
            offset=str(p["o"]),
            scheduled_date=date.fromisoformat(p["d"]),
            expires=int(p["x"]),
        )
        purpose = p["p"]
        parse_offset(link.offset)
    except (ValueError, KeyError, TypeError) as e:
        raise InvalidLink("malformed payload") from e
    if purpose != PURPOSE:
        raise InvalidLink("wrong purpose")
    if (time.time() if now is None else now) >= link.expires:
        raise ExpiredLink("link expired")
    return link
