"""Polite, guarded PDF downloads for the manual finder.

Rules for every request (robots.txt included, and every redirect hop):

- only ``http``/``https`` URLs, no credentials in the URL;
- the host must resolve to public addresses only (SSRF guard: no loopback, private/LAN,
  link-local, CGNAT, multicast or reserved ranges, so a search result cannot point the server at
  Homebox, the router or a cloud metadata endpoint);
- robots.txt of each origin is honoured for our User-Agent (RFC 9309: 4xx means no rules,
  5xx or unreachable means disallow everything);
- an honest User-Agent naming the project, a timeout, at most ``MAX_REDIRECTS`` redirects;
- the PDF itself: status 200, a PDF-ish (or absent) Content-Type, at most ``max_download_mb``
  (checked against Content-Length and while streaming), and ``%PDF-`` in the first 1 KiB.

Known limit: the address check resolves the host before httpx connects, which resolves it again;
a DNS server that answers differently the second time (DNS rebinding) is not caught.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import os
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from companion.config import SearchSettings

MAX_REDIRECTS = 5
ROBOTS_MAX_BYTES = 512 * 1024
ROBOTS_TTL_S = 24 * 3600
#: The PDF header may follow a little junk; readers look within the first 1 KiB.
MAGIC_WINDOW = 1024
PDF_MAGIC = b"%PDF-"
PDF_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/acrobat",
    "application/octet-stream",
    "binary/octet-stream",
    "application/download",
    "application/force-download",
    "application/x-download",
}

Resolver = Callable[[str, int], Awaitable[list[str]]]


class FetchError(Exception):
    """The URL cannot be fetched as a PDF; the message is safe to show to the user."""


class BlockedURL(FetchError):
    """Refused before sending: bad scheme, credentials, or a non-public address."""


class RobotsDisallowed(FetchError):
    """The site's robots.txt does not allow us to fetch this URL."""


@dataclass(frozen=True)
class FetchedPdf:
    url: str
    """Final URL after redirects."""
    path: Path
    size: int
    sha256: str


async def system_resolve(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def is_public_address(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


class PdfFetcher:
    def __init__(
        self,
        settings: SearchSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver | None = None,
    ) -> None:
        self.settings = settings
        self.max_bytes = settings.max_download_mb * 1024 * 1024
        self._transport = transport
        self._resolve = resolver or system_resolve
        self._robots: dict[str, tuple[float, RobotFileParser | bool]] = {}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport,
            follow_redirects=False,
            timeout=self.settings.fetch_timeout_s,
            headers={"User-Agent": self.settings.user_agent, "Accept": "application/pdf,*/*;q=0.5"},
        )

    # --- guards ----------------------------------------------------------------------------

    async def check_url(self, url: str) -> None:
        """Raise ``BlockedURL`` unless ``url`` is http(s) to public addresses only."""
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as exc:
            raise BlockedURL(f"invalid URL: {exc}") from exc
        if parts.scheme not in ("http", "https"):
            raise BlockedURL("only http and https links can be fetched")
        if parts.username or parts.password:
            raise BlockedURL("links with credentials are not fetched")
        host = parts.hostname
        if not host:
            raise BlockedURL("the link has no host")
        port = port or (443 if parts.scheme == "https" else 80)
        try:
            addrs = [str(ipaddress.ip_address(host))]
        except ValueError:
            try:
                addrs = await self._resolve(host, port)
            except OSError as exc:
                raise BlockedURL(f"cannot resolve {host}") from exc
        if not addrs:
            raise BlockedURL(f"cannot resolve {host}")
        for addr in addrs:
            try:
                public = is_public_address(addr)
            except ValueError:
                public = False
            if not public:
                raise BlockedURL(f"{host} is not a public internet address")

    async def _get(self, client: httpx.AsyncClient, url: str, *, robots: bool) -> httpx.Response:
        """GET with guarded redirects; returns an open streamed response (caller closes)."""
        for _ in range(MAX_REDIRECTS + 1):
            await self.check_url(url)
            if robots and not await self.robots_allow(client, url):
                raise RobotsDisallowed(f"robots.txt of {urlsplit(url).hostname} disallows it")
            try:
                response = await client.send(client.build_request("GET", url), stream=True)
            except httpx.TimeoutException as exc:
                raise FetchError("the site did not answer in time") from exc
            except httpx.HTTPError as exc:
                raise FetchError(f"download failed: {type(exc).__name__}") from exc
            if response.is_redirect and "location" in response.headers:
                await response.aclose()
                url = urljoin(url, response.headers["location"])
                continue
            return response
        raise FetchError("too many redirects")

    async def robots_allow(self, client: httpx.AsyncClient, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        cached = self._robots.get(origin)
        if cached is not None and time.monotonic() - cached[0] < ROBOTS_TTL_S:
            rules = cached[1]
        else:
            rules = await self._load_robots(client, origin)
            self._robots[origin] = (time.monotonic(), rules)
        if isinstance(rules, bool):
            return rules
        return rules.can_fetch(self.settings.user_agent, url)

    async def _load_robots(self, client: httpx.AsyncClient, origin: str) -> RobotFileParser | bool:
        """Parsed rules, ``True`` (no rules) or ``False`` (disallow all)."""
        try:
            response = await self._get(client, f"{origin}/robots.txt", robots=False)
        except BlockedURL:
            return False
        except FetchError:
            return False  # unreachable: assume disallow (RFC 9309 2.3.1.4)
        try:
            if 400 <= response.status_code < 500:
                return True
            if response.status_code != 200:
                return False
            body = await _read_head(response, ROBOTS_MAX_BYTES)
        except httpx.HTTPError:
            return False
        finally:
            await response.aclose()
        parser = RobotFileParser()
        parser.parse(body.decode("utf-8", errors="replace").splitlines())
        return parser

    # --- download --------------------------------------------------------------------------

    async def fetch_pdf(self, url: str, dest: Path) -> FetchedPdf:
        """Download ``url`` to ``dest`` after every check; nothing is left behind on failure."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        async with self._client() as client:
            response = await self._get(client, url, robots=True)
            try:
                if response.status_code != 200:
                    raise FetchError(f"the site answered HTTP {response.status_code}")
                ctype = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if ctype and ctype not in PDF_CONTENT_TYPES:
                    raise FetchError(f"not a PDF (the site sent {ctype})")
                length = response.headers.get("content-length")
                if length and length.isdigit() and int(length) > self.max_bytes:
                    raise FetchError(f"larger than {self.settings.max_download_mb} MB")
                digest = hashlib.sha256()
                size = 0
                head = b""
                try:
                    with part.open("wb") as f:
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > self.max_bytes:
                                raise FetchError(f"larger than {self.settings.max_download_mb} MB")
                            if len(head) < MAGIC_WINDOW:
                                head += chunk[: MAGIC_WINDOW - len(head)]
                                if len(head) >= MAGIC_WINDOW and PDF_MAGIC not in head:
                                    raise FetchError("not a PDF file")
                            digest.update(chunk)
                            f.write(chunk)
                    if PDF_MAGIC not in head:
                        raise FetchError("not a PDF file")
                    os.replace(part, dest)
                except httpx.HTTPError as exc:
                    raise FetchError(f"download failed: {type(exc).__name__}") from exc
                finally:
                    part.unlink(missing_ok=True)
                return FetchedPdf(str(response.url), dest, size, digest.hexdigest())
            finally:
                await response.aclose()


async def _read_head(response: httpx.Response, limit: int) -> bytes:
    """At most ``limit`` bytes of the body (robots.txt parsers may ignore the rest)."""
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data += chunk
        if len(data) >= limit:
            return bytes(data[:limit])
    return bytes(data)
