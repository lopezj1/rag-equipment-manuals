"""``HomeboxClient`` over the Homebox 0.27 REST API (httpx, async).

API facts this relies on are in ``docs/homebox-api.md``. In short: items are *entities*
(``/api/v1/entities``), updates are full replaces, maintenance dates are ``YYYY-MM-DD`` with
``""`` for unset, and ``cost`` is a string.

Auth: an API key (``HOMEBOX_API_KEY``) is sent as ``Authorization: Bearer hb_...`` and never
expires on its own schedule. Without one, the client logs in with username/password
(``stayLoggedIn``), refreshes the session token a day before it expires (a refresh revokes the
old token) and logs in again once on a 401.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from companion.config import HomeboxSettings
from companion.homebox.models import Attachment, Item, MaintenanceEntry, MaintenanceEntryIn

log = logging.getLogger(__name__)

#: Status codes worth retrying (Homebox restarting or behind a proxy).
RETRY_STATUS = frozenset({502, 503, 504})
#: Attachment types that are files of an item (``thumbnail`` is internal to Homebox).
ATTACHMENT_TYPES = frozenset({"attachment", "photo", "manual", "warranty", "receipt"})
#: Refresh a session token when it expires within this window.
REFRESH_MARGIN = timedelta(days=1)


class HomeboxError(RuntimeError):
    """Homebox answered with an unexpected status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Homebox HTTP {status}: {message}")
        self.status = status


class HomeboxAuthError(HomeboxError):
    """Credentials missing or rejected."""


# --- mapping ---------------------------------------------------------------------------------


def _str(value: Any) -> str | None:
    return value or None


def _date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value[:10])


def _date_out(value: date | None) -> str:
    return value.isoformat() if value else ""


def _cost(value: Any) -> float | None:
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    return cost or None


def _parse_time(value: str) -> datetime:
    # Go emits nanoseconds; Python takes at most microseconds.
    head, _, frac = value.rstrip("Z").partition(".")
    dt = datetime.fromisoformat(head + (f".{frac[:6]}" if frac else ""))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def item_from_api(data: dict[str, Any]) -> Item:
    """``EntityOut`` (detail) or ``EntitySummary`` (list) -> ``Item``.

    Summaries carry no manufacturer/model/serial; their ``location`` is the parent's name.
    """
    loc = data.get("location") or data.get("parent") or {}
    return Item(
        id=data["id"],
        name=data.get("name", ""),
        description=data.get("description") or "",
        asset_id=_str(data.get("assetId")),
        location=_str(loc.get("name")),
        labels=[t["name"] for t in data.get("tags") or [] if t.get("name")],
        manufacturer=_str(data.get("manufacturer")),
        model_number=_str(data.get("modelNumber")),
        serial_number=_str(data.get("serialNumber")),
        notes=data.get("notes") or "",
    )


#: ``EntityOut`` fields that ``PUT /entities/{id}`` takes back unchanged (it is a full replace).
_ENTITY_PUT_FIELDS = [
    "archived",
    "assetId",
    "description",
    "insured",
    "lifetimeWarranty",
    "manufacturer",
    "modelNumber",
    "name",
    "notes",
    "purchaseDate",
    "purchaseFrom",
    "purchasePrice",
    "quantity",
    "serialNumber",
    "soldDate",
    "soldNotes",
    "soldPrice",
    "soldTo",
    "syncChildEntityLocations",
    "warrantyDetails",
    "warrantyExpires",
]


def entity_update_from_out(data: dict[str, Any]) -> dict[str, Any]:
    """An ``EntityUpdate`` body that keeps every field of the ``EntityOut`` ``data``."""
    body = {k: data[k] for k in _ENTITY_PUT_FIELDS if k in data}
    body["id"] = data["id"]
    body["entityTypeId"] = (data.get("entityType") or {}).get("id")
    body["parentId"] = (data.get("parent") or {}).get("id")
    body["locationId"] = data.get("locationId")
    body["tagIds"] = [t["id"] for t in data.get("tags") or []]
    body["fields"] = data.get("fields") or []
    return {k: v for k, v in body.items() if v is not None}


def attachment_from_api(item_id: str, data: dict[str, Any]) -> Attachment:
    return Attachment(
        id=data["id"],
        item_id=item_id,
        title=data.get("title") or "",
        type=data.get("type") or "attachment",
        mime_type=_str(data.get("mimeType")),
        primary=bool(data.get("primary")),
        fingerprint=_str((data.get("path") or "").rsplit("/", 1)[-1]),
    )


def attachments_from_entity(data: dict[str, Any]) -> list[Attachment]:
    return [
        attachment_from_api(data["id"], a)
        for a in data.get("attachments") or []
        if (a.get("type") or "attachment") in ATTACHMENT_TYPES
    ]


def maintenance_from_api(data: dict[str, Any], item_id: str | None = None) -> MaintenanceEntry:
    return MaintenanceEntry(
        id=data["id"],
        item_id=data.get("itemID") or item_id or "",
        name=data.get("name", ""),
        description=data.get("description") or "",
        scheduled_date=_date(data.get("scheduledDate")),
        completed_date=_date(data.get("completedDate")),
        cost=_cost(data.get("cost")),
    )


def maintenance_to_api(entry: MaintenanceEntryIn) -> dict[str, Any]:
    return {
        "name": entry.name,
        "description": entry.description,
        "scheduledDate": _date_out(entry.scheduled_date),
        "completedDate": _date_out(entry.completed_date),
        "cost": str(entry.cost or 0),
    }


# --- client ----------------------------------------------------------------------------------


class HomeboxHTTPClient:
    """Async Homebox client. Use as an async context manager or call ``aclose``."""

    def __init__(
        self,
        settings: HomeboxSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        retries: int = 3,
        backoff: float = 0.5,
    ) -> None:
        self.settings = settings
        self.retries = retries
        self.backoff = backoff
        self._http = httpx.AsyncClient(
            base_url=settings.url.rstrip("/") + "/api/v1",
            timeout=settings.timeout,
            transport=transport,
            headers={"Accept": "application/json"},
        )
        api_key = settings.api_key.get_secret_value()
        self._token: str | None = api_key or None
        self._uses_api_key = bool(api_key)
        self._expires_at: datetime | None = None
        self._auth_lock = asyncio.Lock()
        #: entry id -> item id, learned from maintenance lists (PUT responses lack the item).
        self._entry_items: dict[str, str] = {}

    async def __aenter__(self) -> HomeboxHTTPClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    # --- auth ------------------------------------------------------------------------------

    async def _login(self) -> None:
        s = self.settings
        if not s.username:
            raise HomeboxAuthError(401, "set HOMEBOX_API_KEY or HOMEBOX_USERNAME/PASSWORD")
        r = await self._send(
            "POST",
            "/users/login",
            json={
                "username": s.username,
                "password": s.password.get_secret_value(),
                "stayLoggedIn": True,
            },
            auth=False,
        )
        if r.status_code != 200:
            raise HomeboxAuthError(r.status_code, "login failed")
        data = r.json()
        self._token = data["token"].removeprefix("Bearer ")
        self._expires_at = _parse_time(data["expiresAt"])
        log.info("logged in to Homebox as %s", s.username)

    async def _refresh(self) -> None:
        r = await self._send("GET", "/users/refresh")
        if r.status_code != 200:
            # The old token may already be gone; start over.
            await self._login()
            return
        data = r.json()
        self._token = data["raw"]
        self._expires_at = _parse_time(data["expiresAt"])

    async def _ensure_token(self, *, force_login: bool = False) -> None:
        if self._uses_api_key:
            return
        async with self._auth_lock:
            if force_login or self._token is None:
                await self._login()
            elif self._expires_at and self._expires_at - datetime.now(UTC) < REFRESH_MARGIN:
                await self._refresh()

    # --- transport -------------------------------------------------------------------------

    async def _send(
        self, method: str, path: str, *, auth: bool = True, timeout: float | None = None, **kw
    ) -> httpx.Response:
        """One request with retries on connection errors and 502/503/504."""
        headers = dict(kw.pop("headers", None) or {})
        if auth and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        extra = {"timeout": timeout} if timeout else {}
        for attempt in range(self.retries + 1):
            try:
                r = await self._http.request(method, path, headers=headers, **kw, **extra)
            except httpx.TransportError as exc:
                # A request that never connected is safe to repeat, even a POST.
                retry = method == "GET" or isinstance(exc, httpx.ConnectError)
                if not retry or attempt == self.retries:
                    raise
                log.warning("Homebox %s %s failed (%s); retrying", method, path, exc)
            else:
                if r.status_code not in RETRY_STATUS or attempt == self.retries:
                    return r
                log.warning("Homebox %s %s -> %d; retrying", method, path, r.status_code)
            await asyncio.sleep(self.backoff * 2**attempt)
        raise AssertionError("unreachable")

    async def _request(self, method: str, path: str, **kw) -> httpx.Response:
        await self._ensure_token()
        r = await self._send(method, path, **kw)
        if r.status_code == 401 and not self._uses_api_key:
            await self._ensure_token(force_login=True)
            r = await self._send(method, path, **kw)
        if r.status_code == 401:
            raise HomeboxAuthError(401, "credentials rejected")
        if r.status_code == 404:
            raise KeyError(path)
        if r.status_code >= 400:
            raise HomeboxError(r.status_code, r.text[:300])
        return r

    async def _json(self, method: str, path: str, **kw) -> Any:
        r = await self._request(method, path, **kw)
        return r.json() if r.content else None

    # --- items -----------------------------------------------------------------------------

    async def status(self) -> dict[str, Any]:
        """``GET /status`` (no auth): health and version."""
        r = await self._send("GET", "/status", auth=False)
        r.raise_for_status()
        return r.json()

    async def list_items(self, query: str | None = None) -> list[Item]:
        params = {"q": query} if query else None
        data = await self._json("GET", "/entities", params=params)
        return [item_from_api(e) for e in data.get("items") or []]

    async def _entity(self, item_id: str) -> dict[str, Any]:
        return await self._json("GET", f"/entities/{item_id}")

    async def get_item(self, item_id: str) -> Item:
        return item_from_api(await self._entity(item_id))

    async def get_item_by_asset_id(self, asset_id: str) -> Item | None:
        data = await self._json("GET", f"/assets/{asset_id}")
        hits = data.get("items") or []
        if not hits:
            return None
        return await self.get_item(hits[0]["id"])

    async def append_item_notes(self, item_id: str, text: str) -> Item:
        data = await self._entity(item_id)
        text = text.strip()
        if not text:
            return item_from_api(data)
        notes = (data.get("notes") or "").rstrip()
        body = entity_update_from_out(data)
        body["notes"] = f"{notes}\n{text}" if notes else text
        return item_from_api(await self._json("PUT", f"/entities/{item_id}", json=body))

    # --- attachments -----------------------------------------------------------------------

    async def list_attachments(self, item_id: str) -> list[Attachment]:
        return attachments_from_entity(await self._entity(item_id))

    async def get_item_with_attachments(self, item_id: str) -> tuple[Item, list[Attachment]]:
        """Item and its attachments from one request (the sync uses this)."""
        data = await self._entity(item_id)
        return item_from_api(data), attachments_from_entity(data)

    async def download_attachment(self, item_id: str, attachment_id: str, dest: Path) -> Path:
        await self._ensure_token()
        path = f"/entities/{item_id}/attachments/{attachment_id}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
            timeout = httpx.Timeout(self.settings.timeout, read=self.settings.timeout * 10)
            async with self._http.stream("GET", path, headers=headers, timeout=timeout) as r:
                if r.status_code == 401 and attempt == 1 and not self._uses_api_key:
                    await self._ensure_token(force_login=True)
                    continue
                if r.status_code == 404:
                    raise KeyError(attachment_id)
                if r.status_code >= 400:
                    await r.aread()
                    raise HomeboxError(r.status_code, r.text[:300])
                fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
                try:
                    with os.fdopen(fd, "wb") as f:
                        async for chunk in r.aiter_bytes():
                            f.write(chunk)
                    os.replace(tmp, dest)
                except BaseException:
                    Path(tmp).unlink(missing_ok=True)
                    raise
                return dest
        raise HomeboxAuthError(401, "credentials rejected")

    async def upload_attachment(
        self, item_id: str, path: Path, *, title: str, type: str = "manual"
    ) -> Attachment:
        mime = "application/pdf" if path.suffix.lower() == ".pdf" else "application/octet-stream"
        with path.open("rb") as f:
            data = await self._json(
                "POST",
                f"/entities/{item_id}/attachments",
                files={"file": (title, f, mime)},
                data={"type": type, "name": title},
                timeout=self.settings.timeout * 10,
            )
        # The response is the whole entity; the new attachment is the newest with that title.
        atts = [a for a in data.get("attachments") or [] if a.get("title") == title]
        if not atts:
            raise HomeboxError(201, "uploaded attachment missing from response")
        newest = max(atts, key=lambda a: a.get("createdAt") or "")
        return attachment_from_api(item_id, newest)

    # --- maintenance -----------------------------------------------------------------------

    def _remember(self, entries: Iterable[MaintenanceEntry]) -> list[MaintenanceEntry]:
        out = list(entries)
        self._entry_items.update((e.id, e.item_id) for e in out if e.item_id)
        return out

    async def list_maintenance(self, item_id: str) -> list[MaintenanceEntry]:
        data = await self._json(
            "GET", f"/entities/{item_id}/maintenance", params={"status": "both"}
        )
        return self._remember(maintenance_from_api(e, item_id) for e in data or [])

    async def _all_maintenance(self, status: str) -> list[MaintenanceEntry]:
        data = await self._json("GET", "/maintenance", params={"status": status})
        return self._remember(maintenance_from_api(e) for e in data or [])

    async def list_scheduled_maintenance(self) -> list[MaintenanceEntry]:
        entries = await self._all_maintenance("scheduled")
        return sorted(entries, key=lambda e: (e.scheduled_date or date.max, e.name))

    async def _find_entry(self, entry_id: str) -> MaintenanceEntry:
        for e in await self._all_maintenance("both"):
            if e.id == entry_id:
                return e
        raise KeyError(entry_id)

    async def create_maintenance(self, item_id: str, entry: MaintenanceEntryIn) -> MaintenanceEntry:
        data = await self._json(
            "POST", f"/entities/{item_id}/maintenance", json=maintenance_to_api(entry)
        )
        return self._remember([maintenance_from_api(data, item_id)])[0]

    async def update_maintenance(
        self, entry_id: str, entry: MaintenanceEntryIn
    ) -> MaintenanceEntry:
        item_id = self._entry_items.get(entry_id) or (await self._find_entry(entry_id)).item_id
        data = await self._json("PUT", f"/maintenance/{entry_id}", json=maintenance_to_api(entry))
        return maintenance_from_api(data, item_id)

    async def complete_maintenance(
        self, entry_id: str, completed: date | None = None
    ) -> MaintenanceEntry:
        current = await self._find_entry(entry_id)
        done = MaintenanceEntryIn(
            **current.model_dump(include=set(MaintenanceEntryIn.model_fields)),
        ).model_copy(update={"completed_date": completed or date.today()})
        return await self.update_maintenance(entry_id, done)

    async def delete_maintenance(self, entry_id: str) -> None:
        await self._request("DELETE", f"/maintenance/{entry_id}")
        self._entry_items.pop(entry_id, None)
