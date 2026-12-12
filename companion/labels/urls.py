"""URLs printed in QR codes and linked from the item page."""

from __future__ import annotations

from urllib.parse import quote


def _base(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"base URL needs a scheme (http:// or https://): {url!r}")
    return url


def item_url(base_url: str, asset_id: str) -> str:
    """The companion item page a label opens: ``<base_url>/item/<asset_id>``.

    ``base_url`` may carry a path prefix (``https://host/companion``); the asset id is
    percent-encoded so any Homebox asset id is a valid path segment.
    """
    if not asset_id:
        raise ValueError("an item needs an asset id to get a label")
    return f"{_base(base_url)}/item/{quote(asset_id, safe='')}"


def homebox_item_url(homebox_public_url: str, item_id: str) -> str | None:
    """The item in Homebox's own web UI (``/item/<item uuid>``), or ``None`` if unset."""
    if not homebox_public_url:
        return None
    return f"{_base(homebox_public_url)}/item/{quote(item_id, safe='')}"


def manual_url(attachment_id: str, page: int | None = None) -> str:
    """Relative link to a manual PDF served by the companion (route owned by #4)."""
    url = f"/manuals/{quote(attachment_id, safe='')}.pdf"
    return f"{url}#page={page}" if page else url
