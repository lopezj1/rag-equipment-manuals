# ADR 0003: QR labels point at the companion's item page

- **Status:** Proposed (approve in the #8 pull request review)
- **Date:** 2026-12-12
- **Issue:** #8 (part of epic #1)

## Context

A QR label on a piece of equipment should open, on a phone, what you need in the garage: the
manual, a chat scoped to that item and the next maintenance (with a defer button). Two places
could own the label:

1. **Homebox's own labels.** Homebox 0.27 has a label maker (`GET /api/v1/labelmaker/asset/{id}`,
   `/labelmaker/item/{id}`, `/labelmaker/location/{id}`) and `GET /api/v1/qrcode?data=`, which
   renders any string as a QR PNG. Per #3's spike (comment on #1):
   - the base URL is `HBOX_OPTIONS_HOSTNAME` (`http://` is added if it has no scheme); without
     it Homebox falls back to `X-Forwarded-Host` (with trust-proxy only), then the `Referer`,
     then the server URL, so unset it depends on where you happened to browse from;
   - the asset label encodes `<base>/a/<assetId>`, which the Homebox frontend redirects to
     `/assets/<assetId>` behind the Homebox login; the item label encodes `<base>/item/<entityId>`.

   Either way the scan opens Homebox, not the manual, chat or maintenance.
2. **Companion labels.** The companion prints its own labels that encode
   `<companion base url>/item/<asset id>`; the item page (#5) shows the manual, chat and next
   maintenance and links back to Homebox (`<Homebox URL>/item/<entityId>`, the same URL Homebox's
   item labels use).

## Decision

**Companion labels** pointing at `<LABELS_BASE_URL>/item/{asset_id}`.

- `companion/labels/` renders label sheets (PDF, `reportlab` + `qrcode`) with the QR code, item
  name and asset id, for Avery 5160 (Letter, 30-up), Avery L7160 (A4, 21-up) and single labels
  for label printers (Brother 62 x 29 mm, Dymo 30334). `GET /labels` picks items, a whole
  location and the stock; `GET /labels.pdf` returns the sheet.
- The URL key is the Homebox **asset id** (`000-123`), not the item UUID: it is short (a smaller,
  more scannable QR code), and human-readable on the label.
  Homebox's "Ensure Asset IDs" action assigns ids to items that lack one.
- The item page has an "Open in Homebox" link (`LABELS_HOMEBOX_PUBLIC_URL/item/<uuid>`), so
  editing the item in Homebox is one tap away.
- QR targets are LAN or VPN addresses only (see `docs/remote-access.md`).

## Consequences

- One scan gets you the manual, quick questions (oil, filters, belts) and the next maintenance.
- The base URL is printed: changing the companion's address means reprinting labels. Pick a
  stable LAN address or local DNS name before printing.
- Two label systems exist side by side. Homebox's labels keep working for inventory tasks;
  the companion's are for equipment you maintain.
- Asset ids must not change once printed (Homebox does not renumber them on its own).

## Alternatives considered

| Option | Why not |
|---|---|
| Homebox labels (`/a/<asset id>`) with a companion link on the Homebox item | Two taps and a Homebox login before the manual; the companion link would live in a description or custom field on every item; no next maintenance or defer on the landing page. |
| Companion labels keyed by item UUID | 36-character payload: a denser QR code on 1" labels, and not readable by a person. |
| Make the companion answer `/a/<asset id>` too, and point Homebox's hostname at it | Breaks Homebox's own labels and couples two apps' URL spaces. |
