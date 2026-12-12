# Homebox API (v0.27.1): what the companion can rely on

Spike for #3, done against a throwaway `ghcr.io/sysadminsmedia/homebox:0.27.1` container
(Swagger 2.0 spec served at `/swagger/doc.json`, base path `/api`) and the source at
`github.com/sysadminsmedia/homebox` tag `v0.27.1`. Every statement below was checked against
the live container unless it says "(source)".

## 1. Items are "entities" now

0.27 merged items and locations into **entities**. All item endpoints live under
`/api/v1/entities`; `/api/v1/items` no longer exists.

- An entity has an `entityType` (`{id, name, isLocation}`). A fresh group has two types:
  `Item` and `Location` (plus default locations: Garage, Kitchen, ...).
- `GET /v1/entities` returns **items only** by default (`isLocation=true` for locations,
  `entityTypeIds=` to pick types). Archived entities are hidden unless `includeArchived=true`.
- Pagination: without `page`/`pageSize` the API returns everything (`page: -1`).
- The list returns `EntitySummary` (no manufacturer/model/serial, no attachments). Those need
  `GET /v1/entities/{id}` (`EntityOut`).
- `EntityOut.location` is the resolved location (own location or nearest ancestor), a summary
  with `id`, `name`, `assetId`. `parent` is the direct parent entity.
- `q=` searches names, descriptions, serial/model numbers, manufacturers, notes, tags and custom
  fields. `q=#000-010` finds by asset id.
- **An entity's `updatedAt` does not change when an attachment is added or removed**, so sync
  must fetch every item's detail to see attachment changes.
- `PUT /v1/entities/{id}` is a **full replace**: fields left out are cleared (leaving out
  `assetId` wiped the asset id in the spike). Use GET-modify-PUT, or `PATCH` (only
  `entityTypeId`, `locationId`, `parentId`, `quantity`, `tagIds`). The companion does not edit
  items.
- Unknown id: `404 {"error": "Not Found"}`.

### Asset ids

- Format `000-123` (string). New entities get the next free id. `POST /v1/actions/ensure-asset-ids`
  fills in missing ones.
- `GET /v1/assets/{assetId}` returns a paginated `EntitySummary` list (0 or 1 entries; empty list,
  not 404, when unknown). The dash is optional (`000010` works).

## 2. Authentication

Every endpoint except `status`, `currencies`, login/register/password reset needs
`Authorization: <token>`. Two kinds of tokens:

| | Session token (login) | API key (new in 0.27) |
|---|---|---|
| Obtain | `POST /v1/users/login` `{"username": email, "password", "stayLoggedIn"}` | `POST /v1/users/self/api-keys` `{"name", "expiresAt"}` (needs an authenticated user) |
| Value | `"Bearer XXXX"` (the response already includes the `Bearer ` prefix) | `hb_...`, shown once |
| Lifetime | 7 days, 28 with `stayLoggedIn: true` | 30 days by default; any `expiresAt` you pass (e.g. `2099-01-01T00:00:00Z` was accepted) |
| Refresh | `GET /v1/users/refresh` returns `{"raw", "expiresAt", "attachmentToken"}` (no `Bearer ` prefix) and **revokes the old token**; new lifetime is 7 days | Not needed: refresh returns `400 "API keys do not require refresh"` |
| Sent as | header, cookie | **header only** (`Bearer hb_...` or bare `hb_...`), never cookie or query |
| Revoked by | logout, password change | `DELETE /v1/users/self/api-keys/{id}`; a password change does **not** revoke API keys |
| Rate limit | login is rate limited per client | none |

The login also returns an `attachmentToken` for `?access_token=` image/download URLs in a browser.
Session tokens are rejected in the query string. An API key has the same permissions as its user
(role `user`); there are no scopes.

**Decision for the companion:** use an **API key** of a dedicated Homebox user
(`HOMEBOX_API_KEY`). It survives restarts and password changes, needs no refresh, and keeps the
password out of the companion's env. Create it with an explicit `expiresAt` (e.g. one year) and
rotate it; the default 30 days would silently break sync. Username/password stays as a fallback:
the client then logs in with `stayLoggedIn`, refreshes before expiry, and logs in again on a 401.

## 3. Attachments

- Listed inside `EntityOut.attachments`:
  `{id, type, primary, title, mimeType, path, createdAt, updatedAt, thumbnail?}`.
- Types (`attachment.Type`): `attachment`, `photo`, `manual`, `warranty`, `receipt`
  (`thumbnail` is internal).
- `path` is `<group id>/documents/<blake3 keyed hash of the content>` (source): content-addressed
  and deduplicated within a group. It only changes when the bytes change, so it is a free change
  fingerprint. Homebox has no "replace file" operation: new bytes mean a new attachment id.
- **Download:** `GET /v1/entities/{id}/attachments/{attachment_id}` -> the raw bytes with the
  stored `Content-Type` and `Content-Disposition: inline; filename*=UTF-8''<title>`.
- **Upload:** `POST /v1/entities/{id}/attachments`, `multipart/form-data` with `file`, `name`
  (required, file name incl. extension; 422 without it), `type`, `primary`. Returns the whole
  `EntityOut` (201); the new attachment is in its `attachments` list (match by title/newest).
  Without `type` the attachment gets type `attachment`. `mimeType` is sniffed from the content
  by Homebox, not taken from the multipart part.
  Size limit `HBOX_WEB_MAX_UPLOAD_SIZE` (MB, default 10; our compose sets 100).
- **Update:** `PUT .../attachments/{attachment_id}` `{title, type, primary}`. **Delete:** `DELETE`
  -> 204.
- External link attachments (`POST .../attachments/external`) exist; they have no file to index.

The companion indexes attachments with `type == "manual"` (and `attachment`, the default type)
whose `mimeType` is `application/pdf` (and whose bytes start with `%PDF-`).

## 9. Companion implementation (#3)

- `companion/homebox/http.py`: `HomeboxHTTPClient` (API key or login + refresh, retries on
  connection errors and 502/503/504, 404 -> `KeyError`).
- `companion/homebox/cache.py`: `ItemCache`, tables `homebox_items` and `homebox_attachments`
  in the companion DB. Attachment id -> `content_hash`; the PDF is stored at
  `IngestService.path_for(content_hash)`.
- `companion/homebox/sync.py`: `HomeboxSync`, runs every `HOMEBOX_SYNC_INTERVAL` seconds
  (default 900, 0 = off) and on `POST /homebox/sync` (`?wait=true`, `?retry_failed=true`);
  `GET /homebox/sync` shows the last report. `item_hooks` run per synced item.
- `companion/homebox/maintenance.py`: `list_scheduled`, `reschedule`, `append_note`,
  `as_input`, `is_scheduled`.

## 4. Maintenance

Entry fields: `id, name, description, scheduledDate, completedDate, cost`.

- Dates are `YYYY-MM-DD`; an unset date is the empty string `""` (also accepted on input;
  RFC 3339 timestamps are accepted and truncated). `cost` is a **string** (`"12.5"`) on both
  input and output (Go `float64 ,string`); `"0"` when unset.
- Create: `POST /v1/entities/{id}/maintenance` (`name` required, plus at least one of
  `scheduledDate`/`completedDate`). Returns the entry without item id.
- Update: `PUT /v1/maintenance/{id}`: full replace (a field left out is cleared; the spike lost
  a description this way). There is no `GET /v1/maintenance/{id}`; find an entry via the lists.
- Delete: `DELETE /v1/maintenance/{id}`.
- List per item: `GET /v1/entities/{id}/maintenance?status=scheduled|completed|both`; list for
  the whole group: `GET /v1/maintenance?status=...`. Both return
  `{..., itemID, itemName}` (note the capital `ID`). Default status is `both`.
- **Scheduled vs completed is derived, not a state:** an entry is *scheduled* when
  `completedDate` is empty **or in the future**, otherwise *completed*. Scheduled lists sort by
  `scheduledDate` ascending, completed by `completedDate` descending.
- **Completing** = `PUT` with the same fields plus `completedDate` (today).
- **No recurrence.** There is no interval/repeat field. Completing an entry does not create the
  next one; the companion (#6) has to create the follow-up entry itself.

## 5. Calendar / ICS

There is **no ICS or calendar feed** in Homebox 0.27.1 (no route, no handler, nothing in the
frontend). #7 builds it.

## 6. Notifications (Shoutrrr)

- Notifiers are per user/group: `GET/POST /v1/notifiers` `{name, url, isActive}`,
  `PUT/DELETE /v1/notifiers/{id}`, `POST /v1/notifiers/test` `{url}`. URLs are Shoutrrr URLs
  (`ntfy://`, `discord://`, `telegram://`, `generic+https://` ...), validated against SSRF.
- What gets sent (source, `send-notifications` task): once a day, in the hour 08:00 of the
  **container's local time** (set `TZ`), Homebox sends one message per group listing entries
  whose `scheduledDate` is **exactly today** and that are not completed:
  `Homebox Maintenance for (<date>):\n - <name>`. No reminders ahead of time, nothing for
  overdue entries, no item names or links. #6 may add richer notifications.

## 7. Labels and QR codes

- Homebox builds absolute URLs from `HBOX_OPTIONS_HOSTNAME` (source `GetHBURL`): if set it is
  used as is (a scheme is added when missing: `https` if the request was TLS or a trusted proxy
  says so, else `http`); otherwise `X-Forwarded-Host` (with `HBOX_OPTIONS_TRUST_PROXY`), then the
  request's `Referer`, then the server URL.
- Asset label (`GET /v1/labelmaker/asset/{assetId}`) encodes `<base>/a/<assetId>`, e.g.
  `http://hb.example.test:7745/a/000-010`. The item label encodes `<base>/item/<entity id>`, the
  location label `<base>/location/<id>`.
- The frontend page `/a/<assetId>` redirects (behind login) to `/assets/<assetId>`, which opens
  the item. A QR target that lands in the companion needs our own URL scheme (see #8).
- `GET /v1/qrcode?data=<url>` renders any string as a QR PNG.

## 8. Other notes

- `GET /v1/status` (no auth) returns `{health, build: {version, commit}, allowRegistration, ...}`.
  Good for health checks and version gating.
- Errors are JSON `{"error": "..."}`; validation errors are a list `[{field, error}]` with 422.
- Unknown routes/methods return 405 with an empty body.
- Multi-group users can send `X-Tenant: <group id>`; without it the user's default group is used.
