# Maintenance calendar (ICS feed) and defer

The companion publishes every scheduled (not yet completed) Homebox maintenance entry as an
iCalendar feed you can subscribe to from Google Calendar, Apple Calendar or Thunderbird. Each
event carries links to defer the task by a day, a week or a month.

## Endpoints

| Path | Reachable from | What |
|---|---|---|
| `GET /calendar.ics?token=<feed token>` | internet (tunnel) | the feed; `404` unless the token matches |
| `GET /calendar/defer?t=<signed token>` | internet (tunnel) | confirm page for a defer link; changes nothing |
| `POST /calendar/defer` (form `t`) | internet (tunnel) | performs the deferral the signed token names |
| `POST /calendar/defer/{entry_id}` (form `offset`, optional `item_id`) | LAN only | the defer button in the companion UI; returns an HTMX fragment |

Feed events:

- one all-day event per entry, on its `scheduled_date`; `UID` is `<entry id>@homebox-companion`,
  so moving an entry updates the existing event instead of adding a new one;
- title `<task> — <item>`, location = the item's Homebox location;
- description: the entry's notes, a link to the item page (`/item/{asset_id}`) and three defer
  links (1 day, 1 week, 1 month).

Completed entries and entries without a scheduled date are left out.

## Defer

`offset` is `1d`, `1w`, `1m` or `<n>d` (also `<n>w`, `<n>m`; up to 366 days, 52 weeks or 12
months). The scheduled date moves forward by that offset; months clamp to the month end
(31 January + 1m = 28/29 February). Each deferral appends a line to the entry's notes in
Homebox, for example:

```
Deferred by 1w on 2026-12-12 (2026-12-15 -> 2026-12-22)
```

The date in the note is "today" in `CALENDAR_TIMEZONE`.

The links in calendar events are HMAC-SHA256 signed with `CALENDAR_DEFER_SECRET` and encode the
entry, the item, the offset, the date the entry was scheduled on when the feed was generated,
and an expiry (`CALENDAR_DEFER_LINK_TTL_DAYS`, default 30; links are re-signed on every feed
fetch). They are single purpose (they can only defer that entry by that offset) and effectively
single use: once the entry has moved, the old link answers "already moved". Opening a link only
shows a confirmation page with a button; the deferral happens on the `POST`, so link previewers,
mail scanners and crawlers that fetch the URL cannot defer anything.

## Configuration

| Variable | Default | |
|---|---|---|
| `CALENDAR_FEED_TOKEN` | empty (feed disabled) | `openssl rand -hex 24`; compared in constant time |
| `CALENDAR_DEFER_SECRET` | empty (signed links disabled) | `openssl rand -hex 32`; rotating it invalidates every link already in calendars |
| `CALENDAR_PUBLIC_BASE_URL` | origin of the feed request | the tunnel origin, e.g. `https://hb-cal.example.com`; used for defer links |
| `CALENDAR_ITEM_BASE_URL` | `CALENDAR_PUBLIC_BASE_URL` | LAN/VPN origin for the item link, e.g. `http://172.16.60.150:8020` (item pages are not exposed through the tunnel) |
| `CALENDAR_TIMEZONE` | the host's `/etc/timezone` (`Etc/UTC` on the home server), else `UTC` | IANA name, e.g. `America/Chicago`; used for "today" in deferral notes and the feed's `X-WR-TIMEZONE` |
| `CALENDAR_DEFER_LINK_TTL_DAYS` | `30` | |

Events are all-day dates, so daylight-saving changes never shift them. In Docker the
container's `/etc/timezone` is the image's (`Etc/UTC`); set `CALENDAR_TIMEZONE` in `.env` to
use your local zone.

## Making the feed reachable for Google Calendar

Google Calendar fetches subscribed feeds from Google's servers, not from your phone, so a
LAN-only URL does not work. The stack has an opt-in Cloudflare Tunnel (`cloudflared`
sidecar, compose profile `tunnel`, see `docs/deploy.md`) that publishes **only the calendar
paths**. Everything else (chat, item pages, uploads, the LAN defer button) stays LAN only.

1. Cloudflare dashboard > Zero Trust > Networks > Tunnels > Create a tunnel (Cloudflared).
   Copy the token from the install command into `TUNNEL_TOKEN` in `~/docker/homebox/.env`.
2. In the tunnel, add one **Public hostname**:
   - Subdomain/domain: e.g. `hb-cal.example.com`
   - Path: `^/calendar(\.ics|/defer)$`
   - Service: `HTTP` `companion:8000`

   The path is a regular expression matched against the path only (the query string with the
   token is not part of it). It allows exactly `/calendar.ics` and `/calendar/defer`, and not
   `/calendar/defer/{entry_id}` (the unsigned LAN button). Requests that match no rule hit the
   tunnel's catch-all, which answers `404`. Do not add a hostname without a path.
3. Set `CALENDAR_FEED_TOKEN`, `CALENDAR_DEFER_SECRET`, `CALENDAR_PUBLIC_BASE_URL=https://hb-cal.example.com`
   and `CALENDAR_ITEM_BASE_URL=http://<server-lan-ip>:8020` in `.env`, then
   `docker compose --profile tunnel up -d`.
4. Check from outside the LAN (e.g. phone on mobile data):
   - `https://hb-cal.example.com/calendar.ics?token=<token>` downloads the feed;
   - `https://hb-cal.example.com/` and `https://hb-cal.example.com/health` return `404` from Cloudflare.

Optionally add a Cloudflare WAF rate-limit rule on the hostname. The feed token is a bearer
secret: anyone with the URL can read your maintenance schedule (not change it). To revoke,
change `CALENDAR_FEED_TOKEN` and re-subscribe.

## Adding it to Google Calendar

1. On a computer, open Google Calendar > **Other calendars** > **+** > **From URL**.
2. Paste `https://hb-cal.example.com/calendar.ics?token=<CALENDAR_FEED_TOKEN>` and click
   **Add calendar**. It appears as "Homebox maintenance" and syncs to the phone app.

Limitations of subscribed (ICS) calendars in Google Calendar:

- **Slow refresh.** Google re-fetches subscribed feeds on its own schedule, often every 12 hours
  or more, and ignores the feed's refresh hints. A deferral (or a new task) shows up in Homebox
  and the companion immediately, but in Google Calendar only after its next fetch. Apple
  Calendar and Thunderbird let you choose the refresh interval.
- **Read-only.** Dragging an event in Google Calendar does not change Homebox; use the defer
  links in the event description or the companion UI.

Pushing events through the Google Calendar API (OAuth) for immediate updates is not built; see
the follow-up issue linked from #7.
