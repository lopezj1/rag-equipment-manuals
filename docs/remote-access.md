# Remote access and the URL in QR codes

The companion and Homebox are LAN-only services on the home server (ports 8020 and 3100, see
`docs/deploy.md`). Away from home, phones reach them through the **wg-easy WireGuard VPN that
already runs on this host**. No new service (Tailscale, reverse proxy, tunnel) is needed.

## 1. Choose the address that goes into QR codes

A printed label cannot change, so choose one address that works **both at home and over the
VPN**, and keep it:

- **Recommended: the server's LAN address**, e.g. `http://192.168.1.10:8020`. At home the phone
  reaches it directly; over the VPN wg-easy routes the LAN through the server (see step 2).
  Give the server a DHCP reservation so the address does not change.
- Optional, nicer: a local DNS name served by the Pi-hole on this host (Local DNS > DNS
  Records, e.g. `companion.home` -> the LAN IP) and `http://companion.home:8020`. The phone
  must then use the Pi-hole for DNS both on Wi-Fi and on the VPN (`WG_DEFAULT_DNS`, step 2).
- Do **not** use the WireGuard address (`10.8.0.1`): it only works while the VPN is up.

Set it in the companion's `.env` (next to `~/docker/homebox/docker-compose.yml`):

```bash
LABELS_BASE_URL=http://192.168.1.10:8020          # printed in every QR code
LABELS_HOMEBOX_PUBLIC_URL=http://192.168.1.10:3100 # "Open in Homebox" links
```

and Homebox's own absolute URLs (its labels and links) in the same `.env`:

```bash
HOMEBOX_HOSTNAME=192.168.1.10:3100   # -> HBOX_OPTIONS_HOSTNAME
```

The compose file passes `HOMEBOX_HOSTNAME` to Homebox as `HBOX_OPTIONS_HOSTNAME`. Homebox adds
`http://` when the value has no scheme and builds its own label URLs from it (`<base>/a/<asset
id>`, `<base>/item/<id>`). Left empty, Homebox guesses from the request's `Referer`, so labels
printed from a VPN or `localhost` session would carry that address. Then `docker compose up -d`.

Check before printing: `/labels` shows the URL the codes will contain. If it says
`LABELS_BASE_URL is not set`, the codes use whatever address you opened the page with, which is
wrong if that was `localhost` or the VPN address.

## 2. Phone setup with wg-easy

1. Open the wg-easy web UI (port 51821 on the server, LAN only) and create a client per phone.
2. Install the WireGuard app (iOS App Store / Google Play) and scan the client's QR code from
   wg-easy.
3. Routing: wg-easy's default `WG_ALLOWED_IPS` is `0.0.0.0/0` (all traffic through home). To
   send only home traffic through the VPN, set `WG_ALLOWED_IPS=<LAN subnet>/24` in
   `~/docker/wireguard/docker-compose.yml` (for example `192.168.1.0/24`) before creating the
   clients. Either way the LAN address from step 1 is reachable.
4. DNS: for the Pi-hole name option set `WG_DEFAULT_DNS=<server LAN IP>`.
5. Make scanning seamless: in the WireGuard app enable **On-Demand** (iOS: activate on cellular
   and on Wi-Fi other than your home SSID; Android: use "Always-on VPN" in system settings or
   the app's tunnel toggle). Then a scan away from home just works.

Changing wg-easy settings recreates its container: do it when nobody is connected.

## 3. Why QR targets must not be public

- **No login.** The companion has no authentication: anyone who reaches `/item/...` can read
  your inventory and manuals, use the chat (LLM cost on your API key) and defer maintenance
  entries in Homebox.
- **Labels are public by nature.** A label is readable by every visitor, contractor or buyer of
  the equipment, and photos of it end up online. A printed URL cannot be revoked; only the
  network can protect it.
- **Asset ids are guessable** (`000-001`, `000-002`, ...), so a public item page would let anyone
  enumerate everything.

So the base URL is always a LAN or VPN address. The only thing the epic may expose publicly is
the calendar feed and its signed defer links, through #7's opt-in Cloudflare Tunnel profile;
that tunnel must route only those paths, never `/item`, `/labels`, `/chat` or Homebox.

## 4. Scan test

After printing, scan one label with the phone on home Wi-Fi and once on cellular with the VPN
on (iOS Camera, Android Camera / Google Lens). It must open the item page and its manual. With
the VPN off on cellular the page must **not** load: that is the expected, safe failure.
