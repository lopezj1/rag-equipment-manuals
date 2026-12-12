# Manual finder (#9)

Find an item's manual on the web, check it, and attach it to the item in Homebox. Homebox sync
(#3) then indexes it like any other manual attachment.

## Flow

1. Open `/finder/{asset_id}` (Homebox asset id such as `000-042`; an item id works too).
2. **Search the web**. With the box empty the query is built from the item's manufacturer and
   model number (`<make> <model> owner's manual filetype:pdf`, plus an `operator's manual pdf`
   variant); type your own query to override. Results are ranked: the manufacturer's own domain
   first (`deere.com` and `johndeere.com` both count for "John Deere"), direct `.pdf` links next.
3. **Preview** a candidate. Only now is it downloaded (with the checks below), then pypdfium2
   counts the pages and renders page 1 as a thumbnail. Previews are cached under
   `<data_dir>/finder/` (the 20 most recent).
4. **Attach to item** uploads the PDF to the Homebox item as a `manual` attachment titled
   `<title> (<domain>)`. If the app has `POST /homebox/sync` (#3), the page calls it right away;
   otherwise the manual is indexed on the next scheduled sync.

Direct uploads: `/documents/upload` picks an item and sends the PDF to Homebox the same way. Only
when Homebox is not configured does `POST /documents` keep the old local store-and-index path.

## Source tracking

Every attached manual gets a line in `<data_dir>/finder/sources.jsonl` (item, attachment, final
URL, requested URL, sha256, time). If the Homebox client offers
`append_item_notes(item_id, text)` (optional, outside the `HomeboxClient` protocol), the source
URL is also added to the item's notes in Homebox.

## Fetch rules

Applied to robots.txt, the PDF and every redirect hop:

- `http`/`https` only, no credentials in URLs, at most 5 redirects;
- SSRF guard: the host must resolve to public addresses only. Loopback, private/LAN, link-local
  (including `169.254.169.254`), CGNAT, multicast and reserved ranges are refused, so a search
  result cannot make the companion fetch Homebox, the router or a metadata endpoint;
- robots.txt is honoured for the User-Agent `rag-equipment-manuals-finder/0.1
  (+https://github.com/lopezj1/rag-equipment-manuals)` (RFC 9309: a 4xx robots.txt means no
  rules, a 5xx or unreachable one means everything is disallowed). Cached per site for a day;
- `SEARCH_FETCH_TIMEOUT_S` timeout (default 30 s);
- the PDF must answer 200 with a PDF-like or missing Content-Type, be at most
  `SEARCH_MAX_DOWNLOAD_MB` (default 50; checked on Content-Length and while streaming) and
  contain `%PDF-` in its first 1 KiB. pypdfium2 must be able to open it.

Known limit: the address check resolves the host, then httpx resolves it again to connect; a
DNS server that answers differently the second time (DNS rebinding) is not caught.

Site terms beyond robots.txt cannot be checked automatically. Links open in a new tab, so you
can look at the site before attaching.

## Search providers

`SearchProvider` (`companion/finder/base.py`) takes alternative queries and returns
`Candidate(title, url, snippet)` with a derived `domain`. `SEARCH_PROVIDER` picks one:

| Provider | Key | Notes |
|---|---|---|
| `claude_web_search` (default) | the Anthropic key (`ANTHROPIC_API_KEY`) | Claude (`LLM_MODEL`) runs the server-side `web_search` tool (`web_search_20260318`, `max_uses` = `SEARCH_MAX_USES`) and lists its picks as JSON; the raw search results are kept as further candidates. Search errors arrive as HTTP 200 result blocks and are reported when nothing usable came back. Uses `fallbacks: "default"` for refusals. |
| Brave Search, Tavily | their own API key | Not built. Add a class with `async search(queries, *, limit)` and a branch in `companion.finder.service.build_search_provider`. |

Cost: each search is one Claude request plus up to `SEARCH_MAX_USES` web searches (billed per
search by Anthropic). Lower `SEARCH_EFFORT` to `low` to reduce thinking tokens.

## Settings

| Variable | Default |
|---|---|
| `SEARCH_PROVIDER` | `claude_web_search` |
| `SEARCH_MAX_RESULTS` | `5` |
| `SEARCH_MAX_USES` | `5` |
| `SEARCH_EFFORT` | `medium` |
| `SEARCH_MAX_DOWNLOAD_MB` | `50` |
| `SEARCH_FETCH_TIMEOUT_S` | `30` |
| `SEARCH_USER_AGENT` | names the project and its repository |
