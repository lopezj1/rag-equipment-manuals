"""Manual finder (#9): queries, ranking, Claude parsing, guarded fetches, attach and upload."""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Sequence

import httpx
import pypdfium2 as pdfium
import pytest
from anthropic.types.beta import BetaMessage

from companion.config import LLMSettings, SearchSettings, Settings
from companion.finder.base import Candidate, SearchError
from companion.finder.claude import WEB_SEARCH_TOOL, ClaudeWebSearchProvider, parse_candidates
from companion.finder.fetch import BlockedURL, FetchError, PdfFetcher, RobotsDisallowed
from companion.finder.query import build_queries, is_manufacturer_domain, rank_candidates
from companion.finder.service import FinderService
from companion.homebox.models import Item
from tests.fakes import FakeHomebox

PUBLIC_IP = "93.184.216.34"


def make_pdf(pages: int = 3) -> bytes:
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(612, 792)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# --- query building and ranking ------------------------------------------------------------


def test_queries_use_make_and_model():
    item = Item(id="i", name="Lawn tractor", manufacturer="John Deere", model_number="X350")
    queries = build_queries(item)
    assert queries[0] == "John Deere X350 owner's manual filetype:pdf"
    assert queries[1] == "John Deere X350 operator's manual pdf"


def test_queries_fall_back_to_name():
    assert build_queries(Item(id="i", name="Pressure  washer"))[0].startswith("Pressure washer ")
    q = build_queries(Item(id="i", name="Generator", model_number="EU2200i"))[0]
    assert q.startswith("Generator EU2200i owner's manual")
    q = build_queries(Item(id="i", name="Generator", manufacturer="Honda"))[0]
    assert q.startswith("Honda Generator ")


@pytest.mark.parametrize(
    ("url", "maker", "expected"),
    [
        ("https://www.deere.com/assets/x350.pdf", "John Deere", True),
        ("https://johndeere.com/manual.pdf", "John Deere", True),
        ("https://powerequipment.honda.com/x.pdf", "Honda Motor Co., Ltd.", True),
        ("https://www.stihlusa.com/manual.pdf", "STIHL", True),
        ("https://www.manualslib.com/manual/1.html", "John Deere", False),
        ("https://deere-parts.example.org/x.pdf", None, False),
        ("https://www.searsoutlet.com/a.pdf", "Husqvarna", False),
    ],
)
def test_manufacturer_domain(url, maker, expected):
    assert is_manufacturer_domain(url, maker) is expected


def test_ranking_prefers_manufacturer_then_pdf_and_dedupes():
    cands = [
        Candidate(title="Manualslib", url="https://www.manualslib.com/x350.html"),
        Candidate(title="Dealer PDF", url="https://dealer.example.com/x350.pdf"),
        Candidate(title="Deere page", url="https://www.deere.com/en/x350/"),
        Candidate(title="Deere PDF", url="https://www.deere.com/x350.pdf"),
        Candidate(title="dupe", url="https://www.deere.com/x350.pdf#page=2"),
        Candidate(title="evil", url="javascript:alert(1)"),
    ]
    ranked = rank_candidates(cands, "John Deere")
    assert [c.title for c in ranked] == ["Deere PDF", "Deere page", "Dealer PDF", "Manualslib"]
    assert ranked[0].domain == "deere.com"


# --- Claude web search provider (mocked SDK client) -----------------------------------------


def message(content: list[dict], stop_reason: str = "end_turn", **extra) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10},
            **extra,
        }
    )


def search_result(*results: tuple[str, str]) -> dict:
    return {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [
            {"type": "web_search_result", "url": u, "title": t, "encrypted_content": "x"}
            for t, u in results
        ],
    }


ANSWER = """I found the operator's manual on Deere's site.

```json
[{"title": "X350 Operator's Manual", "url": "https://www.deere.com/omgx.pdf",
  "snippet": "Official operator's manual for the X350."},
 {"title": "bad", "url": "ftp://example.com/x.pdf"}]
```"""


class FakeMessages:
    def __init__(self, replies: list[BetaMessage]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


class FakeAnthropic:
    def __init__(self, replies: list[BetaMessage]):
        self.messages = FakeMessages(replies)
        self.beta = self


def provider(replies: list[BetaMessage]) -> tuple[ClaudeWebSearchProvider, FakeMessages]:
    client = FakeAnthropic(replies)
    p = ClaudeWebSearchProvider(LLMSettings(), SearchSettings(max_uses=3), client=client)
    return p, client.messages


async def test_claude_provider_request_and_parsing():
    reply = message(
        [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "John Deere X350 owner's manual"},
            },
            search_result(
                ("Deere X350 page", "https://www.deere.com/x350/"),
                ("X350 Operator's Manual", "https://www.deere.com/omgx.pdf"),
            ),
            {
                "type": "text",
                "text": "The Deere page",
                "citations": [
                    {
                        "type": "web_search_result_location",
                        "url": "https://www.deere.com/x350/",
                        "title": "Deere X350 page",
                        "encrypted_index": "e",
                        "cited_text": "X350 lawn tractor support and manuals",
                    }
                ],
            },
            {"type": "text", "text": ANSWER},
        ]
    )
    p, calls = provider([reply])
    found = await p.search(["q1", "q2"], limit=5)

    assert [c.url for c in found] == [
        "https://www.deere.com/omgx.pdf",  # Claude's pick first
        "https://www.deere.com/x350/",
    ]
    assert found[0].snippet.startswith("Official operator's manual")
    assert found[1].snippet == "X350 lawn tractor support and manuals"
    call = calls.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["tools"] == [{"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": 3}]
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "medium"}
    assert "q1" in call["messages"][0]["content"] and "q2" in call["messages"][0]["content"]


async def test_claude_provider_resumes_pause_turn_with_container():
    paused = message(
        [search_result(("A", "https://a.example.com/a.pdf"))],
        stop_reason="pause_turn",
        container={"id": "cntr_1", "expires_at": "2026-12-12T00:00:00Z"},
    )
    done = message([search_result(("B", "https://b.example.com/b.pdf"))])
    p, calls = provider([paused, done])
    found = await p.search(["q"], limit=5)
    assert [c.title for c in found] == ["A", "B"]
    assert calls.calls[1]["container"] == "cntr_1"
    assert calls.calls[1]["messages"][-1]["role"] == "assistant"


async def test_claude_provider_error_block_arrives_as_200():
    err = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"},
    }
    p, _ = provider([message([err, {"type": "text", "text": "Sorry."}])])
    with pytest.raises(SearchError, match="max_uses_exceeded"):
        await p.search(["q"], limit=5)

    # Errors next to usable results are only logged.
    ok = message([err, search_result(("A", "https://a.example.com/a.pdf"))])
    assert [c.title for c in parse_candidates([ok], limit=5)] == ["A"]


async def test_claude_provider_refusal():
    p, _ = provider([message([], stop_reason="refusal")])
    with pytest.raises(SearchError, match="declined"):
        await p.search(["q"], limit=5)


# --- guarded fetches --------------------------------------------------------------------------


def fetcher(
    handler: Callable[[httpx.Request], httpx.Response],
    addrs: Sequence[str] = (PUBLIC_IP,),
    **settings,
) -> PdfFetcher:
    async def resolve(host: str, port: int) -> list[str]:
        return list(addrs)

    return PdfFetcher(
        SearchSettings(**settings), transport=httpx.MockTransport(handler), resolver=resolve
    )


def site(
    pdf: bytes = b"%PDF-1.7\n...",
    robots: str | int = "User-agent: *\nAllow: /\n",
    headers: dict | None = None,
    seen: list | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if request.url.path == "/robots.txt":
            if isinstance(robots, int):
                return httpx.Response(robots)
            return httpx.Response(200, text=robots)
        if request.url.path == "/moved":
            return httpx.Response(302, headers={"location": "/manual.pdf"})
        h = {"content-type": "application/pdf"} if headers is None else headers
        return httpx.Response(200, content=pdf, headers=h)

    return handler


async def test_fetch_pdf_ok_follows_redirect_and_sends_user_agent(tmp_path):
    seen: list[httpx.Request] = []
    f = fetcher(site(seen=seen))
    got = await f.fetch_pdf("https://maker.example.com/moved", tmp_path / "m.pdf")
    assert got.url == "https://maker.example.com/manual.pdf"
    assert (tmp_path / "m.pdf").read_bytes().startswith(b"%PDF-")
    assert all("rag-equipment-manuals" in r.headers["user-agent"] for r in seen)
    assert [r.url.path for r in seen] == ["/robots.txt", "/moved", "/manual.pdf"]


async def test_robots_disallow_is_respected(tmp_path):
    robots = "User-agent: rag-equipment-manuals-finder\nDisallow: /manuals/\n"
    seen: list[httpx.Request] = []
    f = fetcher(site(robots=robots, seen=seen))
    with pytest.raises(RobotsDisallowed):
        await f.fetch_pdf("https://maker.example.com/manuals/x.pdf", tmp_path / "m.pdf")
    assert [r.url.path for r in seen] == ["/robots.txt"]  # the PDF was never requested
    # Other paths on the same site are fine.
    await f.fetch_pdf("https://maker.example.com/other/x.pdf", tmp_path / "m.pdf")


async def test_robots_status_codes(tmp_path):
    # 404: no rules -> allowed. 503: assume disallow everything (RFC 9309).
    await fetcher(site(robots=404)).fetch_pdf("https://a.example.com/x.pdf", tmp_path / "a.pdf")
    with pytest.raises(RobotsDisallowed):
        await fetcher(site(robots=503)).fetch_pdf("https://b.example.com/x.pdf", tmp_path / "b")


@pytest.mark.parametrize(
    ("kwargs", "message_part"),
    [
        ({"headers": {"content-type": "text/html"}, "pdf": b"<html>"}, "text/html"),
        ({"pdf": b"GIF89a" + b"\0" * 2000}, "not a PDF"),
        ({"pdf": b"%PD"}, "not a PDF"),
        (
            {"headers": {"content-type": "application/pdf", "content-length": str(3 * 2**20)}},
            "larger than 1 MB",
        ),
        ({"pdf": b"%PDF-1.7\n" + b"0" * (2 * 2**20), "headers": {}}, "larger than 1 MB"),
    ],
)
async def test_type_magic_and_size_checks(tmp_path, kwargs, message_part):
    f = fetcher(site(**kwargs), max_download_mb=1)
    with pytest.raises(FetchError, match=message_part):
        await f.fetch_pdf("https://maker.example.com/x.pdf", tmp_path / "m.pdf")
    assert list(tmp_path.iterdir()) == []  # no partial files left


@pytest.mark.parametrize(
    ("url", "addrs"),
    [
        ("http://127.0.0.1/x.pdf", ()),
        ("http://[::1]/x.pdf", ()),
        ("http://169.254.169.254/latest/meta-data", ()),
        ("http://homebox.lan/x.pdf", ("192.168.1.20",)),
        ("http://nas.example.com/x.pdf", ("10.0.0.5",)),
        ("http://cgnat.example.com/x.pdf", ("100.64.1.1",)),
        ("http://mixed.example.com/x.pdf", (PUBLIC_IP, "172.16.0.1")),
        ("http://mapped.example.com/x.pdf", ("::ffff:192.168.1.1",)),
        ("ftp://maker.example.com/x.pdf", (PUBLIC_IP,)),
        ("file:///etc/passwd", (PUBLIC_IP,)),
        ("https://user:pw@maker.example.com/x.pdf", (PUBLIC_IP,)),
    ],
)
async def test_ssrf_guard_blocks_before_any_request(tmp_path, url, addrs):
    seen: list[httpx.Request] = []
    with pytest.raises(BlockedURL):
        await fetcher(site(seen=seen), addrs=addrs).fetch_pdf(url, tmp_path / "m.pdf")
    assert seen == []


async def test_redirect_to_private_address_is_blocked(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": "http://192.168.1.1/admin.pdf"})

    with pytest.raises(BlockedURL):
        await fetcher(handler).fetch_pdf("https://maker.example.com/x.pdf", tmp_path / "m.pdf")

    def to_ftp(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(301, headers={"location": "ftp://maker.example.com/x.pdf"})

    with pytest.raises(BlockedURL):
        await fetcher(to_ftp).fetch_pdf("https://maker.example.com/x.pdf", tmp_path / "m.pdf")


# --- service and web flow -------------------------------------------------------------------


class FakeSearchProvider:
    def __init__(self, candidates: list[Candidate]):
        self.candidates = candidates
        self.queries: list[Sequence[str]] = []

    async def search(self, queries: Sequence[str], *, limit: int) -> list[Candidate]:
        self.queries.append(list(queries))
        return self.candidates[:limit]


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_pdf(pages=3)


@pytest.fixture
def finder(client, settings, homebox: FakeHomebox, pdf_bytes) -> FinderService:
    provider = FakeSearchProvider(
        [
            Candidate(title="Manualslib", url="https://www.manualslib.com/x350.html"),
            Candidate(title="X350 Operator's Manual", url="https://www.deere.com/omgx.pdf"),
        ]
    )
    svc = FinderService(
        settings, homebox, provider, fetcher(site(pdf=pdf_bytes), addrs=(PUBLIC_IP,))
    )
    client.app.state.services.finder = svc
    return svc


def test_finder_flow_search_preview_attach(client, homebox: FakeHomebox, finder, pdf_bytes):
    item = homebox.add_item(
        "Lawn tractor", asset_id="000-042", manufacturer="John Deere", model_number="X350"
    )

    page = client.get("/finder/000-042")
    assert page.status_code == 200
    assert "Find a manual for Lawn tractor" in page.text

    r = client.post("/finder/000-042/search", data={"query": ""})
    assert r.status_code == 200
    assert r.text.index("deere.com") < r.text.index("manualslib.com")  # maker first
    assert finder.provider.queries == [build_queries(item)]

    r = client.post(
        "/finder/000-042/preview",
        data={"url": "https://www.deere.com/omgx.pdf", "title": "X350 Operator's Manual"},
    )
    assert r.status_code == 200, r.text
    assert "3 pages" in r.text
    key = r.text.split("/finder/thumb/", 1)[1].split(".png", 1)[0]
    thumb = client.get(f"/finder/thumb/{key}.png")
    assert thumb.status_code == 200 and thumb.content.startswith(b"\x89PNG")

    r = client.post(
        "/finder/000-042/attach",
        data={"url": "https://www.deere.com/omgx.pdf", "title": "X350 Operator's Manual"},
    )
    assert r.status_code == 200
    assert "Attached" in r.text
    assert "next Homebox sync" in r.text  # no /homebox/sync endpoint yet (#3)
    [att] = homebox.attachments.values()
    assert att.item_id == item.id and att.type == "manual"
    assert att.title == "X350 Operator's Manual (deere.com)"
    assert homebox.files[att.id] == pdf_bytes

    sources = (finder.cache_dir / "sources.jsonl").read_text().splitlines()
    record = json.loads(sources[0])
    assert record["url"] == "https://www.deere.com/omgx.pdf"
    assert record["attachment_id"] == att.id
    assert not list(finder.cache_dir.glob("*.pdf"))  # preview cache cleaned up


def test_attach_triggers_sync_and_item_notes_when_available(client, homebox, finder):
    homebox.add_item("Generator", asset_id="000-007", manufacturer="Honda")
    notes: list[tuple[str, str]] = []

    async def append_item_notes(item_id: str, text: str) -> None:
        notes.append((item_id, text))

    homebox.append_item_notes = append_item_notes

    @client.app.post("/homebox/sync")
    async def fake_sync() -> dict:
        return {}

    r = client.post("/finder/000-007/attach", data={"url": "https://www.deere.com/omgx.pdf"})
    assert 'hx-post="/homebox/sync"' in r.text
    assert notes and "https://www.deere.com/omgx.pdf" in notes[0][1]


def test_preview_error_is_shown(client, homebox, finder):
    homebox.add_item("Tractor", asset_id="000-001")
    r = client.post("/finder/000-001/preview", data={"url": "http://192.168.1.1/x.pdf"})
    assert r.status_code == 200
    assert "not a public internet address" in r.text


def test_unknown_item_is_404(client, finder):
    assert client.get("/finder/999-999").status_code == 404


def test_thumbnail_key_is_validated(client, finder):
    assert client.get("/finder/thumb/..%2F..%2Fsecret.png").status_code == 404
    assert client.get("/finder/thumb/" + "0" * 32 + ".png").status_code == 404


# --- direct uploads go to Homebox -------------------------------------------------------------


def test_upload_goes_to_homebox_item(client, homebox: FakeHomebox, indexer, settings):
    item = homebox.add_item("Chainsaw", asset_id="000-003")
    page = client.get(f"/documents/upload?item_id={item.id}")
    assert "Chainsaw" in page.text and "selected" in page.text

    pdf = make_pdf(1)
    r = client.post(
        "/documents",
        data={"item_id": item.id},
        files={"file": ("MS 250 manual.pdf", pdf, "application/pdf")},
    )
    assert r.status_code == 200
    assert "Attached" in r.text
    [att] = homebox.attachments.values()
    assert att.item_id == item.id and att.type == "manual" and att.title == "MS 250 manual"
    assert homebox.files[att.id] == pdf
    assert indexer.calls == []  # indexed by Homebox sync, not locally
    assert not settings.uploads_dir.exists() or not any(settings.uploads_dir.iterdir())


def test_upload_needs_item_and_pdf(client, homebox: FakeHomebox):
    item = homebox.add_item("Chainsaw")
    r = client.post("/documents", files={"file": ("m.pdf", make_pdf(1), "application/pdf")})
    assert "Pick the Homebox item" in r.text
    r = client.post(
        "/documents", data={"item_id": item.id}, files={"file": ("n.txt", b"hello", "text/plain")}
    )
    assert "not a PDF" in r.text
    r = client.post(
        "/documents", data={"item_id": "nope"}, files={"file": ("m.pdf", b"%PDF-1.4", "x")}
    )
    assert "No Homebox item" in r.text
    assert homebox.attachments == {}


def test_settings_defaults():
    s = Settings()
    assert s.search.max_download_mb == 50
    assert "rag-equipment-manuals" in s.search.user_agent
