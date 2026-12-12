"""QR labels (#8): URL payloads, stock geometry, the PDF, routes and item-page partials."""

from __future__ import annotations

from datetime import date

import pytest

from companion.config import LabelSettings, Settings
from companion.homebox.models import Item, MaintenanceEntry, MaintenanceEntryIn
from companion.labels.context import item_page_context, next_scheduled, pick_manual
from companion.labels.pdf import LabelData, build_qr, qr_rect, render_labels, text_rect
from companion.labels.stock import STOCKS, get_stock
from companion.labels.urls import homebox_item_url, item_url, manual_url
from companion.web.deps import templates

BASE = "http://10.8.0.1:8020"

# --- URLs -----------------------------------------------------------------------------------


def test_item_url():
    assert item_url(BASE, "000-123") == f"{BASE}/item/000-123"
    assert item_url(BASE + "/", "000-123") == f"{BASE}/item/000-123"
    assert item_url("https://h/companion/", "a b/c") == "https://h/companion/item/a%20b%2Fc"
    with pytest.raises(ValueError):
        item_url("10.8.0.1:8020", "000-123")
    with pytest.raises(ValueError):
        item_url(BASE, "")


def test_other_urls():
    assert homebox_item_url("", "uuid-1") is None
    assert homebox_item_url("http://nas:3100/", "uuid-1") == "http://nas:3100/item/uuid-1"
    assert manual_url("att-1") == "/manuals/att-1.pdf"
    assert manual_url("att-1", 42) == "/manuals/att-1.pdf#page=42"


def test_qr_payload_is_the_url():
    url = item_url(BASE, "000-123")
    qr = build_qr(url)
    assert [d.data for d in qr.data_list] == [url.encode()]
    # small enough that 1" labels stay scannable (version 3 = 29 modules)
    assert qr.version <= 4


# --- stock geometry --------------------------------------------------------------------------


@pytest.mark.parametrize("stock", STOCKS.values(), ids=STOCKS.keys())
def test_labels_fit_on_the_page_without_overlap(stock):
    rects = stock.label_rects()
    assert len(rects) == stock.per_page
    for r in rects:
        assert r.x >= 0 and r.right <= stock.page_w + 1e-6
        assert r.y >= 0 and r.top <= stock.page_h + 1e-6
        q, t = qr_rect(r), text_rect(r)
        # QR code and text inside the label, side by side
        assert r.x < q.x and q.right < t.x and t.right < r.right
        assert r.y <= q.y and q.top <= r.top and r.y < t.y and t.top < r.top
        assert q.w == pytest.approx(q.h)
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert (
                a.right <= b.x + 1e-6
                or b.right <= a.x + 1e-6
                or (a.top <= b.y + 1e-6 or b.top <= a.y + 1e-6)
            )


def test_avery_5160_geometry():
    s = get_stock("avery-5160")
    assert (s.page_w, s.page_h, s.per_page) == (612, 792, 30)
    first, last = s.label_rect(0), s.label_rect(29)
    assert (first.x, first.top) == pytest.approx((13.5, 792 - 36))  # 3/16" side, 1/2" top
    assert last.right == pytest.approx(612 - 13.5)
    assert last.y == pytest.approx(36)
    assert first.w == pytest.approx(189) and first.h == pytest.approx(72)


def test_l7160_margins_are_symmetric():
    s = get_stock("avery-l7160")
    assert s.per_page == 21
    assert s.label_rect(20).y == pytest.approx(s.page_h - s.label_rect(0).top, abs=0.1)


def test_unknown_stock():
    with pytest.raises(ValueError, match="avery-5160"):
        get_stock("nope")


# --- PDF ------------------------------------------------------------------------------------


def _labels(n: int) -> list[LabelData]:
    return [
        LabelData(f"Item number {i}", f"000-{i:03d}", item_url(BASE, f"000-{i:03d}"))
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("stock", "n", "start", "pages"),
    [
        ("avery-5160", 1, 0, 1),
        ("avery-5160", 30, 0, 1),
        ("avery-5160", 31, 0, 2),
        ("avery-5160", 25, 10, 2),
        ("avery-l7160", 42, 0, 2),
        ("brother-62x29", 3, 0, 3),
    ],
)
def test_page_count(stock, n, start, pages):
    pdfium = pytest.importorskip("pypdfium2")
    pdf = render_labels(_labels(n), get_stock(stock), start=start)
    assert pdf.startswith(b"%PDF")
    doc = pdfium.PdfDocument(pdf)
    assert len(doc) == pages
    s = get_stock(stock)
    assert doc[0].get_size() == pytest.approx((s.page_w, s.page_h))


def test_start_out_of_range():
    with pytest.raises(ValueError):
        render_labels(_labels(1), get_stock("avery-5160"), start=30)


def test_text_lands_in_its_label():
    pdfium = pytest.importorskip("pypdfium2")
    stock = get_stock("avery-5160")
    doc = pdfium.PdfDocument(render_labels(_labels(5), stock, start=2))
    text = doc[0].get_textpage()
    assert text.get_text_bounded(*_box(stock.label_rect(0))).strip() == ""
    for i in range(5):
        inside = text.get_text_bounded(*_box(stock.label_rect(i + 2)))
        assert f"Item number {i}" in inside and f"000-{i:03d}" in inside


def _box(r):
    return (r.x, r.y, r.right, r.top)


def test_long_names_are_shortened():
    pdfium = pytest.importorskip("pypdfium2")
    stock = get_stock("avery-5160")
    name = "Very long equipment name " * 6
    doc = pdfium.PdfDocument(render_labels([LabelData(name, "000-001", BASE)], stock))
    inside = doc[0].get_textpage().get_text_bounded(*_box(stock.label_rect(0)))
    assert "..." in inside and "000-001" in inside


@pytest.mark.parametrize("key", ["avery-5160", "brother-62x29"])
def test_rendered_qr_codes_decode(key):
    """Rasterise the PDF like a printer would and decode every label's QR code."""
    pdfium = pytest.importorskip("pypdfium2")
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    stock = get_stock(key)
    labels = _labels(min(stock.per_page, 6))
    doc = pdfium.PdfDocument(render_labels(labels, stock))
    scale = 300 / 72  # 300 dpi
    for i, label in enumerate(labels):
        page = doc[i if stock.per_page == 1 else 0]
        gray = np.array(page.render(scale=scale, grayscale=True).to_pil())
        r = stock.label_rect(0 if stock.per_page == 1 else i)
        top = int((stock.page_h - r.top) * scale)
        crop = gray[top : top + int(r.h * scale), int(r.x * scale) : int(r.right * scale)]
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(crop)
        assert decoded == label.url


# --- item-page context and partials ---------------------------------------------------------


def _entry(id_, scheduled=None, completed=None, name="Change oil"):
    return MaintenanceEntry(
        id=id_, item_id="i1", name=name, scheduled_date=scheduled, completed_date=completed
    )


def test_next_scheduled():
    entries = [
        _entry("done", date(2026, 1, 1), date(2026, 1, 2)),
        _entry("later", date(2027, 5, 1)),
        _entry("soon", date(2026, 12, 20)),
        _entry("log", None, date(2026, 3, 1)),
    ]
    assert next_scheduled(entries).id == "soon"
    assert next_scheduled([]) is None


def test_pick_manual(homebox):
    item = homebox.add_item("Mower")
    homebox.add_attachment(item.id, "photo", type="photo")
    first = homebox.add_attachment(item.id, "Parts list")
    assert pick_manual(homebox.attachments.values()).id == first.id
    primary = homebox.add_attachment(item.id, "Owner manual", primary=True)
    assert pick_manual(homebox.attachments.values()).id == primary.id


async def test_item_page_context(homebox, tmp_path):
    item = homebox.add_item("Tractor", asset_id="000-007")
    att = homebox.add_attachment(item.id, "Manual")
    e = await homebox.create_maintenance(
        item.id, MaintenanceEntryIn(name="Change oil", scheduled_date=date(2026, 12, 1))
    )
    settings = Settings(
        data_dir=tmp_path, labels=LabelSettings(homebox_public_url="http://nas:3100")
    )
    ctx = await item_page_context(item, homebox, settings, today=date(2026, 12, 12))
    assert ctx["next_entry"].id == e.id and ctx["next_entry_overdue"] is True
    assert ctx["manual_url"] == f"/manuals/{att.id}.pdf"
    assert ctx["homebox_item_url"] == f"http://nas:3100/item/{item.id}"
    assert ctx["label_url"] == "/labels?asset_id=000-007"
    assert [q.label for q in ctx["quick_questions"]] == ["Oil", "Filters", "Belts"]
    assert "Tractor" in ctx["quick_questions"][0].question


async def test_item_page_context_without_homebox(tmp_path):
    item = Item(id="i1", name="Saw")
    ctx = await item_page_context(item, None, Settings(data_dir=tmp_path))
    assert ctx["next_entry"] is None and ctx["manual_url"] is None
    assert ctx["homebox_item_url"] is None and ctx["label_url"] is None


def _render(name: str, **ctx) -> str:
    return templates.get_template(f"partials/{name}.html").render(**ctx)


def test_next_maintenance_partial():
    item = Item(id="i1", name="Tractor")
    html = _render(
        "next_maintenance",
        item=item,
        next_entry=_entry("mnt-9", date(2026, 12, 1), name="Grease <fittings>"),
        next_entry_overdue=True,
    )
    assert "Grease &lt;fittings&gt;" in html
    assert 'datetime="2026-12-01"' in html and "overdue" in html
    assert html.count('hx-post="/calendar/defer/mnt-9"') == 3
    for offset in ("1d", "1w", "1m"):
        assert f'hx-vals=\'{{"offset": "{offset}"}}\'' in html
    assert 'hx-target="#next-maintenance-result"' in html
    assert 'id="next-maintenance-result"' in html


def test_defer_sends_item_id_and_swaps_errors():
    html = _render(
        "next_maintenance",
        item=Item(id="i1", name="Tractor"),
        next_entry=_entry("mnt-9", date(2026, 12, 1)),
    )
    form = html[html.index('<form class="defer"') : html.index("</form>")]
    assert '<input type="hidden" name="item_id" value="i1">' in form
    assert form.count('<button type="button"') == 3  # no native submit, htmx posts the form
    assert "hx-on::before-swap=" in form
    assert "s >= 400 && s < 500" in form and "event.detail.shouldSwap = true" in form
    assert "event.detail.isError = false" in form


def test_next_maintenance_partial_empty():
    html = _render("next_maintenance", item=Item(id="i1", name="Tractor"))
    assert "Nothing scheduled for Tractor" in html and "hx-post" not in html


def test_item_actions_partial():
    from companion.labels.context import quick_questions

    item = Item(id="i1", name='Mower "X"', asset_id="000-002")
    html = _render(
        "item_actions",
        item=item,
        manual_url="/manuals/att-1.pdf",
        homebox_item_url="http://nas:3100/item/i1",
        label_url="/labels?asset_id=000-002",
        quick_questions=quick_questions(item),
    )
    assert 'href="/manuals/att-1.pdf"' in html and "Open manual" in html
    assert 'href="http://nas:3100/item/i1"' in html
    assert 'href="/labels?asset_id=000-002"' in html
    assert html.count('class="secondary quick-q"') == 3
    assert "Mower &#34;X&#34;" in html  # attribute-safe
    assert "[name=question]" in html
    assert "Find manual online" not in html  # a manual exists


def test_item_actions_partial_minimal():
    html = _render("item_actions", item=Item(id="i1", name="Saw"))
    assert "No manual attached yet" in html
    assert "Find manual online" not in html  # no asset id, no finder link
    html = _render("item_actions", item=Item(id="i1", name="Saw", asset_id="000-004"))
    assert 'href="/finder/000-004">Find manual online' in html
    assert "Open in Homebox" not in html and "Print label" not in html and "quick-q" not in html


def test_partials_render_inside_an_item_page():
    """The include contract #5's item.html uses."""
    env = templates.env
    page = env.from_string(
        '{% include "partials/next_maintenance.html" ignore missing %}'
        '{% include "partials/item_actions.html" ignore missing %}'
    )
    html = page.render(item=Item(id="i1", name="Saw"), next_entry=None)
    assert 'id="next-maintenance"' in html and "item-actions" in html


# --- routes ---------------------------------------------------------------------------------


@pytest.fixture
def seeded(homebox):
    homebox.add_item("Tractor", asset_id="000-001", location="Barn")
    homebox.add_item("Mower", asset_id="000-002", location="Barn")
    homebox.add_item("Saw", asset_id="000-003", location="Garage")
    homebox.add_item("Ladder", location="Garage")
    return homebox


def test_labels_page(client, seeded):
    r = client.get("/labels", params={"asset_id": "000-002"})
    assert r.status_code == 200
    assert "Barn" in r.text and "Garage" in r.text
    assert 'value="000-002" checked' in r.text and 'value="000-001">' in r.text
    assert "Ladder" in r.text  # listed as missing an asset id
    assert "LABELS_BASE_URL is not set" in r.text
    assert "http://testserver/item/000-001" in r.text
    assert 'value="avery-5160" selected' in r.text


def _asset_ids_on_first_page(pdf: bytes) -> list[str]:
    pdfium = pytest.importorskip("pypdfium2")
    text = pdfium.PdfDocument(pdf)[0].get_textpage().get_text_bounded()
    return [line for line in text.split() if line.startswith("000-")]


def test_labels_pdf_by_items_and_location(client, seeded, settings):
    settings.labels.base_url = BASE
    r = client.get("/labels.pdf", params={"asset_id": ["000-003"], "location": "Barn"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert 'filename="labels-avery-5160.pdf"' in r.headers["content-disposition"]
    assert _asset_ids_on_first_page(r.content) == ["000-001", "000-002", "000-003"]


def test_labels_pdf_single_stock(client, seeded):
    pdfium = pytest.importorskip("pypdfium2")
    r = client.get("/labels.pdf", params={"location": "Barn", "stock": "brother-62x29"})
    assert r.status_code == 200 and len(pdfium.PdfDocument(r.content)) == 2


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"asset_id": "nope"},
        {"location": "Garage", "asset_id": "zzz", "stock": "bad"},
        {"asset_id": "000-001", "start": "30"},
    ],
)
def test_labels_pdf_bad_requests(client, seeded, params):
    assert client.get("/labels.pdf", params=params).status_code == 400


def test_labels_without_homebox(settings, indexer, retriever, llm):
    from fastapi.testclient import TestClient

    from companion.web import create_app

    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm, homebox=None)
    with TestClient(app) as c:
        assert c.get("/labels").status_code == 503
        assert c.get("/labels.pdf", params={"asset_id": "000-001"}).status_code == 503
