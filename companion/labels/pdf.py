"""Label sheet PDF: a QR code with the item name and asset id on each label."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import qrcode
import qrcode.constants
from reportlab.lib.units import inch
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from companion.labels.stock import LabelStock, Rect

#: Quiet zone around the QR code, in modules. The spec asks for 4; the label's white margin
#: adds to it, and 2 keeps the code larger on 1" labels.
QR_BORDER = 2
#: Inner padding of every label (keeps printing clear of die-cut edges).
PADDING = 0.06 * inch
NAME_FONT = "Helvetica"
ID_FONT = "Helvetica-Bold"


@dataclass(frozen=True)
class LabelData:
    name: str
    asset_id: str
    url: str


def build_qr(url: str) -> qrcode.QRCode:
    """The QR code for ``url`` (error correction M: survives smudges on a garage shelf)."""
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=QR_BORDER)
    qr.add_data(url)
    qr.make(fit=True)
    return qr


def qr_rect(label: Rect) -> Rect:
    """Where the QR code goes: a square at the left of the label."""
    side = min(label.h - 2 * PADDING, label.w * 0.5)
    return Rect(label.x + PADDING, label.y + (label.h - side) / 2, side, side)


def text_rect(label: Rect) -> Rect:
    q = qr_rect(label)
    x = q.right + PADDING
    return Rect(x, label.y + PADDING, label.right - PADDING - x, label.h - 2 * PADDING)


def _draw_qr(c: Canvas, url: str, box: Rect) -> None:
    matrix = build_qr(url).get_matrix()
    n = len(matrix)
    module = box.w / n
    c.setFillColorRGB(0, 0, 0)
    for r, row in enumerate(matrix):
        y = box.top - (r + 1) * module
        col = 0
        while col < n:  # one rectangle per horizontal run of dark modules
            if row[col]:
                start = col
                while col < n and row[col]:
                    col += 1
                c.rect(box.x + start * module, y, (col - start) * module, module, 0, 1)
            else:
                col += 1


def _fit(text: str, font: str, size: float, width: float) -> str:
    if stringWidth(text, font, size) <= width:
        return text
    while text and stringWidth(text + "...", font, size) > width:
        text = text[:-1]
    return text.rstrip() + "..."


def _wrap(text: str, font: str, size: float, width: float, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    while words and len(lines) < max_lines:
        line = words.pop(0)
        while words and stringWidth(f"{line} {words[0]}", font, size) <= width:
            line = f"{line} {words.pop(0)}"
        lines.append(line)
    if words:  # did not fit: ellipsize the last line
        lines[-1] = _fit(f"{lines[-1]} {' '.join(words)}", font, size, width)
    return [_fit(line, font, size, width) for line in lines]


def _draw_text(c: Canvas, label: LabelData, box: Rect) -> None:
    id_size = min(11.0, box.h * 0.28)
    name_size = min(10.0, box.h * 0.22)
    leading = name_size * 1.15
    max_lines = max(1, int((box.h - id_size * 1.4) // leading))
    lines = _wrap(label.name, NAME_FONT, name_size, box.w, min(max_lines, 3))
    block_h = len(lines) * leading + id_size * 1.4
    y = box.y + (box.h + block_h) / 2 - name_size  # vertically centred block
    c.setFont(NAME_FONT, name_size)
    for line in lines:
        c.drawString(box.x, y, line)
        y -= leading
    c.setFont(ID_FONT, id_size)
    c.drawString(box.x, y - id_size * 0.3, _fit(label.asset_id, ID_FONT, id_size, box.w))


def render_labels(
    labels: Sequence[LabelData], stock: LabelStock, *, start: int = 0, title: str = "Labels"
) -> bytes:
    """A PDF with one label per entry, filling ``stock`` row by row.

    ``start`` skips that many slots on the first page, to reuse a partly used sheet.
    """
    if not 0 <= start < stock.per_page:
        raise ValueError(f"start must be between 0 and {stock.per_page - 1}")
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(stock.page_w, stock.page_h), pageCompression=1)
    c.setTitle(title)
    c.setCreator("Homebox companion")
    slot = start
    for label in labels:
        if slot == stock.per_page:
            c.showPage()
            slot = 0
        rect = stock.label_rect(slot)
        _draw_qr(c, label.url, qr_rect(rect))
        _draw_text(c, label, text_rect(rect))
        slot += 1
    c.showPage()
    c.save()
    return buf.getvalue()
