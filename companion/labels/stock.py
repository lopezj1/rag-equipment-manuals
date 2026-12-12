"""Label stock geometry. All lengths are PDF points (1/72 inch).

A stock is a page with a grid of ``cols`` x ``rows`` labels. Single labels for label printers
are a one-label page the size of the label, so the printer feeds one label per page.
"""

from __future__ import annotations

from dataclasses import dataclass

from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.units import inch, mm


@dataclass(frozen=True)
class Rect:
    x: float  # left, from the page's left edge
    y: float  # bottom, from the page's bottom edge (PDF coordinates)
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def top(self) -> float:
        return self.y + self.h


@dataclass(frozen=True)
class LabelStock:
    key: str
    title: str
    page_w: float
    page_h: float
    cols: int
    rows: int
    label_w: float
    label_h: float
    #: Distance from the page's left/top edge to the first label.
    left: float = 0.0
    top: float = 0.0
    #: Distance between the left (top) edges of neighbouring labels.
    pitch_x: float = 0.0
    pitch_y: float = 0.0

    @property
    def per_page(self) -> int:
        return self.cols * self.rows

    def label_rect(self, slot: int) -> Rect:
        """Rectangle of label ``slot`` (0-based, row by row from the top left)."""
        if not 0 <= slot < self.per_page:
            raise IndexError(slot)
        row, col = divmod(slot, self.cols)
        x = self.left + col * self.pitch_x
        y = self.page_h - self.top - row * self.pitch_y - self.label_h
        return Rect(x, y, self.label_w, self.label_h)

    def label_rects(self) -> list[Rect]:
        return [self.label_rect(i) for i in range(self.per_page)]


def _single(key: str, title: str, w: float, h: float) -> LabelStock:
    return LabelStock(key, title, w, h, 1, 1, w, h)


STOCKS: dict[str, LabelStock] = {
    s.key: s
    for s in (
        # 30-up US Letter address labels, 2 5/8" x 1" (Avery 5160/8160 and compatibles).
        LabelStock(
            "avery-5160",
            'Avery 5160 - Letter, 30 labels 2.625" x 1"',
            *LETTER,
            cols=3,
            rows=10,
            label_w=2.625 * inch,
            label_h=1 * inch,
            left=0.1875 * inch,
            top=0.5 * inch,
            pitch_x=2.75 * inch,
            pitch_y=1 * inch,
        ),
        # 21-up A4 address labels, 63.5 x 38.1 mm (Avery L7160 and compatibles).
        LabelStock(
            "avery-l7160",
            "Avery L7160 - A4, 21 labels 63.5 x 38.1 mm",
            *A4,
            cols=3,
            rows=7,
            label_w=63.5 * mm,
            label_h=38.1 * mm,
            left=7.25 * mm,
            top=15.15 * mm,
            pitch_x=66.04 * mm,
            pitch_y=38.1 * mm,
        ),
        _single("brother-62x29", "Label printer - 62 x 29 mm (Brother DK-11209)", 62 * mm, 29 * mm),
        _single(
            "dymo-30334", 'Label printer - 2.25" x 1.25" (Dymo 30334)', 2.25 * inch, 1.25 * inch
        ),
    )
}


def get_stock(key: str) -> LabelStock:
    try:
        return STOCKS[key]
    except KeyError:
        raise ValueError(f"unknown label stock {key!r}; choose one of {sorted(STOCKS)}") from None
