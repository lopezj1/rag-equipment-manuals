"""Page count and a first-page thumbnail of a downloaded PDF (pypdfium2, CPU only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

THUMB_WIDTH = 240


class InvalidPdf(ValueError):
    """The file is not a PDF we can open (damaged, encrypted, empty)."""


@dataclass(frozen=True)
class PdfInfo:
    page_count: int
    thumbnail: Path


def inspect_pdf(path: Path, thumbnail: Path, *, width: int = THUMB_WIDTH) -> PdfInfo:
    """Count the pages of ``path`` and render page 1 as a PNG to ``thumbnail``.

    Blocking; call it via ``asyncio.to_thread``.
    """
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        raise InvalidPdf(f"cannot open the PDF ({exc})") from exc
    try:
        count = len(pdf)
        if count == 0:
            raise InvalidPdf("the PDF has no pages")
        page = pdf[0]
        try:
            scale = width / max(page.get_width(), 1.0)
            bitmap = page.render(scale=scale)
            try:
                image = bitmap.to_pil()
                thumbnail.parent.mkdir(parents=True, exist_ok=True)
                image.save(thumbnail, format="PNG", optimize=True)
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        pdf.close()
    return PdfInfo(page_count=count, thumbnail=thumbnail)
