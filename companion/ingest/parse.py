"""PDF parsing into page-tagged elements (headings, text, tables).

Two parsers produce the same ``Element`` list, so chunking does not depend on the parser:

- ``DoclingParser`` (default): docling's layout model finds headings and reading order, and
  its table model turns spec sheets (capacities, torque values) into real tables, rendered as
  markdown. Needs layout/table models (downloaded once into ``HF_HOME``), slow on CPU.
- ``PdfTextParser``: the text layer of each page via pypdfium2. No models, no headings, no
  tables; for tests, the benchmark's quick mode and as a fallback.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

    from companion.config import EmbeddingSettings

log = logging.getLogger(__name__)

ElementKind = Literal["heading", "text", "table"]


@dataclass(frozen=True)
class Element:
    """One block of a parsed PDF. ``page`` is 1-based."""

    kind: ElementKind
    text: str
    page: int
    #: Heading level (1 = top) for ``heading`` elements.
    level: int = 1


class Parser(Protocol):
    def parse(self, pdf_path: Path) -> list[Element]:
        """Elements in reading order. Blocking (CPU-bound); call it in a thread."""
        ...


class PdfTextParser:
    """The text layer of each page (pypdfium2, a docling dependency): one element per page."""

    def parse(self, pdf_path: Path) -> list[Element]:
        import pypdfium2 as pdfium

        elements: list[Element] = []
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            for index in range(len(pdf)):
                page = pdf[index]
                textpage = page.get_textpage()
                try:
                    text = textpage.get_text_bounded()
                finally:
                    textpage.close()
                    page.close()
                lines = [" ".join(line.split()) for line in text.splitlines()]
                text = "\n".join(line for line in lines if line)
                if text:
                    elements.append(Element("text", text, index + 1))
        finally:
            pdf.close()
        return elements


class DoclingParser:
    """docling with page provenance; tables exported as markdown.

    The converter (and its models) is built on first use and reused.
    """

    def __init__(self, *, ocr: bool = False, threads: int | None = None) -> None:
        self.ocr = ocr
        self.threads = threads
        self._converter: DocumentConverter | None = None
        self._lock = threading.Lock()

    def _get_converter(self) -> DocumentConverter:
        with self._lock:
            if self._converter is None:
                from docling.datamodel.accelerator_options import (
                    AcceleratorDevice,
                    AcceleratorOptions,
                )
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption

                options = PdfPipelineOptions(
                    do_ocr=self.ocr,
                    do_table_structure=True,
                    accelerator_options=AcceleratorOptions(
                        device=AcceleratorDevice.CPU, num_threads=self.threads or 2
                    ),
                )
                self._converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
                )
            return self._converter

    def parse(self, pdf_path: Path) -> list[Element]:
        from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem

        result = self._get_converter().convert(pdf_path)
        doc = result.document
        elements: list[Element] = []
        for item, _depth in doc.iterate_items():
            prov = getattr(item, "prov", None)
            if not prov:
                continue
            page = prov[0].page_no
            if isinstance(item, TableItem):
                md = item.export_to_markdown(doc=doc).strip()
                if md:
                    elements.append(Element("table", md, page))
            elif isinstance(item, TitleItem):
                if item.text.strip():
                    elements.append(Element("heading", item.text.strip(), page, 1))
            elif isinstance(item, SectionHeaderItem):
                if item.text.strip():
                    elements.append(Element("heading", item.text.strip(), page, item.level + 1))
            elif isinstance(item, TextItem):
                text = item.text.strip()
                if text:
                    elements.append(Element("text", text, page))
        return elements


def build_parser(settings: EmbeddingSettings) -> Parser:
    if settings.parser == "docling":
        return DoclingParser(ocr=settings.ocr, threads=settings.threads)
    if settings.parser == "pdf_text":
        return PdfTextParser()
    raise ValueError(f"unknown EMBEDDING_PARSER: {settings.parser!r} (docling | pdf_text)")
