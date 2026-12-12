"""Ingestion: store manuals by content hash and index each distinct file exactly once."""

from companion.ingest.base import Indexer
from companion.ingest.ledger import Document, DocumentStatus, IngestLedger
from companion.ingest.service import IngestService, InvalidUpload, local_attachment_id, sha256_hex

__all__ = [
    "Document",
    "DocumentStatus",
    "Indexer",
    "IngestLedger",
    "IngestService",
    "InvalidUpload",
    "local_attachment_id",
    "sha256_hex",
]
