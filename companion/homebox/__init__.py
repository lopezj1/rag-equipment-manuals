"""Homebox integration: domain models and the ``HomeboxClient`` protocol.

The real HTTP client, SQLite cache and sync job arrive with #3. Code against the protocol;
tests use ``tests.fakes.FakeHomebox``.
"""

from companion.homebox.client import HomeboxClient
from companion.homebox.models import Attachment, Item, MaintenanceEntry, MaintenanceEntryIn

__all__ = ["Attachment", "HomeboxClient", "Item", "MaintenanceEntry", "MaintenanceEntryIn"]
