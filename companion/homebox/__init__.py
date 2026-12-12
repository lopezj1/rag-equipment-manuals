"""Homebox integration: domain models and the ``HomeboxClient`` protocol.

Code against the protocol; tests use ``tests.fakes.FakeHomebox``. The real client is
``companion.homebox.http.HomeboxHTTPClient``, the item cache ``companion.homebox.cache``, the
sync job ``companion.homebox.sync`` and shared maintenance helpers
``companion.homebox.maintenance`` (API facts: ``docs/homebox-api.md``).
"""

from companion.homebox.client import HomeboxClient
from companion.homebox.models import Attachment, Item, MaintenanceEntry, MaintenanceEntryIn

__all__ = ["Attachment", "HomeboxClient", "Item", "MaintenanceEntry", "MaintenanceEntryIn"]
