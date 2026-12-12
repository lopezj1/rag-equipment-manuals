"""Recurrence hook for the Homebox sync (#3).

Homebox maintenance entries are one-off: completing a scheduled entry does not create the next
one. The companion therefore follows up each completed entry it created with the next one,
computed from the stored interval (``MaintenanceService.roll_forward``).

Wiring: the sync job calls ``on_item_synced`` once per item after refreshing it, e.g.

    from companion.maintenance.recurrence import on_item_synced
    for item in synced_items:
        await on_item_synced(services.maintenance, item.id)

Until the sync job calls it, the review page has a "Check for completed tasks" button that runs
the same function (``POST /maintenance/recur/{asset_id}``).
"""

from __future__ import annotations

import logging

from companion.homebox.models import MaintenanceEntry
from companion.maintenance.service import MaintenanceService

log = logging.getLogger(__name__)


async def on_item_synced(
    service: MaintenanceService | None, item_id: str
) -> list[MaintenanceEntry]:
    """Create next entries for the item's completed companion-scheduled tasks.

    Never raises: a failure is logged so one item cannot stop a sync run.
    """
    if service is None or service.homebox is None:
        return []
    try:
        created = await service.roll_forward(item_id)
    except Exception:
        log.exception("maintenance recurrence failed for item %s", item_id)
        return []
    if created:
        log.info("scheduled %d follow-up maintenance entries for item %s", len(created), item_id)
    return created
