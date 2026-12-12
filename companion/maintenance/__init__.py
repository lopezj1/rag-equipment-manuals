"""Maintenance schedule extraction from manuals (#6).

- ``extract``: retrieve maintenance chunks of an item's manuals and parse tasks with the LLM.
- ``store``: proposed/accepted/rejected tasks and meter readings in the companion DB.
- ``service``: review workflow; writes accepted tasks to Homebox as scheduled entries.
- ``schedule``: due-date math (calendar intervals, meter-based estimates).
- ``recurrence``: hook the Homebox sync calls to create the next entry after a completion.
"""

from companion.maintenance.service import MaintenanceError, MaintenanceService
from companion.maintenance.store import MaintenanceStore

__all__ = ["MaintenanceError", "MaintenanceService", "MaintenanceStore"]
