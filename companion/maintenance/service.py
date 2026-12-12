"""Maintenance workflow: propose (extract), review (edit/accept/reject), write to Homebox,
recur on completion, and re-estimate usage-based due dates from meter readings.

Nothing is written to Homebox before the user accepts a task.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import date

from companion.homebox.client import HomeboxClient
from companion.homebox.models import Item, MaintenanceEntry, MaintenanceEntryIn
from companion.llm.base import LLM
from companion.maintenance.extract import extract_tasks
from companion.maintenance.schedule import (
    add_interval,
    estimate_due_date,
    reading_at,
    readings_in,
    usage_rate,
)
from companion.maintenance.schema import (
    IntervalUnit,
    MaintenanceTask,
    MeterReading,
    TaskStatus,
)
from companion.maintenance.store import MaintenanceStore
from companion.retrieval.base import Retriever

log = logging.getLogger(__name__)

#: Fields the review screen may edit on a proposed task.
REVIEW_FIELDS = frozenset({"task", "interval_value", "interval_unit", "parts_fluids", "notes"})


class MaintenanceError(Exception):
    """A user-facing problem (bad state or input); the message is shown on the page."""


class HomeboxUnavailable(MaintenanceError):
    def __init__(self) -> None:
        super().__init__("Homebox is not configured, so nothing can be written to it.")


def entry_description(
    task: MaintenanceTask,
    *,
    manual_title: str | None = None,
    rate: float | None = None,
) -> str:
    """Description of the Homebox entry: interval, parts, notes and the page citation."""
    lines = [f"Every {task.interval_text}."]
    if task.parts_fluids:
        lines.append(f"Parts/fluids: {task.parts_fluids}")
    if task.notes:
        lines.append(f"Notes: {task.notes}")
    if task.attachment_id:
        src = manual_title or f"manual {task.attachment_id}"
        if task.page is not None:
            src += f", page {task.page} (/manuals/{task.attachment_id}.pdf#page={task.page})"
        lines.append(f"Source: {src}")
    if task.interval_unit.is_usage:
        last = (
            f"{task.last_done_reading:g} {task.interval_unit}"
            if task.last_done_reading is not None
            else "unknown"
        )
        rate_s = f"about {rate:.1f} {task.interval_unit}/day" if rate else "no usage rate yet"
        lines.append(
            f"Last done at {last}; due date estimated from meter readings ({rate_s}). "
            "It moves when new readings are entered."
        )
    lines.append("Scheduled by the Homebox companion.")
    return "\n".join(lines)


class MaintenanceService:
    def __init__(
        self,
        store: MaintenanceStore,
        retriever: Retriever,
        llm: LLM,
        homebox: HomeboxClient | None,
        *,
        today: Callable[[], date] = date.today,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.homebox = homebox
        self.today = today
        # Serialises Homebox writes so a double click or a concurrent sync cannot create an
        # entry twice.
        self._lock = asyncio.Lock()

    def _hb(self) -> HomeboxClient:
        if self.homebox is None:
            raise HomeboxUnavailable()
        return self.homebox

    # --- review ----------------------------------------------------------------------------

    def tasks(self, item_id: str) -> list[MaintenanceTask]:
        return self.store.list_tasks(item_id)

    async def propose(self, item: Item) -> list[MaintenanceTask]:
        """Extract tasks from the item's manuals and store the new ones as ``proposed``."""
        extracted = await extract_tasks(self.retriever, self.llm, item.id, item.name)
        return self.store.add_proposals(item.id, extracted)

    def _proposed(self, task_id: int) -> MaintenanceTask:
        task = self.store.get_task(task_id)
        if task.status is not TaskStatus.proposed:
            raise MaintenanceError(f"This task is already {task.status}.")
        return task

    def edit(self, task_id: int, **fields: object) -> MaintenanceTask:
        """Change a proposed task before accepting it."""
        self._proposed(task_id)
        unknown = set(fields) - REVIEW_FIELDS
        if unknown:
            raise MaintenanceError(f"Cannot edit {', '.join(sorted(unknown))}.")
        if "task" in fields and not str(fields["task"]).strip():
            raise MaintenanceError("The task needs a name.")
        if "interval_value" in fields and not float(fields["interval_value"]) > 0:  # type: ignore[arg-type]
            raise MaintenanceError("The interval must be greater than zero.")
        if "interval_unit" in fields:
            fields["interval_unit"] = str(IntervalUnit(fields["interval_unit"]))
        return self.store.update(task_id, **fields)

    def reject(self, task_id: int) -> MaintenanceTask:
        self._proposed(task_id)
        return self.store.update(task_id, status=TaskStatus.rejected)

    async def accept(
        self,
        task_id: int,
        *,
        last_done_date: date | None = None,
        last_done_reading: float | None = None,
    ) -> MaintenanceTask:
        """Accept a proposed task and write its next scheduled entry to Homebox.

        Calendar tasks are due one interval after ``last_done_date`` (default: today). Usage
        tasks are due when the meter is expected to pass ``last_done_reading`` (default: the
        latest reading) plus the interval; without enough readings the task is accepted but its
        Homebox entry waits for the next meter reading.
        """
        hb = self._hb()
        async with self._lock:
            task = self._proposed(task_id)
            if task.interval_unit.is_usage:
                if last_done_reading is None:
                    last_done_reading = self._latest_reading(task.item_id, task.interval_unit)
                task = task.model_copy(
                    update={"last_done_reading": last_done_reading, "last_done_date": None}
                )
            else:
                task = task.model_copy(update={"last_done_date": last_done_date or self.today()})
            # Homebox first: if the write fails the task stays proposed.
            entry, due = await self._write_entry(hb, task)
            return self.store.update(
                task_id,
                status=TaskStatus.accepted,
                last_done_date=task.last_done_date,
                last_done_reading=task.last_done_reading,
                entry_id=entry.id if entry else None,
                next_due=due,
            )

    # --- Homebox entries -------------------------------------------------------------------

    def _latest_reading(self, item_id: str, unit: IntervalUnit) -> float | None:
        points = readings_in(self.store.readings(item_id), unit)
        return points[-1][1] if points else None

    def due_date(self, task: MaintenanceTask) -> date | None:
        """Next due date of a task from its last service; None if it cannot be estimated."""
        if not task.interval_unit.is_usage:
            due = add_interval(
                task.last_done_date or self.today(), task.interval_value, task.interval_unit
            )
            # Homebox only notifies on the scheduled day itself, so never schedule in the past.
            return max(due, self.today())
        if task.last_done_reading is None:
            return None
        return estimate_due_date(
            self.store.readings(task.item_id),
            interval=task.interval_value,
            unit=task.interval_unit,
            baseline=task.last_done_reading,
            today=self.today(),
        )

    async def _manual_title(self, hb: HomeboxClient, task: MaintenanceTask) -> str | None:
        if not task.attachment_id:
            return None
        try:
            for a in await hb.list_attachments(task.item_id):
                if a.id == task.attachment_id:
                    return a.title
        except Exception:
            log.warning("could not list attachments of %s", task.item_id, exc_info=True)
        return None

    async def _write_entry(
        self, hb: HomeboxClient, task: MaintenanceTask
    ) -> tuple[MaintenanceEntry | None, date | None]:
        """Create or move the task's open Homebox entry. Returns the entry (None while a usage
        task has no estimate) and its due date."""
        due = self.due_date(task)
        if due is None:
            return None, None
        rate = (
            usage_rate(self.store.readings(task.item_id), task.interval_unit)
            if task.interval_unit.is_usage
            else None
        )
        entry_in = MaintenanceEntryIn(
            name=task.task,
            description=entry_description(
                task, manual_title=await self._manual_title(hb, task), rate=rate
            ),
            scheduled_date=due,
        )
        if task.entry_id:
            return await hb.update_maintenance(task.entry_id, entry_in), due
        return await hb.create_maintenance(task.item_id, entry_in), due

    # --- meter readings (usage-based intervals) --------------------------------------------

    def readings(self, item_id: str) -> list[MeterReading]:
        return self.store.readings(item_id)

    async def add_reading(
        self,
        item_id: str,
        value: float,
        unit: IntervalUnit,
        reading_date: date | None = None,
    ) -> MeterReading:
        """Record a meter reading, then re-estimate the item's open usage-based entries."""
        reading_date = reading_date or self.today()
        if value < 0:
            raise MaintenanceError("A meter reading cannot be negative.")
        if reading_date > self.today():
            raise MaintenanceError("A meter reading cannot be in the future.")
        before = [
            v for d, v in readings_in(self.store.readings(item_id), unit) if d <= reading_date
        ]
        if before and value < before[-1]:
            raise MaintenanceError(
                f"The meter cannot go backwards (last reading {before[-1]:g} {unit}). "
                "If the meter was replaced, see docs/maintenance.md."
            )
        reading = self.store.add_reading(item_id, reading_date, value, unit)
        if self.homebox is not None:
            await self.refresh_usage(item_id)
        return reading

    async def refresh_usage(self, item_id: str) -> list[MaintenanceTask]:
        """Re-estimate accepted usage-based tasks: create entries that were waiting for readings
        and move open entries whose estimated due date changed."""
        hb = self._hb()
        changed = []
        async with self._lock:
            for task in self.store.list_tasks(item_id, TaskStatus.accepted):
                if not task.interval_unit.is_usage:
                    continue
                if task.last_done_reading is None:
                    latest = self._latest_reading(item_id, task.interval_unit)
                    if latest is None:
                        continue
                    # First reading after accepting without one: treat it as the last service.
                    task = self.store.update(task.id, last_done_reading=latest)
                due = self.due_date(task)
                if due is None or due == task.next_due:
                    continue
                entry, due = await self._write_entry(hb, task)
                changed.append(
                    self.store.update(task.id, entry_id=entry.id if entry else None, next_due=due)
                )
        return changed

    # --- recurrence ------------------------------------------------------------------------

    async def roll_forward(self, item_id: str) -> list[MaintenanceEntry]:
        """Create the next entry for every accepted task whose open entry was completed.

        Homebox does not repeat maintenance entries itself, so this is called after each
        sync of an item (see ``companion.maintenance.recurrence``). The next due date counts
        from the completion date (calendar tasks) or from the meter reading on that date
        (usage tasks). Idempotent: a completed entry is followed up once.
        """
        hb = self._hb()
        created: list[MaintenanceEntry] = []
        async with self._lock:
            tasks = [t for t in self.store.list_tasks(item_id, TaskStatus.accepted) if t.entry_id]
            if not tasks:
                return created
            entries = {e.id: e for e in await hb.list_maintenance(item_id)}
            for task in tasks:
                entry = entries.get(task.entry_id or "")
                if entry is None:
                    log.warning(
                        "maintenance entry %s of task %d is gone from Homebox; not recurring",
                        task.entry_id,
                        task.id,
                    )
                    continue
                # Homebox counts a future completed date as still scheduled.
                if entry.completed_date is None or entry.completed_date > self.today():
                    continue
                done = entry.completed_date
                update: dict[str, object] = {
                    "last_done_date": done,
                    "entry_id": None,
                    "next_due": None,
                }
                if task.interval_unit.is_usage:
                    update["last_done_reading"] = reading_at(
                        self.store.readings(item_id), task.interval_unit, done
                    )
                task = self.store.update(task.id, **update)
                new_entry, due = await self._write_entry(hb, task)
                self.store.update(
                    task.id, entry_id=new_entry.id if new_entry else None, next_due=due
                )
                if new_entry is not None:
                    created.append(new_entry)
        return created
