"""SQLite storage for proposed/accepted maintenance tasks and meter readings.

Lives in the companion DB (``Settings.db_path``) next to the ingest ledger, in its own tables.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, date, datetime
from pathlib import Path

from companion.maintenance.schema import (
    ExtractedTask,
    IntervalUnit,
    MaintenanceTask,
    MeterReading,
    TaskStatus,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS maintenance_tasks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id           TEXT NOT NULL,
    task              TEXT NOT NULL,
    interval_value    REAL NOT NULL,
    interval_unit     TEXT NOT NULL,
    parts_fluids      TEXT NOT NULL DEFAULT '',
    notes             TEXT NOT NULL DEFAULT '',
    attachment_id     TEXT,
    page              INTEGER,
    status            TEXT NOT NULL,
    last_done_date    TEXT,
    last_done_reading REAL,
    entry_id          TEXT,
    next_due          TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS maintenance_tasks_item ON maintenance_tasks (item_id, status);
CREATE TABLE IF NOT EXISTS meter_readings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id      TEXT NOT NULL,
    reading_date TEXT NOT NULL,
    value        REAL NOT NULL,
    unit         TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS meter_readings_item ON meter_readings (item_id, reading_date);
"""

#: Columns a caller may change with ``update``.
EDITABLE = frozenset(
    {
        "task",
        "interval_value",
        "interval_unit",
        "parts_fluids",
        "notes",
        "status",
        "last_done_date",
        "last_done_reading",
        "entry_id",
        "next_due",
    }
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sql_value(v: object) -> object:
    if isinstance(v, date):
        return v.isoformat()
    return v


class MaintenanceStore:
    """Thread-safe; one connection guarded by a lock (like ``IngestLedger``)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- tasks -----------------------------------------------------------------------------

    def add_proposals(self, item_id: str, tasks: list[ExtractedTask]) -> list[MaintenanceTask]:
        """Store extracted tasks as ``proposed``. Tasks already known for the item (same name
        and interval, in any status) are skipped, so re-running extraction adds only new ones."""
        existing = {
            (t.task.lower().strip(), t.interval_value, t.interval_unit)
            for t in self.list_tasks(item_id)
        }
        now = _now()
        ids = []
        with self._lock, self._conn:
            for t in tasks:
                key = (t.task.lower().strip(), t.interval_value, t.interval_unit)
                if key in existing:
                    continue
                existing.add(key)
                cur = self._conn.execute(
                    """INSERT INTO maintenance_tasks (item_id, task, interval_value, interval_unit,
                           parts_fluids, notes, attachment_id, page, status, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        item_id,
                        t.task,
                        t.interval_value,
                        str(t.interval_unit),
                        t.parts_fluids,
                        t.notes,
                        t.attachment_id or None,
                        t.page,
                        TaskStatus.proposed,
                        now,
                        now,
                    ),
                )
                ids.append(cur.lastrowid)
        return [self.get_task(i) for i in ids]

    def get_task(self, task_id: int) -> MaintenanceTask:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM maintenance_tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(task_id)
        return MaintenanceTask(**dict(row))

    def list_tasks(
        self, item_id: str | None = None, status: TaskStatus | None = None
    ) -> list[MaintenanceTask]:
        sql, args = "SELECT * FROM maintenance_tasks WHERE 1=1", []
        if item_id is not None:
            sql += " AND item_id = ?"
            args.append(item_id)
        if status is not None:
            sql += " AND status = ?"
            args.append(str(status))
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id", args).fetchall()
        return [MaintenanceTask(**dict(r)) for r in rows]

    def update(self, task_id: int, **fields: object) -> MaintenanceTask:
        unknown = set(fields) - EDITABLE
        if unknown:
            raise ValueError(f"not editable: {sorted(unknown)}")
        if fields:
            cols = ", ".join(f"{k} = ?" for k in fields)
            args = [_sql_value(v) for v in fields.values()]
            with self._lock, self._conn:
                cur = self._conn.execute(
                    f"UPDATE maintenance_tasks SET {cols}, updated_at = ? WHERE id = ?",
                    (*args, _now(), task_id),
                )
                if cur.rowcount == 0:
                    raise KeyError(task_id)
        return self.get_task(task_id)

    # --- meter readings --------------------------------------------------------------------

    def add_reading(
        self, item_id: str, reading_date: date, value: float, unit: IntervalUnit
    ) -> MeterReading:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """INSERT INTO meter_readings (item_id, reading_date, value, unit, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (item_id, reading_date.isoformat(), value, str(unit), _now()),
            )
        return MeterReading(
            id=cur.lastrowid, item_id=item_id, reading_date=reading_date, value=value, unit=unit
        )

    def readings(self, item_id: str) -> list[MeterReading]:
        """Readings of an item, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, item_id, reading_date, value, unit FROM meter_readings "
                "WHERE item_id = ? ORDER BY reading_date, id",
                (item_id,),
            ).fetchall()
        return [MeterReading(**dict(r)) for r in rows]
