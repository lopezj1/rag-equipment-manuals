"""Structured-output schema for maintenance extraction and the companion's own records."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class IntervalUnit(StrEnum):
    days = "days"
    weeks = "weeks"
    months = "months"
    years = "years"
    hours = "hours"
    miles = "miles"
    km = "km"

    @property
    def is_usage(self) -> bool:
        """Usage-based (meter) units, as opposed to calendar time."""
        return self in USAGE_UNITS


USAGE_UNITS = frozenset({IntervalUnit.hours, IntervalUnit.miles, IntervalUnit.km})


# --- LLM structured output -----------------------------------------------------------------
# Kept free of numeric/length constraints: structured-output backends support only a subset of
# JSON Schema. Validation that matters happens after parsing (``extract.clean_tasks``).


class ExtractedTask(BaseModel):
    """One recurring maintenance task as stated in a manual."""

    task: str = Field(description="Short imperative name, e.g. 'Change engine oil'.")
    interval_value: float = Field(description="Number of interval units between services.")
    interval_unit: IntervalUnit = Field(description="Unit of the interval.")
    parts_fluids: str = Field(
        default="",
        description="Parts, fluids and quantities named for the task, exactly as written.",
    )
    notes: str = Field(
        default="",
        description="Conditions such as 'or 12 months, whichever comes first' or "
        "'more often in dusty conditions'.",
    )
    attachment_id: str = Field(description="attachment_id of the excerpt the task came from.")
    page: int | None = Field(default=None, description="Page of that excerpt, if given.")


class ExtractionResult(BaseModel):
    tasks: list[ExtractedTask] = Field(default_factory=list)


# --- Companion DB records ------------------------------------------------------------------


class TaskStatus(StrEnum):
    proposed = "proposed"
    accepted = "accepted"
    rejected = "rejected"


class MaintenanceTask(BaseModel):
    """A proposed task and, once accepted, its schedule in Homebox."""

    id: int
    item_id: str
    task: str
    interval_value: float
    interval_unit: IntervalUnit
    parts_fluids: str = ""
    notes: str = ""
    attachment_id: str | None = None
    page: int | None = None
    status: TaskStatus = TaskStatus.proposed
    #: When / at which meter reading the task was last done (the base of the next due date).
    last_done_date: date | None = None
    last_done_reading: float | None = None
    #: The open (scheduled, not completed) Homebox entry for this task, if any.
    entry_id: str | None = None
    next_due: date | None = None
    created_at: datetime
    updated_at: datetime

    @property
    def interval_text(self) -> str:
        return format_interval(self.interval_value, self.interval_unit)


class MeterReading(BaseModel):
    id: int
    item_id: str
    reading_date: date
    value: float
    unit: IntervalUnit


def format_interval(value: float, unit: IntervalUnit) -> str:
    unit_s = str(unit)
    if value == 1 and unit_s.endswith("s"):
        unit_s = unit_s[:-1]
    return f"{value:g} {unit_s}"
