"""Due-date math: calendar intervals and meter-based (usage) estimates. Pure functions."""

from __future__ import annotations

import calendar
import math
from collections.abc import Sequence
from datetime import date, timedelta

from companion.maintenance.schema import IntervalUnit, MeterReading

KM_PER_MILE = 1.609344
#: Readings older than this (counted back from the newest) are ignored for the usage rate.
RATE_WINDOW_DAYS = 365


def add_months(d: date, months: int) -> date:
    """``d`` plus whole months; the day is clamped to the month's end (Jan 31 + 1 = Feb 28)."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def add_interval(d: date, value: float, unit: IntervalUnit) -> date:
    """Next due date of a calendar interval. Fractional months/years round to whole days."""
    if unit is IntervalUnit.days:
        return d + timedelta(days=round(value))
    if unit is IntervalUnit.weeks:
        return d + timedelta(days=round(value * 7))
    if unit in (IntervalUnit.months, IntervalUnit.years):
        months = value * (12 if unit is IntervalUnit.years else 1)
        if months == int(months):
            return add_months(d, int(months))
        return d + timedelta(days=round(months * 365.25 / 12))
    raise ValueError(f"{unit} is a usage unit, not a calendar interval")


def convert(value: float, from_unit: IntervalUnit, to_unit: IntervalUnit) -> float | None:
    """Convert between meter units; None when they measure different things."""
    if from_unit == to_unit:
        return value
    if (from_unit, to_unit) == (IntervalUnit.miles, IntervalUnit.km):
        return value * KM_PER_MILE
    if (from_unit, to_unit) == (IntervalUnit.km, IntervalUnit.miles):
        return value / KM_PER_MILE
    return None


def readings_in(readings: Sequence[MeterReading], unit: IntervalUnit) -> list[tuple[date, float]]:
    """Readings converted to ``unit`` (incompatible ones dropped), oldest first."""
    out = []
    for r in readings:
        v = convert(r.value, r.unit, unit)
        if v is not None:
            out.append((r.reading_date, v))
    out.sort()
    return out


def usage_rate(readings: Sequence[MeterReading], unit: IntervalUnit) -> float | None:
    """Average usage per day over the last ``RATE_WINDOW_DAYS`` of readings.

    None with fewer than two readings on different days or with no positive usage.
    """
    points = readings_in(readings, unit)
    if len(points) < 2:
        return None
    last_date, last_value = points[-1]
    window = [p for p in points if (last_date - p[0]).days <= RATE_WINDOW_DAYS]
    first_date, first_value = window[0]
    days = (last_date - first_date).days
    if days <= 0 or last_value <= first_value:
        return None
    return (last_value - first_value) / days


def reading_at(readings: Sequence[MeterReading], unit: IntervalUnit, on: date) -> float | None:
    """The meter value on ``on``: the newest reading on or before it, else the oldest after it."""
    points = readings_in(readings, unit)
    before = [v for d, v in points if d <= on]
    if before:
        return before[-1]
    return points[0][1] if points else None


def estimate_due_date(
    readings: Sequence[MeterReading],
    *,
    interval: float,
    unit: IntervalUnit,
    baseline: float,
    today: date,
) -> date | None:
    """Date the meter is expected to reach ``baseline + interval``, from the average rate.

    Linear extrapolation from the newest reading; an overdue task is due ``today``. None when
    the rate cannot be estimated (see ``usage_rate``).
    """
    rate = usage_rate(readings, unit)
    if rate is None:
        return None
    last_date, last_value = readings_in(readings, unit)[-1]
    remaining = baseline + interval - last_value
    due = last_date + timedelta(days=max(0, math.ceil(remaining / rate)))
    return max(due, today)
