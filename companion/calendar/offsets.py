"""Defer offsets: ``1d``, ``1w``, ``1m`` or ``<n>d`` (also ``<n>w`` / ``<n>m``)."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

_OFFSET = re.compile(r"^\s*(\d{1,3})\s*([dwm])\s*$", re.IGNORECASE)
_LIMITS = {"d": 366, "w": 52, "m": 12}

#: The quick choices offered in calendar events and the defer button.
PRESETS: dict[str, str] = {"1d": "1 day", "1w": "1 week", "1m": "1 month"}


@dataclass(frozen=True)
class Offset:
    amount: int
    unit: str  # "d", "w" or "m"

    def __str__(self) -> str:
        return f"{self.amount}{self.unit}"

    def apply(self, d: date) -> date:
        """``d`` moved forward. Months clamp to the month end (Jan 31 + 1m = Feb 28/29)."""
        if self.unit == "d":
            return d + timedelta(days=self.amount)
        if self.unit == "w":
            return d + timedelta(weeks=self.amount)
        return add_months(d, self.amount)


def parse_offset(text: str) -> Offset:
    """Parse ``1d``, ``1w``, ``1m`` or ``<n>d``; ``ValueError`` for anything else or zero."""
    m = _OFFSET.match(text or "")
    if not m:
        raise ValueError(f"invalid offset {text!r}; use 1d, 1w, 1m or <n>d")
    amount, unit = int(m.group(1)), m.group(2).lower()
    if not 1 <= amount <= _LIMITS[unit]:
        raise ValueError(f"offset {text!r} out of range (1-{_LIMITS[unit]}{unit})")
    return Offset(amount, unit)


def add_months(d: date, months: int) -> date:
    """Calendar-month arithmetic, clamping the day to the target month's length."""
    index = d.month - 1 + months
    year, month = d.year + index // 12, index % 12 + 1
    return d.replace(year=year, month=month, day=min(d.day, calendar.monthrange(year, month)[1]))


def local_today(tz: str, now: datetime | None = None) -> date:
    """Today's date in ``tz``. ``now`` must be timezone-aware (default: the current time)."""
    zone = ZoneInfo(tz)
    return (now.astimezone(zone) if now is not None else datetime.now(zone)).date()
