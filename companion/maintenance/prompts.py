"""Prompts and retrieval queries for maintenance schedule extraction."""

from __future__ import annotations

from collections.abc import Sequence

from companion.retrieval.base import Chunk

#: Retriever queries used to collect the maintenance-related parts of an item's manuals.
RETRIEVAL_QUERIES = (
    "maintenance schedule",
    "periodic maintenance intervals table",
    "service interval every hours months",
    "change engine oil filter interval",
    "lubrication inspection chart",
    "replace air filter spark plug belt",
)

SYSTEM_PROMPT = """\
You extract recurring maintenance schedules from excerpts of equipment manuals.

Return every recurring maintenance task the excerpts state with a fixed interval, such as rows \
of a maintenance table ("Change engine oil - every 50 hours"). For each task:
- task: a short imperative name ("Change engine oil", "Replace air filter").
- interval_value and interval_unit: the interval as written. Units: days, weeks, months, years \
for calendar time; hours (engine/operating hours), miles or km for usage. Convert "annually" to \
1 years, "every season" to 1 years, "monthly" to 1 months, "every 3,000 miles" to 3000 miles.
- When two intervals are given ("every 100 hours or 12 months, whichever comes first"), use the \
first one and write the other in notes, e.g. "or every 12 months, whichever comes first".
- When the first service differs from later ones ("first 5 hours, then every 50 hours"), use the \
recurring interval and put the first-service interval in notes.
- parts_fluids: parts, fluids, grades and quantities named for the task, exactly as written \
("SAE 10W-30, 2.5 qt", "Air filter 12 083 16-S"); empty if none.
- notes: other conditions ("more often in dusty conditions"); empty if none.
- attachment_id and page: copied from the excerpt the task came from.

Rules:
- Use only the excerpts. Do not add tasks from general knowledge.
- Skip tasks without a fixed interval ("as needed", "when dirty") and per-use checks \
("before each use", "after each use").
- List each task once; if the same task appears in several excerpts, use the most specific one.
- If the excerpts contain no maintenance schedule, return an empty list."""


def build_user_prompt(item_name: str, chunks: Sequence[Chunk]) -> str:
    parts = [f"Equipment: {item_name}", ""]
    for c in chunks:
        page = f' page="{c.page}"' if c.page is not None else ""
        parts.append(f'<excerpt attachment_id="{c.attachment_id}"{page}>\n{c.text}\n</excerpt>')
    parts.append("")
    parts.append("Extract the recurring maintenance tasks from these excerpts.")
    return "\n".join(parts)
