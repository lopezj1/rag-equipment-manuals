# Maintenance schedules from manuals

The companion reads the maintenance tables in an item's manuals, proposes recurring tasks, and
after you accept them writes each one to Homebox as a **scheduled maintenance entry**. Homebox
stays the system of record and sends the reminders (see [notifications.md](notifications.md)).

## Workflow

1. Open `/maintenance/review/{asset_id}` (the Homebox asset id, e.g. `000-123`; an item id works
   too).
2. **Extract from manuals**. The companion queries the item's index for maintenance content
   (`companion/maintenance/prompts.py: RETRIEVAL_QUERIES`), sends up to 24 excerpts with their
   `attachment_id` and page to the LLM, and parses the reply into a schema
   (`companion/maintenance/schema.py: ExtractionResult`):

   | Field | Meaning |
   |---|---|
   | `task` | "Change engine oil" |
   | `interval_value`, `interval_unit` | `50` + `days`, `weeks`, `months`, `years`, `hours`, `miles` or `km` |
   | `parts_fluids` | "SAE 10W-30, 2.5 qt" |
   | `notes` | "or every 12 months, whichever comes first" |
   | `attachment_id`, `page` | where the task was found |

   Tasks are stored in the companion DB (`maintenance_tasks` table) with status `proposed`.
   Running extraction again only adds tasks that are not already there (in any status).
   Citations pointing at a manual that was not in the excerpts are dropped.
3. **Review** each task: edit the name, interval, parts or notes, set when it was last done, then
   **Accept**, **Save** (keep editing later) or **Reject**. Proposing, saving and rejecting never
   touch Homebox. Only Accept writes.
4. **Accept** creates one Homebox maintenance entry for the task:
   - name: the task;
   - scheduled date: the next due date;
   - description: the interval, parts/fluids, notes and the source, e.g.
     `Source: Operator manual, page 42 (/manuals/att-1.pdf#page=42)`.

   If the Homebox write fails, the task stays `proposed` and the page says so.

### Next due date

- **Calendar intervals** (days/weeks/months/years): last done + interval. "Last done" defaults to
  today. Month arithmetic clamps to the month's end (Jan 31 + 1 month = Feb 28). A date in the
  past becomes today: Homebox only notifies on the scheduled day itself, never for overdue
  entries.
- **Usage intervals** (hours/miles/km): see below.

## Recurrence

Homebox maintenance entries are one-off: marking a scheduled entry complete does not create the
next one (confirmed by the #3 Homebox spike for v0.27.1). The companion keeps, per accepted task,
the id of its open Homebox entry. When that entry has a completed date on or before today (Homebox
treats a future completed date as still scheduled), the companion:

1. records the completion date (and, for usage tasks, the meter reading on that date) as the
   last service;
2. creates the next scheduled entry, due one interval after the **completion** date (so a late
   service pushes the next one back, as the manuals intend);
3. points the task at the new entry. A completed entry is followed up once (idempotent).

This runs in `MaintenanceService.roll_forward(item_id)`. Two ways to trigger it:

- **Sync hook** (intended): the Homebox sync job (#3) calls, for each item it refreshes,

  ```python
  from companion.maintenance.recurrence import on_item_synced

  await on_item_synced(services.maintenance, item.id)
  ```

  It never raises (failures are logged), so one item cannot break a sync run.
- **Manually**: the **Check for completed tasks** button on the review page
  (`POST /maintenance/recur/{asset_id}`).

Entries the companion did not create are ignored. If you delete a companion-created open entry
in Homebox, the task stops recurring (a warning is logged).

## Usage-based intervals (engine hours, miles, km)

Homebox schedules by date only, so for usage intervals the companion estimates a date from meter
readings you enter at `/maintenance/meter/{asset_id}`.

- **Rate**: (newest reading - oldest reading) / days between them, over readings from the last
  365 days. It needs two readings on different days with an increase.
- **Due date**: newest reading date + (last-service reading + interval - newest reading) / rate,
  rounded up to whole days. An overdue task is due today.
- **Last service reading**: entered when accepting; blank means the newest meter reading. If
  there are no readings yet, the task is accepted but its Homebox entry is created after the
  readings allow an estimate.
- Every new reading re-estimates the item's open usage entries and moves their scheduled date in
  Homebox (the entry is updated, not duplicated).
- miles and km convert into each other; hours do not convert to distance (a task in hours needs
  readings in hours).

### Limits

- **Linear estimate**: seasonal or bursty use (a mower used only in summer, a generator used in
  an outage) makes the estimate wrong. Enter readings more often around busy periods. The
  reminder date is a guess; check the meter when it fires.
- **Whichever comes first**: only the first interval is scheduled; the other one stays in the
  notes. For low-use equipment with "50 hours or 12 months", consider editing the task to the
  calendar interval before accepting it.
- **Meter replacement or rollover**: a reading lower than an earlier one is refused. After
  replacing a meter, keep entering readings as cumulative totals (old total + new meter).
- **Manual date changes are overwritten**: if you move a usage entry's date in Homebox (or defer
  it from the calendar), the next meter reading recalculates and resets it.
- **One meter per item**: readings carry a unit, but there is a single series per item.

## Data

Both tables live in the companion SQLite DB (`COMPANION_DATA_DIR/companion.db`), next to the
ingest ledger, and are covered by the companion volume backup:

- `maintenance_tasks`: proposals and accepted schedules (status, interval, citation, last done,
  open Homebox entry id, next due).
- `meter_readings`: date, value and unit per item.
