from __future__ import annotations

from datetime import date

import pytest

from companion.homebox.models import MaintenanceEntryIn
from companion.maintenance.extract import clean_tasks, extract_tasks, gather_chunks
from companion.maintenance.recurrence import on_item_synced
from companion.maintenance.schedule import (
    add_interval,
    add_months,
    estimate_due_date,
    reading_at,
    usage_rate,
)
from companion.maintenance.schema import (
    ExtractedTask,
    ExtractionResult,
    IntervalUnit,
    MeterReading,
    TaskStatus,
)
from companion.maintenance.service import MaintenanceError, MaintenanceService
from companion.maintenance.store import MaintenanceStore
from companion.retrieval.base import Chunk
from tests.fakes import FakeHomebox, FakeLLM, FakeRetriever

TODAY = date(2026, 3, 10)

TABLE = (
    "Maintenance schedule. Change engine oil every 50 hours. Replace air filter every "
    "12 months. Grease the front axle every 25 hours."
)


def _task(**kw) -> ExtractedTask:
    base = dict(
        task="Change engine oil",
        interval_value=50,
        interval_unit="hours",
        parts_fluids="SAE 10W-30, 2.5 qt",
        notes="or every 12 months, whichever comes first",
        attachment_id="att-tractor",
        page=42,
    )
    return ExtractedTask(**(base | kw))


@pytest.fixture
def hb() -> FakeHomebox:
    h = FakeHomebox()
    h.add_item("Tractor", id="item-tractor", asset_id="000-001")
    h.add_attachment("item-tractor", "Operator manual", id="att-tractor")
    return h


@pytest.fixture
def mretriever() -> FakeRetriever:
    return FakeRetriever(
        chunks=[
            Chunk(text=TABLE, item_id="item-tractor", attachment_id="att-tractor", page=42),
            Chunk(
                text="Safety: keep hands away from the mower blades.",
                item_id="item-tractor",
                attachment_id="att-tractor",
                page=3,
            ),
            Chunk(
                text="Mower maintenance schedule: sharpen blades every 25 hours.",
                item_id="item-mower",
                attachment_id="att-mower",
                page=7,
            ),
        ]
    )


@pytest.fixture
def store(tmp_path) -> MaintenanceStore:
    s = MaintenanceStore(tmp_path / "companion.db")
    yield s
    s.close()


@pytest.fixture
def mllm() -> FakeLLM:
    return FakeLLM(
        structured_result=ExtractionResult(
            tasks=[
                _task(),
                _task(
                    task="Replace air filter",
                    interval_value=12,
                    interval_unit="months",
                    parts_fluids="Air filter 12 083 16-S",
                    notes="",
                ),
            ]
        )
    )


@pytest.fixture
def svc(store, mretriever, mllm, hb) -> MaintenanceService:
    return MaintenanceService(store, mretriever, mllm, hb, today=lambda: TODAY)


def _reading(d: date, v: float, unit: str = "hours") -> MeterReading:
    return MeterReading(id=0, item_id="item-tractor", reading_date=d, value=v, unit=unit)


# --- extraction ----------------------------------------------------------------------------


async def test_gather_chunks_is_scoped_to_item_and_deduplicated(mretriever):
    chunks = await gather_chunks(mretriever, "item-tractor")
    assert {c.attachment_id for c in chunks} == {"att-tractor"}
    assert len(chunks) == len({(c.attachment_id, c.page, c.text) for c in chunks})
    assert len(mretriever.queries) > 1  # several maintenance queries


async def test_extract_sends_excerpts_with_sources_and_parses(mretriever, mllm):
    tasks = await extract_tasks(mretriever, mllm, "item-tractor", "Tractor")
    assert [t.task for t in tasks] == ["Change engine oil", "Replace air filter"]
    assert tasks[0].interval_unit is IntervalUnit.hours and tasks[0].page == 42
    system, messages = mllm.calls[0]
    assert "maintenance" in system.lower()
    prompt = messages[-1].content
    assert 'attachment_id="att-tractor" page="42"' in prompt
    assert "Change engine oil every 50 hours" in prompt
    assert "sharpen blades" not in prompt  # other item's manual


async def test_extract_parses_json_reply():
    """The LLM's structured reply validates into the schema (unit enum included)."""
    llm = FakeLLM(
        reply='{"tasks": [{"task": "Rotate tires", "interval_value": 7500, '
        '"interval_unit": "miles", "parts_fluids": "", "notes": "", '
        '"attachment_id": "att-car", "page": 88}]}'
    )
    retriever = FakeRetriever(
        chunks=[
            Chunk(
                text="maintenance schedule: rotate tires",
                item_id="car",
                attachment_id="att-car",
                page=88,
            )
        ]
    )
    [t] = await extract_tasks(retriever, llm, "car", "Car")
    assert (t.task, t.interval_value, t.interval_unit, t.page) == (
        "Rotate tires",
        7500,
        IntervalUnit.miles,
        88,
    )


async def test_extract_without_maintenance_chunks_skips_llm(mllm):
    tasks = await extract_tasks(FakeRetriever(), mllm, "item-tractor", "Tractor")
    assert tasks == []
    assert mllm.calls == []


def test_clean_tasks_drops_invalid_duplicates_and_unknown_sources():
    chunks = [Chunk(text="x", attachment_id="att-tractor", page=42)]
    tasks = clean_tasks(
        [
            _task(),
            _task(task=" change  ENGINE oil "),  # same task after case/space normalising
            _task(task="Change engine oil"),  # exact duplicate
            _task(task="Bad", interval_value=0),
            _task(task="", interval_value=5),
            _task(task="Invented", attachment_id="att-elsewhere", page=9),
        ],
        chunks,
    )
    names = [t.task for t in tasks]
    assert names.count("Change engine oil") == 1
    assert "Bad" not in names and "" not in names
    invented = next(t for t in tasks if t.task == "Invented")
    assert invented.attachment_id == "" and invented.page is None


async def test_propose_stores_proposals_and_rerun_adds_only_new(svc, hb, store):
    item = hb.items["item-tractor"]
    first = await svc.propose(item)
    assert [t.status for t in first] == [TaskStatus.proposed] * 2
    again = await svc.propose(item)
    assert again == []
    assert len(store.list_tasks("item-tractor")) == 2
    assert hb.maintenance == {}  # proposing writes nothing to Homebox


# --- review: accept / reject ---------------------------------------------------------------


async def test_accept_calendar_task_writes_entry_with_next_due_date(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    accepted = await svc.accept(filt.id, last_done_date=date(2025, 11, 30))

    assert accepted.status is TaskStatus.accepted
    assert accepted.next_due == date(2026, 11, 30)
    [entry] = hb.maintenance.values()
    assert entry.id == accepted.entry_id
    assert entry.item_id == "item-tractor"
    assert entry.name == "Replace air filter"
    assert entry.scheduled_date == date(2026, 11, 30)
    assert entry.completed_date is None
    assert "Every 12 months." in entry.description
    assert "Operator manual, page 42" in entry.description
    assert "/manuals/att-tractor.pdf#page=42" in entry.description
    assert "Air filter 12 083 16-S" in entry.description


async def test_accept_defaults_last_done_to_today(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    accepted = await svc.accept(filt.id)
    assert accepted.next_due == date(2027, 3, 10)


async def test_overdue_calendar_task_is_scheduled_today(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    accepted = await svc.accept(filt.id, last_done_date=date(2024, 1, 1))
    assert accepted.next_due == TODAY
    assert hb.maintenance[accepted.entry_id].scheduled_date == TODAY


async def test_reject_writes_nothing(svc, hb):
    tasks = await svc.propose(hb.items["item-tractor"])
    for t in tasks:
        assert svc.reject(t.id).status is TaskStatus.rejected
    assert hb.maintenance == {}
    with pytest.raises(MaintenanceError):
        await svc.accept(tasks[0].id)  # rejected tasks cannot be accepted
    assert hb.maintenance == {}


async def test_edit_before_accept_is_used(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    svc.edit(filt.id, interval_value=6, task="Clean air filter")
    await svc.accept(filt.id, last_done_date=date(2026, 1, 31))
    [entry] = hb.maintenance.values()
    assert entry.name == "Clean air filter"
    assert entry.scheduled_date == date(2026, 7, 31)
    with pytest.raises(MaintenanceError):
        svc.edit(filt.id, task="too late")  # accepted tasks are not edited here


async def test_accept_twice_creates_one_entry(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    await svc.accept(filt.id)
    with pytest.raises(MaintenanceError):
        await svc.accept(filt.id)
    assert len(hb.maintenance) == 1


async def test_failed_homebox_write_leaves_task_proposed(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")

    async def boom(*a, **k):
        raise RuntimeError("homebox down")

    hb.create_maintenance = boom
    with pytest.raises(RuntimeError):
        await svc.accept(filt.id)
    assert svc.store.get_task(filt.id).status is TaskStatus.proposed


# --- recurrence ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "value", "unit", "expected"),
    [
        (date(2026, 1, 31), 1, "months", date(2026, 2, 28)),
        (date(2024, 2, 29), 1, "years", date(2025, 2, 28)),
        (date(2026, 11, 15), 3, "months", date(2027, 2, 15)),
        (date(2026, 3, 10), 2, "weeks", date(2026, 3, 24)),
        (date(2026, 3, 10), 90, "days", date(2026, 6, 8)),
        (date(2026, 1, 1), 1.5, "years", date(2027, 7, 1)),
    ],
)
def test_add_interval(start, value, unit, expected):
    assert add_interval(start, value, IntervalUnit(unit)) == expected


def test_add_months_negative_and_usage_unit_rejected():
    assert add_months(date(2026, 3, 31), -1) == date(2026, 2, 28)
    with pytest.raises(ValueError):
        add_interval(TODAY, 50, IntervalUnit.hours)


async def test_completed_entry_recurs_from_completion_date(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    task = await svc.accept(filt.id, last_done_date=date(2025, 3, 1))
    first = hb.maintenance[task.entry_id]

    # Not completed yet, or completed in the future (still scheduled for Homebox): nothing.
    assert await svc.roll_forward("item-tractor") == []
    fields = first.model_dump(include=set(MaintenanceEntryIn.model_fields))
    await hb.update_maintenance(
        first.id, MaintenanceEntryIn(**(fields | {"completed_date": date(2026, 4, 1)}))
    )
    assert await svc.roll_forward("item-tractor") == []

    # The user completes it in Homebox, a bit late.
    await hb.update_maintenance(
        first.id,
        MaintenanceEntryIn(
            **(
                first.model_dump(include=set(MaintenanceEntryIn.model_fields))
                | {"completed_date": date(2026, 3, 5)}
            )
        ),
    )
    [nxt] = await on_item_synced(svc, "item-tractor")
    assert nxt.scheduled_date == date(2027, 3, 5)
    assert nxt.completed_date is None and nxt.name == first.name
    assert svc.store.get_task(task.id).entry_id == nxt.id
    assert svc.store.get_task(task.id).last_done_date == date(2026, 3, 5)

    # Idempotent: running the sync hook again creates nothing more.
    assert await on_item_synced(svc, "item-tractor") == []
    assert len(hb.maintenance) == 2


async def test_recurrence_hook_tolerates_missing_service_and_errors(svc, hb):
    assert await on_item_synced(None, "item-tractor") == []

    await svc.propose(hb.items["item-tractor"])
    filt = next(t for t in svc.tasks("item-tractor") if t.task == "Replace air filter")
    await svc.accept(filt.id)

    async def boom(*a, **k):
        raise RuntimeError("homebox down")

    hb.list_maintenance = boom
    assert await on_item_synced(svc, "item-tractor") == []


# --- usage-based intervals (meter readings) ------------------------------------------------


def test_usage_rate_and_estimate():
    readings = [_reading(date(2026, 1, 1), 100), _reading(date(2026, 3, 1), 160)]  # 59 days
    rate = usage_rate(readings, IntervalUnit.hours)
    assert rate == pytest.approx(60 / 59)
    # Last service at 140 h, every 50 h -> due at 190 h; 30 h to go at ~1.017 h/day -> 30 days.
    due = estimate_due_date(
        readings, interval=50, unit=IntervalUnit.hours, baseline=140, today=date(2026, 3, 1)
    )
    assert due == date(2026, 3, 31)


def test_estimate_limits():
    one = [_reading(date(2026, 1, 1), 100)]
    assert usage_rate(one, IntervalUnit.hours) is None
    same_day = [_reading(date(2026, 1, 1), 100), _reading(date(2026, 1, 1), 110)]
    assert usage_rate(same_day, IntervalUnit.hours) is None
    flat = [_reading(date(2026, 1, 1), 100), _reading(date(2026, 2, 1), 100)]
    assert usage_rate(flat, IntervalUnit.hours) is None
    # Hours cannot be converted to km.
    assert (
        usage_rate([_reading(date(2026, 1, 1), 1), _reading(date(2026, 2, 1), 9)], IntervalUnit.km)
        is None
    )
    # Overdue -> due today, never in the past.
    readings = [_reading(date(2026, 1, 1), 100), _reading(date(2026, 2, 1), 400)]
    assert (
        estimate_due_date(readings, interval=50, unit=IntervalUnit.hours, baseline=100, today=TODAY)
        == TODAY
    )


def test_miles_readings_estimate_km_interval():
    readings = [
        _reading(date(2026, 1, 1), 10_000, "miles"),
        _reading(date(2026, 1, 11), 10_100, "miles"),
    ]
    rate_km = usage_rate(readings, IntervalUnit.km)
    assert rate_km == pytest.approx(10 * 1.609344)
    assert reading_at(readings, IntervalUnit.miles, date(2026, 1, 5)) == 10_000


async def test_usage_task_waits_for_readings_then_is_scheduled(svc, hb):
    await svc.propose(hb.items["item-tractor"])
    oil = next(t for t in svc.tasks("item-tractor") if t.task == "Change engine oil")

    accepted = await svc.accept(oil.id)  # no readings yet
    assert accepted.status is TaskStatus.accepted
    assert accepted.entry_id is None and accepted.next_due is None
    assert hb.maintenance == {}

    svc.today = lambda: date(2026, 1, 1)
    await svc.add_reading("item-tractor", 100, IntervalUnit.hours)
    assert hb.maintenance == {}  # one reading: no rate yet

    svc.today = lambda: date(2026, 1, 21)
    await svc.add_reading("item-tractor", 120, IntervalUnit.hours)  # 1 h/day
    task = svc.store.get_task(oil.id)
    assert task.last_done_reading == 100  # first reading taken as the last service
    # Due at 150 h; 30 h to go at 1 h/day from Jan 21 -> Feb 20.
    assert task.next_due == date(2026, 2, 20)
    entry = hb.maintenance[task.entry_id]
    assert entry.scheduled_date == date(2026, 2, 20)
    assert "Every 50 hours." in entry.description and "1.0 hours/day" in entry.description

    # Heavier use moves the open entry earlier instead of creating another one.
    svc.today = lambda: date(2026, 1, 31)
    await svc.add_reading("item-tractor", 140, IntervalUnit.hours)  # 40 h in 30 days
    task = svc.store.get_task(oil.id)
    assert len(hb.maintenance) == 1
    assert hb.maintenance[task.entry_id].scheduled_date == task.next_due == date(2026, 2, 8)


async def test_usage_task_with_given_last_done_reading(svc, hb, store):
    store.add_reading("item-tractor", date(2026, 2, 1), 200, IntervalUnit.hours)
    store.add_reading("item-tractor", date(2026, 3, 3), 230, IntervalUnit.hours)  # 1 h/day
    await svc.propose(hb.items["item-tractor"])
    oil = next(t for t in svc.tasks("item-tractor") if t.task == "Change engine oil")
    task = await svc.accept(oil.id, last_done_reading=210)
    # Due at 260 h; 30 h to go from Mar 3 -> Apr 2.
    assert task.next_due == date(2026, 4, 2)
    assert hb.maintenance[task.entry_id].scheduled_date == date(2026, 4, 2)


async def test_meter_cannot_go_backwards(svc):
    await svc.add_reading("item-tractor", 100, IntervalUnit.hours, date(2026, 1, 1))
    with pytest.raises(MaintenanceError):
        await svc.add_reading("item-tractor", 90, IntervalUnit.hours, date(2026, 2, 1))
    with pytest.raises(MaintenanceError):
        await svc.add_reading("item-tractor", 120, IntervalUnit.hours, date(2027, 1, 1))


async def test_usage_task_recurs_from_reading_at_completion(svc, hb, store):
    store.add_reading("item-tractor", date(2026, 1, 1), 100, IntervalUnit.hours)
    store.add_reading("item-tractor", date(2026, 1, 31), 130, IntervalUnit.hours)  # 1 h/day
    await svc.propose(hb.items["item-tractor"])
    oil = next(t for t in svc.tasks("item-tractor") if t.task == "Change engine oil")
    task = await svc.accept(oil.id, last_done_reading=100)
    first = hb.maintenance[task.entry_id]
    store.add_reading("item-tractor", date(2026, 2, 20), 150, IntervalUnit.hours)
    await hb.update_maintenance(
        first.id,
        MaintenanceEntryIn(
            name=first.name,
            description=first.description,
            scheduled_date=first.scheduled_date,
            completed_date=date(2026, 2, 20),
        ),
    )
    svc.today = lambda: date(2026, 2, 20)
    [nxt] = await svc.roll_forward("item-tractor")
    task = svc.store.get_task(oil.id)
    assert task.last_done_reading == 150
    # Due at 200 h; rate (150-100)/50 days = 1 h/day; 50 h from Feb 20 -> Apr 11.
    assert nxt.scheduled_date == date(2026, 4, 11)


# --- web -----------------------------------------------------------------------------------


@pytest.fixture
def web(client, homebox, retriever, llm):
    homebox.add_item("Tractor", id="item-tractor", asset_id="000-001")
    homebox.add_attachment("item-tractor", "Operator manual", id="att-tractor")
    retriever.chunks.append(
        Chunk(text=TABLE, item_id="item-tractor", attachment_id="att-tractor", page=42)
    )
    llm.structured_result = ExtractionResult(
        tasks=[_task(task="Replace air filter", interval_value=12, interval_unit="months")]
    )
    client.app.state.services.maintenance.today = lambda: TODAY
    return client


def test_review_page_renders(web):
    r = web.get("/maintenance/review/000-001")
    assert r.status_code == 200
    assert "Tractor" in r.text and "Extract from manuals" in r.text
    assert web.get("/maintenance/review/999-999").status_code == 404


def test_review_extract_accept_flow(web, homebox):
    r = web.post("/maintenance/review/000-001/extract")
    assert r.status_code == 200
    assert "1 new task(s) proposed" in r.text
    assert 'value="Replace air filter"' in r.text
    assert "/manuals/att-tractor.pdf#page=42" in r.text
    assert homebox.maintenance == {}

    task_id = web.app.state.services.maintenance.tasks("item-tractor")[0].id
    r = web.post(
        f"/maintenance/tasks/{task_id}/accept",
        data={
            "task": "Replace air filter",
            "interval_value": "6",
            "interval_unit": "months",
            "parts_fluids": "",
            "notes": "",
            "last_done_date": "2026-01-15",
        },
    )
    assert r.status_code == 200
    assert "Next due 2026-07-15" in r.text
    [entry] = homebox.maintenance.values()
    assert entry.scheduled_date == date(2026, 7, 15)
    assert "Every 6 months." in entry.description


def test_review_reject_and_bad_input(web, homebox):
    web.post("/maintenance/review/000-001/extract")
    task_id = web.app.state.services.maintenance.tasks("item-tractor")[0].id
    r = web.post(f"/maintenance/tasks/{task_id}/accept", data={"interval_value": "abc"})
    assert "must be a number" in r.text
    r = web.post(f"/maintenance/tasks/{task_id}/reject")
    assert "(rejected)" in r.text
    assert homebox.maintenance == {}


def test_meter_page_and_reading(web):
    assert web.get("/maintenance/meter/000-001").status_code == 200
    r = web.post(
        "/maintenance/meter/000-001",
        data={"value": "123.5", "unit": "hours", "reading_date": "2026-03-01"},
    )
    assert "Saved 123.5 hours" in r.text
    r = web.post("/maintenance/meter/000-001", data={"value": "100", "unit": "hours"})
    assert "cannot go backwards" in r.text


def test_maintenance_pages_need_homebox(settings, indexer, retriever, llm):
    from fastapi.testclient import TestClient

    from companion.web import create_app

    app = create_app(settings, indexer=indexer, retriever=retriever, llm=llm, homebox=None)
    with TestClient(app) as c:
        assert c.get("/maintenance/review/000-001").status_code == 503
