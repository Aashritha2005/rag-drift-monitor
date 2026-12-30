import json
from datetime import datetime, timedelta, timezone

import pytest

from ragmon.events import Event, load_events, parse_event, split_events

IST = timezone(timedelta(hours=5, minutes=30))


def write(tmp_path, lines: list[str]):
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_minimal_event_needs_only_time_and_question():
    event, reason = parse_event({"ts": "2026-12-22T10:00:00+05:30", "query": "what is the gpa rule"})
    assert reason is None
    assert event.query == "what is the gpa rule"
    assert event.answered is None and event.retrieved == ()


def test_full_event_keeps_every_field():
    event, _ = parse_event(
        {
            "ts": "2026-12-22T10:00:00+05:30",
            "query": "gpa rule",
            "answered": True,
            "retrieved": [["oakton", 31], ["gdgu", 12]],
            "top_score": 15.9,
            "latency_ms": 41.2,
            "model": "bm25",
        }
    )
    assert event.answered is True
    assert event.retrieved == (("oakton", 31), ("gdgu", 12))
    assert event.top_score == 15.9
    assert event.latency_ms == 41.2
    assert event.model == "bm25"


def test_retrieved_accepts_object_form():
    event, _ = parse_event(
        {"ts": "2026-12-22T10:00:00+05:30", "query": "q", "retrieved": [{"doc": "oakton", "page": 3}]}
    )
    assert event.retrieved == (("oakton", 3),)


@pytest.mark.parametrize(
    "obj,reason",
    [
        ({"query": "q"}, "missing or unparseable ts"),
        ({"ts": "not a date", "query": "q"}, "missing or unparseable ts"),
        ({"ts": "2026-12-22T10:00:00+05:30"}, "missing or empty query"),
        ({"ts": "2026-12-22T10:00:00+05:30", "query": "   "}, "missing or empty query"),
        ({"ts": "2026-12-22T10:00:00+05:30", "query": "q", "answered": "yes"}, "answered is not a boolean"),
        ({"ts": "2026-12-22T10:00:00+05:30", "query": "q", "latency_ms": -3}, "negative latency_ms"),
        ({"ts": "2026-12-22T10:00:00+05:30", "query": "q", "top_score": "high"}, "top_score is not a number"),
        ({"ts": "2026-12-22T10:00:00+05:30", "query": "q", "retrieved": [["oakton"]]}, None),
    ],
)
def test_bad_events_are_rejected_with_a_reason(obj, reason):
    event, got = parse_event(obj)
    if reason is None:
        assert event is not None
    else:
        assert event is None
        assert got == reason


def test_loader_counts_rejected_lines_instead_of_dropping_them(tmp_path):
    path = write(
        tmp_path,
        [
            '{"ts": "2026-12-22T10:00:00+05:30", "query": "good"}',
            "not json at all",
            '{"query": "no timestamp"}',
            "",
            '{"ts": "2026-12-22T11:00:00+05:30", "query": "also good"}',
        ],
    )
    events, problems = load_events(path)
    assert len(events) == 2
    assert [p.line_no for p in problems] == [2, 3]
    assert problems[0].reason == "not valid JSON"


def test_loader_sorts_by_time(tmp_path):
    path = write(
        tmp_path,
        [
            '{"ts": "2026-12-22T11:00:00+05:30", "query": "later"}',
            '{"ts": "2026-12-22T09:00:00+05:30", "query": "earlier"}',
        ],
    )
    events, _ = load_events(path)
    assert [e.query for e in events] == ["earlier", "later"]


def test_split_by_timestamp():
    events = [Event(ts=datetime(2026, 12, 20, 9, tzinfo=IST) + timedelta(hours=i), query=f"q{i}") for i in range(10)]
    base, curr = split_events(events, split_at=datetime(2026, 12, 20, 14, tzinfo=IST))
    assert len(base) == 5 and len(curr) == 5
    assert base[-1].query == "q4" and curr[0].query == "q5"


def test_split_by_fraction():
    events = [Event(ts=datetime(2026, 12, 20, 9, tzinfo=IST) + timedelta(hours=i), query=f"q{i}") for i in range(10)]
    base, curr = split_events(events, fraction=0.7)
    assert len(base) == 7 and len(curr) == 3


def test_split_of_a_tiny_log_keeps_a_window():
    events = [Event(ts=datetime(2026, 12, 20, 9, tzinfo=IST), query="only")]
    base, curr = split_events(events)
    assert len(base) == 1 and curr == []


def test_round_trip_through_a_file(tmp_path):
    path = write(
        tmp_path,
        [json.dumps({"ts": "2026-12-22T10:00:00+05:30", "query": "q", "answered": False})],
    )
    events, problems = load_events(path)
    assert not problems
    assert events[0].answered is False
