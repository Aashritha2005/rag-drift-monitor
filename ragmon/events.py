"""The query event log: one JSON object per request.

The monitor is retriever-agnostic. An event carries what the assistant already
knows when it answers a request:

    {"ts": "2026-12-22T10:14:03+05:30", "query": "how many marks for condonation",
     "answered": true, "retrieved": [["oakton", 31], ["gdgu", 12]],
     "top_score": 15.9, "latency_ms": 41.2, "model": "bm25"}

Only `ts` and `query` are required. Every other field turns on one more check;
a missing field is reported as a skipped check rather than a failure, because a
log that cannot answer a question should say so, not guess.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Event:
    ts: datetime
    query: str
    answered: bool | None = None
    retrieved: tuple[tuple[str, int], ...] = ()
    top_score: float | None = None
    latency_ms: float | None = None
    model: str | None = None
    raw: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Problem:
    line_no: int
    reason: str


def _parse_ts(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_retrieved(value) -> tuple[tuple[str, int], ...] | None:
    """Accept [["doc", page], ...] or [{"doc": .., "page": ..}, ...]."""
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            doc, page = item
        elif isinstance(item, dict) and "doc" in item and "page" in item:
            doc, page = item["doc"], item["page"]
        else:
            return None
        try:
            out.append((str(doc), int(page)))
        except (TypeError, ValueError):
            return None
    return tuple(out)


def parse_event(obj: dict) -> tuple[Event | None, str | None]:
    """One decoded JSON object -> (event, reason-if-dropped)."""
    ts = _parse_ts(obj.get("ts"))
    if ts is None:
        return None, "missing or unparseable ts"
    query = obj.get("query")
    if not isinstance(query, str) or not query.strip():
        return None, "missing or empty query"
    answered = obj.get("answered")
    if answered is not None and not isinstance(answered, bool):
        return None, "answered is not a boolean"
    retrieved = _parse_retrieved(obj.get("retrieved"))
    top_score = obj.get("top_score")
    if top_score is not None and not isinstance(top_score, (int, float)):
        return None, "top_score is not a number"
    latency = obj.get("latency_ms")
    if latency is not None and not isinstance(latency, (int, float)):
        return None, "latency_ms is not a number"
    if latency is not None and latency < 0:
        return None, "negative latency_ms"
    return (
        Event(
            ts=ts,
            query=query,
            answered=answered,
            retrieved=retrieved or (),
            top_score=float(top_score) if top_score is not None else None,
            latency_ms=float(latency) if latency is not None else None,
            model=obj.get("model") if isinstance(obj.get("model"), str) else None,
            raw=obj,
        ),
        None,
    )


def load_events(path: str | Path) -> tuple[list[Event], list[Problem]]:
    """Read a JSONL log. Order is by timestamp; unreadable lines are counted,
    not silently dropped."""
    events: list[Event] = []
    problems: list[Problem] = []
    text = Path(path).read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            problems.append(Problem(line_no, "not valid JSON"))
            continue
        if not isinstance(obj, dict):
            problems.append(Problem(line_no, "not a JSON object"))
            continue
        event, reason = parse_event(obj)
        if event is None:
            problems.append(Problem(line_no, reason or "rejected"))
            continue
        events.append(event)
    events.sort(key=lambda e: e.ts)
    return events, problems


def split_events(
    events: list[Event],
    split_at: datetime | None = None,
    fraction: float | None = None,
) -> tuple[list[Event], list[Event]]:
    """Split one log into baseline and current windows.

    Either at a timestamp (the deploy, say) or at a fraction of the events
    (the first half versus the second half).
    """
    if split_at is not None:
        base = [e for e in events if e.ts < split_at]
        curr = [e for e in events if e.ts >= split_at]
        return base, curr
    if fraction is None:
        fraction = 0.5
    cut = max(1, min(len(events) - 1, int(round(len(events) * fraction)))) if len(events) > 1 else len(events)
    return events[:cut], events[cut:]
