"""Helpers for building query logs in tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ragmon.events import Event

T0 = datetime(2026, 12, 15, 9, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))

QUERIES = [
    "what gpa puts a student in good standing",
    "how does the college define plagiarism",
    "can i carry a mobile phone into the exam hall",
    "how early must a student report to the exam centre",
    "how many hours make a student full time",
]


def make_events(
    n: int,
    answered: bool = True,
    start: datetime = T0,
    queries: list[str] | None = None,
    latency: float = 40.0,
    top_score: float | None = 12.0,
    retrieved=(("oakton", 31), ("gdgu", 12)),
    model: str = "policyfinder-http",
) -> list[Event]:
    pool = queries or QUERIES
    out = []
    for i in range(n):
        out.append(
            Event(
                ts=start + timedelta(minutes=i),
                query=pool[i % len(pool)],
                answered=answered,
                retrieved=tuple(retrieved),
                top_score=top_score,
                latency_ms=latency,
                model=model,
                raw={"query": pool[i % len(pool)], "retrieved": [list(p) for p in retrieved]},
            )
        )
    return out


def flip(events: list[Event], share: float, every: int = 1) -> list[Event]:
    """Return a copy with `share` of the answered requests turned into refusals."""
    out = []
    step = max(1, int(1 / share)) if share > 0 else every + 1
    for i, e in enumerate(events):
        if e.answered and i % step == 0:
            out.append(
                Event(
                    ts=e.ts,
                    query=e.query,
                    answered=False,
                    retrieved=(),
                    top_score=e.top_score,
                    latency_ms=e.latency_ms,
                    model=e.model,
                    raw={"query": e.query, "retrieved": []},
                )
            )
        else:
            out.append(e)
    return out
