"""Turn two real evaluation runs into two weeks of query log.

Every field comes from what the system actually returned in that run:
the question, whether it answered, the pages it retrieved, its top score and
its measured latency (`meta.ms`). The only invented part is the timestamp: a
run file records no arrival times, so requests are spread across a week in
order. The README says so too.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))


def events_from_run(path: Path, start: datetime, span_days: int) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["records"]
    step = (timedelta(days=span_days) / max(len(records), 1))
    out = []
    for i, r in enumerate(records):
        ts = start + step * i
        meta = r.get("meta") or {}
        event = {
            "ts": ts.isoformat(),
            "query": r["question"],
            "answered": not r["abstained"],
            "retrieved": [list(p) for p in r["retrieved"]],
            "model": data["system"],
        }
        if "top_score" in meta:
            event["top_score"] = round(float(meta["top_score"]), 3)
        if "ms" in meta:
            event["latency_ms"] = round(float(meta["ms"]), 2)
        out.append(event)
    return out


def write(events: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True, help="directory holding the eval harness run files")
    ap.add_argument("--out", default="data/logs")
    args = ap.parse_args()
    runs = Path(args.runs_dir)
    out = Path(args.out)
    pairs = [
        ("run-policyfinder-hybrid.json", "baseline.jsonl", datetime(2026, 12, 15, 9, 0, tzinfo=IST)),
        ("run-policyfinder-bm25.json", "current.jsonl", datetime(2026, 12, 22, 9, 0, tzinfo=IST)),
    ]
    for src, dest, start in pairs:
        events = events_from_run(runs / src, start, span_days=7)
        write(events, out / dest)
        print(f"{dest}: {len(events)} events from {src}")


if __name__ == "__main__":
    main()
