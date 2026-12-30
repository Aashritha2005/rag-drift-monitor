"""A synthetic query stream, for measuring the monitor itself.

The real demo windows are 40 requests each, which is enough to catch a huge
regression and not much else. To check that the monitor behaves at production
volume, this builds a longer stream from the same real question bank:

  - questions are drawn from the real run, weighted so a few are popular,
  - latency is the real measured latency with lognormal jitter,
  - after `--change-at` a share of requests that used to be answered are
    refused with nothing retrieved, which is what a broken re-index looks like.

This is a model of traffic, not traffic. It exists to measure the monitor's
false-alert and detection rates, and the README says so.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))

# Questions the handbooks do not cover, used to simulate a shift in what
# students ask about. Written for this demo; not real traffic.
NEW_TOPIC = [
    "What is the hostel mess fee for this semester?",
    "How do I apply for a bus pass from the college?",
    "How much does the canteen charge for a veg thali?",
    "Is there a late fee for paying the hostel deposit after the deadline?",
    "Which company runs the campus laundry service and what does it cost?",
    "Can I get a refund on my hostel advance if I leave in the first month?",
    "How many days of leave can a hosteller take per semester?",
    "What is the fine for returning a library book late?",
    "Where do I collect my convocation gown and what is the deposit?",
    "How much is the annual sports fee and can it be paid in two parts?",
]


def load_bank(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/logs/baseline.jsonl")
    ap.add_argument("--events", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--change-at", type=float, default=0.5, help="fraction of the stream where the change lands")
    ap.add_argument("--regress", type=float, default=0.0, help="share of answered requests that start refusing")
    ap.add_argument("--new-topic", type=float, default=0.0, help="share of post-change requests from a new topic")
    ap.add_argument("--start", default="2026-12-15T09:00:00+05:30")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bank = load_bank(Path(args.bank))
    # Zipf-ish popularity: sort a random permutation, weight by 1/rank.
    order = list(range(len(bank)))
    rng.shuffle(order)
    weights = [1.0 / (rank + 1) for rank in range(len(order))]

    ts = datetime.fromisoformat(args.start)
    change_index = int(args.events * args.change_at)
    out = []
    for i in range(args.events):
        ts += timedelta(seconds=rng.randint(15, 75))
        after = i >= change_index
        if after and args.new_topic and rng.random() < args.new_topic:
            query = rng.choice(NEW_TOPIC)
            event = {
                "ts": ts.isoformat(),
                "query": query,
                "answered": False,
                "retrieved": [],
                "model": "policyfinder-http-hybrid",
                "latency_ms": round(rng.uniform(40, 70), 1),
            }
            out.append(event)
            continue
        base = rng.choices(bank, weights=weights, k=1)[0]
        event = {
            "ts": ts.isoformat(),
            "query": base["query"],
            "answered": base["answered"],
            "retrieved": list(base.get("retrieved") or []),
            "model": base.get("model", "policyfinder-http-hybrid"),
        }
        latency = base.get("latency_ms")
        if latency:
            event["latency_ms"] = round(latency * rng.lognormvariate(0, 0.15), 1)
        if after and args.regress and event["answered"] and rng.random() < args.regress:
            event["answered"] = False
            event["retrieved"] = []
        out.append(event)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in out:
            fh.write(json.dumps(e) + "\n")
    print(f"{path}: {len(out)} events (change at {change_index}, regress={args.regress}, new_topic={args.new_topic})")


if __name__ == "__main__":
    main()
