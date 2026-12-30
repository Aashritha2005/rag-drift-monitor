"""Command line.

    ragmon drift --baseline before.jsonl --current after.jsonl
    ragmon drift --log week.jsonl --split-at 2026-12-24T00:00:00+05:30
    ragmon compare --before run-a.json --after run-b.json
    ragmon power --p1 0.6 --n 40

Exit codes: 0 ok, 1 watch, 2 alert. That is the point of a monitor in CI: a
deploy that makes the assistant worse fails the pipeline instead of being
noticed by a student.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import stats
from .compare import compare_runs
from .drift import Thresholds, run_checks
from .events import load_events, split_events
from .quality import load_run
from .report import compare_json, compare_markdown, drift_json, drift_markdown

EXIT = {"ok": 0, "watch": 1, "alert": 2}


def _load_pair(args):
    if args.log:
        events, problems = load_events(args.log)
        split_at = datetime.fromisoformat(args.split_at) if args.split_at else None
        base, curr = split_events(events, split_at=split_at, fraction=args.fraction)
        return base, curr, problems
    base, pb = load_events(args.baseline)
    curr, pc = load_events(args.current)
    return base, curr, pb + pc


def cmd_drift(args) -> int:
    base, curr, problems = _load_pair(args)
    thresholds = Thresholds(min_n=args.min_n, alpha=args.alpha, fdr_q=args.fdr_q)
    report = run_checks(base, curr, thresholds)
    report.problems = [f"line {p.line_no}: {p.reason}" for p in problems]
    text = drift_markdown(report)
    if report.problems:
        text += "\n## Lines the loader rejected\n\n"
        text += "\n".join(f"- {p}" for p in report.problems[:20]) + "\n"
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    if args.json:
        payload = drift_json(report)
        payload["rejected_lines"] = report.problems
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return EXIT[report.verdict]


def cmd_compare(args) -> int:
    before = load_run(args.before)
    after = load_run(args.after)
    cmp = compare_runs(before, after, split=args.split)
    text = compare_markdown(cmp)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(compare_json(cmp), indent=2), encoding="utf-8")
    return EXIT[cmp.verdict]


def cmd_power(args) -> int:
    mde = stats.mde_two_proportions(args.p1, args.n, alpha=args.alpha, power=args.power)
    lines = [
        "# Power",
        "",
        f"With {args.n} questions per run, at a baseline pass rate of {args.p1:.0%}:",
        "",
        f"- smallest detectable change: **{mde:.0%}** ({args.power:.0%} power, alpha {args.alpha})",
    ]
    for effect in (0.05, 0.10, 0.15, 0.20, 0.30):
        p2 = min(args.p1 + effect, 1.0)
        pw = stats.power_two_proportions(args.p1, p2, args.n, args.alpha)
        lines.append(f"- a real {effect:.0%} change is caught {pw:.0%} of the time")
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(
            json.dumps({"n": args.n, "p1": args.p1, "mde": mde, "alpha": args.alpha, "power": args.power}, indent=2),
            encoding="utf-8",
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragmon", description="drift and regression monitoring for a RAG assistant")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("drift", help="compare two windows of a query log")
    d.add_argument("--baseline", help="JSONL log for the baseline window")
    d.add_argument("--current", help="JSONL log for the current window")
    d.add_argument("--log", help="one JSONL log, split into two windows")
    d.add_argument("--split-at", help="ISO timestamp where the current window starts")
    d.add_argument("--fraction", type=float, default=0.5, help="split point when --split-at is not given")
    d.add_argument("--min-n", type=int, default=30, help="events needed per window for a check to run")
    d.add_argument("--alpha", type=float, default=0.05)
    d.add_argument("--fdr-q", type=float, default=0.05)
    d.add_argument("--markdown")
    d.add_argument("--json")
    d.set_defaults(func=cmd_drift)

    c = sub.add_parser("compare", help="paired comparison of two eval runs")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--split", help="dev, test, or omit for every question")
    c.add_argument("--markdown")
    c.add_argument("--json")
    c.set_defaults(func=cmd_compare)

    w = sub.add_parser("power", help="what a given number of questions can detect")
    w.add_argument("--p1", type=float, default=0.6, help="baseline pass rate")
    w.add_argument("--n", type=int, default=40)
    w.add_argument("--alpha", type=float, default=0.05)
    w.add_argument("--power", type=float, default=0.8)
    w.add_argument("--json")
    w.set_defaults(func=cmd_power)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
