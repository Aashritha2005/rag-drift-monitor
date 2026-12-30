"""Measure the monitor: how often does it cry wolf, and how often does it miss?

Runs the checks over many synthetic streams built by `make_stream.py`:

  null      nothing changed        -> every alert here is a false alert
  regress   a share of requests stop being answered after the midpoint
  topic     a share of requests move to questions the corpus cannot answer

Writes reports/study.md and reports/study.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragmon.drift import run_checks  # noqa: E402
from ragmon.events import load_events, split_events  # noqa: E402


def one_run(seed: int, events: int, **kwargs) -> Counter:
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as fh:
        path = Path(fh.name)
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("make_stream.py")),
        "--events",
        str(events),
        "--seed",
        str(seed),
        "--out",
        str(path),
    ]
    for key, value in kwargs.items():
        cmd += [f"--{key.replace('_', '-')}", str(value)]
    subprocess.run(cmd, check=True, capture_output=True)
    loaded, _ = load_events(path)
    base, curr = split_events(loaded, fraction=0.5)
    report = run_checks(base, curr)
    path.unlink()
    counts = Counter({c.name: c.status for c in report.checks})
    counts["verdict"] = report.verdict
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--events", type=int, default=2000)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    # (label, events per stream, kwargs for make_stream)
    scenarios = {
        "null": (args.events, {}),
        "regress 10pp": (args.events, {"regress": 0.15}),
        "regress 35pp": (args.events, {"regress": 0.5}),
        "regress 35pp, 200/window": (400, {"regress": 0.5}),
        "new topic": (args.events, {"new_topic": 0.5}),
    }
    results: dict = {}
    for name, (events, kwargs) in scenarios.items():
        verdicts = Counter()
        per_check = Counter()
        for seed in range(args.runs):
            counts = one_run(seed, events, **kwargs)
            verdicts[counts["verdict"]] += 1
            for check, status in counts.items():
                if check != "verdict" and status == "alert":
                    per_check[check] += 1
        results[name] = {
            "runs": args.runs,
            "events": events,
            "alert_rate": verdicts.get("alert", 0) / args.runs,
            "watch_rate": verdicts.get("watch", 0) / args.runs,
            "ok_rate": verdicts.get("ok", 0) / args.runs,
            "alert_by_check": {k: v / args.runs for k, v in sorted(per_check.items())},
        }
        print(name, results[name]["alert_rate"], results[name]["watch_rate"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = ["# Monitor behaviour", ""]
    lines.append(
        f"{args.runs} synthetic streams per row, split into two 50% windows. A "
        "stream is one simulated week of traffic. Alerts are counted per stream: "
        "a row at 100% caught every week, a row at 0% never cried wolf."
    )
    lines.append("")
    lines.append("| scenario | requests per stream | alert | watch | ok |")
    lines.append("|---|---|---|---|---|")
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['events']} | {r['alert_rate']:.0%} | {r['watch_rate']:.0%} | {r['ok_rate']:.0%} |"
        )
    lines.append("")
    lines.append("## Which check fired")
    lines.append("")
    checks = sorted({c for r in results.values() for c in r["alert_by_check"]})
    names = list(results)
    lines.append("| check | " + " | ".join(names) + " |")
    lines.append("|---" * (len(names) + 1) + "|")
    for check in checks:
        cells = " | ".join(f"{results[s]['alert_by_check'].get(check, 0):.0%}" for s in names)
        lines.append(f"| `{check}` | {cells} |")
    lines.append("")
    (out / "study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out / "study.md")


if __name__ == "__main__":
    main()
