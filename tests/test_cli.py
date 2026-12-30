import json
from pathlib import Path

from ragmon.cli import main
from ragmon.compare import compare_runs
from ragmon.drift import run_checks
from ragmon.quality import load_run
from ragmon.report import compare_json, compare_markdown, drift_json, drift_markdown
from support import flip, make_events

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "logs"
RUNS = ROOT / "data" / "runs"


def test_drift_cli_alerts_on_the_real_regression(tmp_path, capsys):
    code = main(
        [
            "drift",
            "--baseline",
            str(LOGS / "baseline.jsonl"),
            "--current",
            str(LOGS / "current.jsonl"),
            "--markdown",
            str(tmp_path / "r.md"),
            "--json",
            str(tmp_path / "r.json"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "Verdict: ALERT" in out
    assert (tmp_path / "r.md").exists()
    payload = json.loads((tmp_path / "r.json").read_text())
    assert payload["verdict"] == "alert"
    assert payload["baseline_n"] == 40


def test_drift_cli_is_quiet_on_unchanged_windows(tmp_path, capsys):
    path = tmp_path / "same.jsonl"
    events = make_events(120)
    path.write_text("\n".join(
        json.dumps(
            {
                "ts": e.ts.isoformat(),
                "query": e.query,
                "answered": e.answered,
                "retrieved": [list(p) for p in e.retrieved],
                "top_score": e.top_score,
                "latency_ms": e.latency_ms,
                "model": e.model,
            }
        )
        for e in events
    ) + "\n", encoding="utf-8")
    code = main(["drift", "--log", str(path)])
    assert code == 0
    assert "Verdict: OK" in capsys.readouterr().out


def test_drift_cli_can_split_on_a_timestamp(capsys):
    code = main(
        ["drift", "--log", str(LOGS / "baseline.jsonl"), "--split-at", "2026-12-18T00:00:00+05:30"]
    )
    assert code in (0, 1, 2)
    assert "baseline window" in capsys.readouterr().out


def test_compare_cli_alerts_on_the_real_runs(tmp_path, capsys):
    code = main(
        [
            "compare",
            "--before",
            str(RUNS / "run-policyfinder-hybrid.json"),
            "--after",
            str(RUNS / "run-policyfinder-bm25.json"),
            "--markdown",
            str(tmp_path / "c.md"),
            "--json",
            str(tmp_path / "c.json"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "Verdict: ALERT" in out
    payload = json.loads((tmp_path / "c.json").read_text())
    assert payload["n_paired"] == 40
    assert payload["mcnemar_p"] < 0.05
    assert payload["changed_items"]


def test_power_cli_reports_the_minimum_detectable_effect(capsys):
    assert main(["power", "--p1", "0.6", "--n", "40"]) == 0
    out = capsys.readouterr().out
    assert "smallest detectable change" in out
    assert "27%" in out


def test_drift_markdown_lists_every_check():
    events = make_events(80)
    text = drift_markdown(run_checks(events[:40], events[40:]))
    assert "| check | family |" in text
    assert "`refusal_rate`" in text


def test_drift_json_round_trips_through_json():
    events = make_events(80)
    payload = drift_json(run_checks(events[:40], flip(events[40:], 0.5)))
    assert json.loads(json.dumps(payload))["verdict"] == "alert"
    assert {c["name"] for c in payload["checks"]} >= {"refusal_rate", "latency"}


def test_compare_markdown_states_the_sample_limit():
    cmp = compare_runs(
        load_run(RUNS / "run-policyfinder-hybrid.json"),
        load_run(RUNS / "run-policyfinder-bm25.json"),
    )
    text = compare_markdown(cmp)
    assert "can only reliably detect a change of about" in text
    assert "McNemar" in text
    assert json.loads(json.dumps(compare_json(cmp)))["verdict"] == "alert"
