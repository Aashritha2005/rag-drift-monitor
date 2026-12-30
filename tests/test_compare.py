from pathlib import Path

import pytest

from ragmon.compare import compare_runs
from ragmon.quality import Record, Run, load_run

RUNS = Path(__file__).resolve().parents[1] / "data" / "runs"


def make_run(name: str, passes: list[bool]) -> Run:
    records = [
        Record(
            item_id=f"q{i}",
            split="dev",
            answerable=True,
            question=f"question {i}",
            doc="oakton",
            gold_page=10,
            answer="the answer 2.0",
            abstained=not ok,
            retrieved=[("oakton", 10)],
            citations=[("oakton", 10)] if ok else [],
            answer_key=["2.0"],
        )
        for i, ok in enumerate(passes)
    ]
    return Run(path=name, system=name, description="", records=records)


def test_two_identical_runs_show_no_change():
    flags = [True, False] * 20
    cmp = compare_runs(make_run("a", flags), make_run("b", flags))
    assert cmp.diff == 0.0
    assert cmp.mcnemar_p == 1.0
    assert cmp.verdict == "ok"


def test_a_clean_regression_alerts():
    before = [True] * 30 + [False] * 10
    after = [False] * 20 + [True] * 10 + [False] * 10
    cmp = compare_runs(make_run("before", before), make_run("after", after))
    assert cmp.discordant_regressions == 20
    assert cmp.discordant_improvements == 0
    assert cmp.mcnemar_p < 1e-4
    assert cmp.verdict == "alert"


def test_a_clean_improvement_is_not_a_regression():
    before = [False] * 20 + [True] * 20
    after = [True] * 20 + [True] * 20
    cmp = compare_runs(make_run("before", before), make_run("after", after))
    assert cmp.diff > 0
    assert cmp.verdict == "ok"


def test_small_changes_are_watched_not_alarmed():
    before = [True] * 24 + [False] * 16
    after = [True] * 22 + [False] * 18
    cmp = compare_runs(make_run("before", before), make_run("after", after))
    assert cmp.verdict in ("ok", "watch")


def test_runs_over_different_question_sets_are_refused():
    a = make_run("a", [True, False])
    b = make_run("b", [True, False])
    b.records[0].item_id = "other"
    b.records[1].item_id = "other2"
    with pytest.raises(ValueError):
        compare_runs(a, b)


def test_unpaired_items_are_listed():
    a = make_run("a", [True, True, True])
    b = make_run("b", [True, True])
    cmp = compare_runs(a, b)
    assert cmp.n_paired == 2
    assert cmp.n_before_only == ["q2"]


def test_the_report_says_what_the_sample_could_detect():
    cmp = compare_runs(make_run("a", [True, False] * 20), make_run("b", [True, False] * 20))
    assert 0.2 < cmp.mde < 0.4


def test_answer_rate_is_compared_separately():
    before = make_run("a", [True] * 20)
    after = make_run("b", [True] * 10 + [False] * 10)
    cmp = compare_runs(before, after)
    assert cmp.answer_rate_before == 1.0
    assert cmp.answer_rate_after == 0.5
    assert cmp.answer_rate_p < 0.01


def test_real_runs_from_her_policy_finder():
    """The two runs this project was built on: hybrid retrieval, then the same
    service switched to keyword-only."""
    hybrid = load_run(RUNS / "run-policyfinder-hybrid.json")
    bm25 = load_run(RUNS / "run-policyfinder-bm25.json")
    cmp = compare_runs(hybrid, bm25)
    assert cmp.n_paired == 40
    assert cmp.before_pass == 24 and cmp.after_pass == 14
    assert cmp.discordant_regressions > cmp.discordant_improvements
    assert cmp.mcnemar_p < 0.05
    assert cmp.verdict == "alert"


def test_the_split_flag_scores_only_one_half():
    hybrid = load_run(RUNS / "run-policyfinder-hybrid.json")
    bm25 = load_run(RUNS / "run-policyfinder-bm25.json")
    cmp = compare_runs(hybrid, bm25, split="test")
    assert cmp.n_paired == 20


def test_changed_items_name_the_questions():
    hybrid = load_run(RUNS / "run-policyfinder-hybrid.json")
    bm25 = load_run(RUNS / "run-policyfinder-bm25.json")
    cmp = compare_runs(hybrid, bm25)
    changed = [d for d in cmp.diffs if d.kind != "unchanged"]
    assert len(changed) == cmp.discordant_regressions + cmp.discordant_improvements
    assert all(d.question for d in changed)
