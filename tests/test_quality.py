from pathlib import Path

import pytest

from ragmon.quality import Record, load_run, normalize

RUNS = Path(__file__).resolve().parents[1] / "data" / "runs"


def record(**kwargs) -> Record:
    base = dict(
        item_id="x-1",
        split="dev",
        answerable=True,
        question="What GPA is good standing?",
        doc="oakton",
        gold_page=31,
        answer="Students who attain a minimum GPA of 2.0 are in good standing.",
        abstained=False,
        retrieved=[("oakton", 31)],
        citations=[("oakton", 31)],
        answer_key=["2.0"],
    )
    base.update(kwargs)
    return Record(**base)


def test_a_right_answer_with_the_right_page_passes():
    assert record().passed() is True


def test_a_right_answer_without_the_citation_fails():
    assert record(citations=[("oakton", 30)]).passed() is False


def test_a_missing_answer_key_fails():
    assert record(answer="Students are in good standing.").passed() is False


def test_abstaining_on_an_answerable_question_fails():
    assert record(abstained=True).passed() is False


def test_refusing_an_unanswerable_question_passes():
    assert record(answerable=False, abstained=True, doc=None, gold_page=None).passed() is True


def test_answering_an_unanswerable_question_fails():
    assert record(answerable=False, abstained=False, doc=None, gold_page=None).passed() is False


def test_normalize_survives_pdf_punctuation():
    assert normalize("2.0") == normalize("2.0")
    assert normalize("the  “College”  rule") == "the college rule"
    assert normalize("line\nbreak") == "line break"


def test_page_hit_at_k():
    r = record(retrieved=[("gdgu", 4), ("oakton", 31)])
    assert r.page_hit_at(2) is True
    assert r.page_hit_at(1) is False


def test_loading_a_real_run_file():
    run = load_run(RUNS / "run-policyfinder-hybrid.json")
    assert len(run.records) == 40
    assert run.system.startswith("policyfinder")
    assert sum(1 for r in run.records if r.passed()) == 24


def test_by_id_can_filter_the_split():
    run = load_run(RUNS / "run-policyfinder-hybrid.json")
    dev = run.by_id("dev")
    assert len(dev) == 20
    assert all(r.split == "dev" for r in dev.values())


def test_the_pass_rule_reproduces_the_harness_figure_on_every_run():
    """The claim in the README, checked: for each of the four real runs, the
    number of questions this pass rule calls correct matches the end-to-end
    figure the eval harness itself reported."""
    import json

    for path in sorted(RUNS.glob("run-*.json")):
        run = load_run(path)
        passed = sum(1 for r in run.records if r.passed()) / len(run.records)
        reported = json.loads(path.read_text())["summaries"]["all"]["end_to_end"]
        assert passed == pytest.approx(reported), path.name


def test_a_run_file_without_records_is_rejected(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text('{"system": "x", "records": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run(path)
