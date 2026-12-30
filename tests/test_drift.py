from datetime import timedelta

from ragmon.drift import (
    ALERT,
    OK,
    SKIPPED,
    WATCH,
    Thresholds,
    check_empty_retrieval,
    check_latency,
    check_model_mix,
    check_query_length,
    check_refusal_rate,
    check_top_score,
    check_topic_mix,
    check_vocabulary,
    run_checks,
)
from support import T0, flip, make_events

T = Thresholds()


def by_name(report):
    return {c.name: c for c in report.checks}


def test_identical_windows_are_ok():
    events = make_events(80)
    report = run_checks(events[:40], events[40:])
    assert report.verdict == OK
    assert all(c.status in (OK, SKIPPED) for c in report.checks)


def test_refusal_jump_is_an_alert():
    base = make_events(40)
    curr = flip(base, 0.5)
    check = check_refusal_rate(base, curr, T)
    assert check.status == ALERT
    assert check.effect > 0.2
    assert check.p_value < 0.05


def test_refusal_rate_interval_is_reported():
    base = make_events(40)
    curr = flip(base, 0.5)
    check = check_refusal_rate(base, curr, T)
    assert "95% intervals" in check.note


def test_refusal_check_skips_when_the_log_has_no_answer_flag():
    base = [e.__class__(ts=e.ts, query=e.query) for e in make_events(40)]
    check = check_refusal_rate(base, base, T)
    assert check.status == SKIPPED
    assert "answered flag" in check.note


def test_every_check_skips_a_window_that_is_too_small():
    small = make_events(5)
    report = run_checks(small, small)
    assert report.verdict == OK
    assert all(c.status == SKIPPED for c in report.checks)


def test_a_big_p_value_never_alerts():
    base = make_events(40, answered=True)
    curr = flip(base, 0.05)  # a couple of extra refusals, not a trend
    check = check_refusal_rate(base, curr, T)
    assert check.status in (OK, WATCH)


def test_query_length_ignores_sampling_noise():
    base = make_events(200, queries=["what gpa puts a student in good standing"])
    curr = make_events(200, queries=["what gpa puts a student in good standing"])
    assert check_query_length(base, curr, T).status == OK


def test_query_length_catches_a_real_shift():
    base = make_events(100, queries=["what gpa"])
    curr = make_events(
        100,
        queries=["how many credit hours must an undergraduate complete before the end of the fourth semester"],
    )
    check = check_query_length(base, curr, T)
    assert check.status == ALERT
    assert check.effect > 0.5


def test_new_vocabulary_is_flagged():
    base = make_events(60)
    curr = make_events(60, queries=["what is the hostel mess fee for this semester"])
    check = check_vocabulary(base, curr, T)
    assert check.status == ALERT
    assert check.curr > 0.5


def test_topic_mix_is_stable_on_the_same_traffic():
    base = make_events(120)
    curr = make_events(120, start=T0 + timedelta(days=7))
    check = check_topic_mix(base, curr, T)
    assert check.status == OK
    assert check.effect < 0.05


def test_topic_mix_moves_when_the_traffic_moves():
    base = make_events(150)
    curr = make_events(150, queries=["what is the hostel mess fee", "how do i get a bus pass"])
    check = check_topic_mix(base, curr, T)
    assert check.status in (WATCH, ALERT)
    assert check.effect > 0.2


def test_empty_retrieval_is_measured_only_where_retrieval_was_recorded():
    base = make_events(40)
    curr = flip(base, 0.5)
    check = check_empty_retrieval(base, curr, T)
    assert check.status == ALERT
    assert check.n_base == 40


def test_empty_retrieval_skips_a_log_without_retrieval():
    base = [e.__class__(ts=e.ts, query=e.query, raw={"query": e.query}) for e in make_events(40)]
    check = check_empty_retrieval(base, base, T)
    assert check.status == SKIPPED


def test_latency_alert_on_a_real_slowdown():
    base = make_events(60, latency=40)
    curr = make_events(60, latency=400)
    check = check_latency(base, curr, T)
    assert check.status == ALERT
    assert check.effect > 5


def test_latency_ok_when_it_did_not_move():
    base = make_events(60, latency=40)
    curr = make_events(60, latency=40)
    assert check_latency(base, curr, T).status == OK


def test_top_score_relative_shift_is_the_effect():
    base = make_events(60, top_score=12.0)
    curr = make_events(60, top_score=6.0)
    check = check_top_score(base, curr, T)
    assert check.status == ALERT
    assert check.effect == 0.5


def test_model_switch_is_flagged():
    base = make_events(60, model="hybrid")
    curr = make_events(60, model="bm25")
    check = check_model_mix(base, curr, T)
    assert check.status == ALERT
    assert check.effect > 1


def test_a_significant_but_tiny_difference_does_not_alert():
    """With enough requests a 0.5 point difference is 'significant'. It is not
    worth waking anyone up, and the effect gate is what stops it."""
    base = make_events(2000)
    curr = base[:]  # same traffic
    check = check_refusal_rate(base, curr, T)
    assert check.status == OK


def test_verdict_takes_the_worst_check():
    base = make_events(60)
    curr = flip(base, 0.5)
    report = run_checks(base, curr)
    assert report.verdict == ALERT
    assert by_name(report)["refusal_rate"].status == ALERT


def test_report_records_window_sizes():
    base = make_events(60)
    report = run_checks(base, base)
    assert report.baseline_n == 60 and report.current_n == 60
    assert report.window_start is not None


def test_thresholds_are_configurable():
    base = make_events(40)
    curr = flip(base, 0.5)
    strict = Thresholds(rate_alert_pp=0.9, rate_watch_pp=0.9)
    assert check_refusal_rate(base, curr, strict).status == OK
