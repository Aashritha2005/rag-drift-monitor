"""The checks themselves.

Each check compares one property of the baseline window with the same property
in the current window and returns a Check: the two values, the effect size in
its natural unit, a p-value where a test exists, and a status. No check
decides the verdict alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from . import stats
from .events import Event
from . import textfeat

OK = "ok"
WATCH = "watch"
ALERT = "alert"
SKIPPED = "skipped"


@dataclass
class Thresholds:
    """Where the lines are. Defaults are deliberately blunt: a monitor that
    fires on a 3-point wobble gets muted, and a muted monitor is worse than
    none."""

    min_n: int = 30
    alpha: float = 0.05
    fdr_q: float = 0.05
    # effect sizes in natural units
    rate_watch_pp: float = 0.10
    rate_alert_pp: float = 0.20
    ks_watch: float = 0.15
    ks_alert: float = 0.25
    tvd_watch: float = 0.10
    tvd_alert: float = 0.20
    relative_watch: float = 0.10
    relative_alert: float = 0.25
    ratio_watch: float = 1.25
    ratio_alert: float = 1.60
    js_watch: float = 0.05
    js_alert: float = 0.15
    psi_watch: float = 0.10
    psi_alert: float = 0.25
    novelty_watch: float = 0.05
    novelty_alert: float = 0.15
    topic_watch: float = 0.10
    topic_alert: float = 0.25


@dataclass
class Check:
    name: str
    family: str
    status: str
    n_base: int
    n_curr: int
    base: float | None = None
    curr: float | None = None
    effect: float | None = None
    p_value: float | None = None
    unit: str = ""
    note: str = ""


@dataclass
class DriftReport:
    baseline_n: int
    current_n: int
    window_start: datetime | None
    window_end: datetime | None
    checks: list[Check] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        statuses = {c.status for c in self.checks}
        if ALERT in statuses:
            return ALERT
        if WATCH in statuses:
            return WATCH
        return OK


def _has_retrieval(e: Event) -> bool:
    """An empty list and a missing field are different things: one says the
    search found nothing, the other says this log never recorded it."""
    return e.raw.get("retrieved") is not None


def _too_small(a: list, b: list, t: Thresholds) -> str | None:
    if len(a) < t.min_n or len(b) < t.min_n:
        return f"needs {t.min_n} events per window, has {len(a)} and {len(b)}"
    return None


LENGTH_BINS = ((0, 4), (5, 6), (7, 8), (9, 11), (12, 15), (16, 10_000))


def _hist(values: list[int], bins=LENGTH_BINS) -> list[int]:
    counts = [0] * len(bins)
    for v in values:
        for i, (lo, hi) in enumerate(bins):
            if lo <= v <= hi:
                counts[i] += 1
                break
    return counts


def check_query_length(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    """Are questions getting longer or shorter?

    Token counts are small integers, so the two windows are compared as
    histograms with a G-test rather than with a Kolmogorov-Smirnov test: KS
    assumes a continuous distribution and heavy ties make its p-value a lie.
    The effect size is the total variation distance between the two histograms.
    """
    a = textfeat.length_stats([e.query for e in base])
    b = textfeat.length_stats([e.query for e in curr])
    check = Check("query_length", "traffic", OK, len(a), len(b), unit="tokens")
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    ha, hb = _hist(a), _hist(b)
    _, p, _ = stats.g_test(ha, hb)
    tvd = 0.5 * sum(abs(x / len(a) - y / len(b)) for x, y in zip(ha, hb))
    check.base = sum(a) / len(a)
    check.curr = sum(b) / len(b)
    check.effect, check.p_value = tvd, p
    check.note = (
        f"mean {check.base:.1f} -> {check.curr:.1f} tokens, "
        f"median {stats.quantile(a, 0.5):.0f} -> {stats.quantile(b, 0.5):.0f}, "
        f"histogram distance {tvd:.2f}"
    )
    check.status = _status(p, tvd, t.tvd_watch, t.tvd_alert, t)
    return check


def check_vocabulary(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    qa = [e.query for e in base]
    qb = [e.query for e in curr]
    check = Check("vocabulary_novelty", "traffic", OK, len(qa), len(qb), unit="share")
    reason = _too_small(qa, qb, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    rate = textfeat.novelty_rate(qb, qa)
    check.base = 0.0
    check.curr = rate
    check.effect = rate
    check.note = f"{rate:.1%} of current query words never appear in the baseline"
    # No test: this is a descriptive signal, and the report says so.
    check.status = ALERT if rate >= t.novelty_alert else WATCH if rate >= t.novelty_watch else OK
    return check


def _topic_of(query: str, idf: dict[str, float], idf_unseen: float) -> str:
    """The word that best identifies a request: the rarest one in the baseline
    window, so "condonation" beats "college" every time."""
    toks = textfeat.words(query)
    if not toks:
        return "(empty)"
    return max(toks, key=lambda w: (idf.get(w, idf_unseen), -len(w)))


def check_topic_mix(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    """Where the traffic is coming from, one request per observation.

    Each request is labelled with its most informative word, and the two
    windows' label mixes are compared with a G-test. One request is one
    observation, so a chatty question does not count twice.
    """
    qa = [e.query for e in base]
    qb = [e.query for e in curr]
    check = Check("topic_mix", "traffic", OK, len(qa), len(qb), unit="PSI")
    reason = _too_small(qa, qb, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    idf = textfeat.build_idf(qa)
    idf_unseen = math.log(1 + (1 + len(qa)) / 1.0) + 1.0
    la = [_topic_of(q, idf, idf_unseen) for q in qa]
    lb = [_topic_of(q, idf, idf_unseen) for q in qb]
    # A label that appears once in each window says nothing about the mix and
    # makes a sparse table. Recurring topics stay named; the tail is pooled.
    keep = {x for x in set(la) | set(lb) if la.count(x) + lb.count(x) >= 3}
    la = [x if x in keep else "(rare)" for x in la]
    lb = [x if x in keep else "(rare)" for x in lb]
    labels = sorted(set(la) | set(lb))
    counts_a = [la.count(x) for x in labels]
    counts_b = [lb.count(x) for x in labels]
    psi = stats.psi_from_proportions(
        [c / len(la) for c in counts_a], [c / len(lb) for c in counts_b]
    )
    _, p, _ = stats.g_test(counts_a, counts_b)
    named = [x for x in labels if x != "(rare)"]
    movers = sorted(
        named,
        key=lambda x: abs((lb.count(x) / len(lb)) - (la.count(x) / len(la))),
        reverse=True,
    )[:3]
    check.effect, check.p_value = psi, p
    check.base, check.curr = 0.0, psi
    if movers:
        check.note = (
            f"{len(named)} recurring topics; biggest movers: "
            + ", ".join(
                f"'{m}' {la.count(m) / len(la):.0%}->{lb.count(m) / len(lb):.0%}" for m in movers
            )
        )
    else:
        check.note = "no topic recurs three times across both windows"
    check.status = _status(p, psi, t.topic_watch, t.topic_alert, t)
    return check


def check_refusal_rate(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    a = [e for e in base if e.answered is not None]
    b = [e for e in curr if e.answered is not None]
    check = Check("refusal_rate", "behaviour", OK, len(a), len(b), unit="pp")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no answered flag in the log, so refusal cannot be measured"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    ra = sum(1 for e in a if not e.answered) / len(a)
    rb = sum(1 for e in b if not e.answered) / len(b)
    ka = sum(1 for e in a if not e.answered)
    kb = sum(1 for e in b if not e.answered)
    p = stats.fisher_exact(ka, len(a), kb, len(b))
    check.base, check.curr = ra, rb
    check.effect = abs(rb - ra)
    check.p_value = p
    lo_a, hi_a = stats.wilson_interval(ka, len(a))
    lo_b, hi_b = stats.wilson_interval(kb, len(b))
    check.note = (
        f"refused {ra:.1%} ({lo_a:.0%}-{hi_a:.0%}) -> {rb:.1%} ({lo_b:.0%}-{hi_b:.0%}); "
        f"95% intervals"
    )
    check.status = _status(p, check.effect, t.rate_watch_pp, t.rate_alert_pp, t)
    return check


def check_empty_retrieval(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    a = [e for e in base if _has_retrieval(e)]
    b = [e for e in curr if _has_retrieval(e)]
    check = Check("empty_retrieval", "retrieval", OK, len(a), len(b), unit="pp")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no retrieved pages in the log"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    ka = sum(1 for e in a if len(e.retrieved) == 0)
    kb = sum(1 for e in b if len(e.retrieved) == 0)
    ra, rb = ka / len(a), kb / len(b)
    check.base, check.curr = ra, rb
    check.effect = abs(rb - ra)
    check.p_value = stats.fisher_exact(ka, len(a), kb, len(b))
    check.note = f"no passage retrieved for {ra:.1%} -> {rb:.1%} of requests"
    check.status = _status(check.p_value, check.effect, t.rate_watch_pp, t.rate_alert_pp, t)
    return check


def check_page_mix(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    """Which page the assistant leans on, one request per observation (its top
    retrieved page). A re-index that starts citing a different page shows here
    before anyone notices a wrong citation."""
    a = [e for e in base if e.retrieved]
    b = [e for e in curr if e.retrieved]
    check = Check("top_page_mix", "retrieval", OK, len(a), len(b), unit="bits")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no retrieved pages in the log"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    la = [f"{e.retrieved[0][0]} p{e.retrieved[0][1]}" for e in a]
    lb = [f"{e.retrieved[0][0]} p{e.retrieved[0][1]}" for e in b]
    labels = sorted(set(la) | set(lb))
    counts_a = [la.count(x) for x in labels]
    counts_b = [lb.count(x) for x in labels]
    js = stats.jensen_shannon(counts_a, counts_b)
    _, p, _ = stats.g_test(counts_a, counts_b)
    check.effect, check.p_value = js, p
    check.base, check.curr = 0.0, js
    check.note = (
        f"{len(labels)} distinct top pages across both windows, JS={js:.3f} bits"
    )
    check.status = _status(p, js, t.js_watch, t.js_alert, t)
    return check


def check_top_score(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    a = [e.top_score for e in base if e.top_score is not None]
    b = [e.top_score for e in curr if e.top_score is not None]
    check = Check("top_score", "retrieval", OK, len(a), len(b), unit="score")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no top_score in the log"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    d, p = stats.ks_two_sample(a, b)
    check.base, check.curr = sum(a) / len(a), sum(b) / len(b)
    scale = max(abs(check.base), 1e-9)
    relative = abs(check.curr - check.base) / scale
    check.effect, check.p_value = relative, p
    check.note = (
        f"mean top score {check.base:.2f} -> {check.curr:.2f} "
        f"({relative:+.0%}), KS D={d:.3f}"
    )
    check.status = _status(p, relative, t.relative_watch, t.relative_alert, t)
    return check


def check_latency(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    a = [e.latency_ms for e in base if e.latency_ms is not None]
    b = [e.latency_ms for e in curr if e.latency_ms is not None]
    check = Check("latency", "latency", OK, len(a), len(b), unit="ms")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no latency_ms in the log"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    # Latency is heavy-tailed, so the test runs on log-latency and the report
    # shows the numbers a person cares about.
    la = [math.log(x + 1.0) for x in a]
    lb = [math.log(x + 1.0) for x in b]
    d, p = stats.ks_two_sample(la, lb)
    p50a, p50b = stats.quantile(a, 0.5), stats.quantile(b, 0.5)
    p95a, p95b = stats.quantile(a, 0.95), stats.quantile(b, 0.95)
    ratio = max(p95b / max(p95a, 1e-9), p95a / max(p95b, 1e-9))
    check.base, check.curr = p50a, p50b
    check.effect, check.p_value = ratio, p
    check.note = (
        f"p50 {p50a:.0f} -> {p50b:.0f} ms, p95 {p95a:.0f} -> {p95b:.0f} ms "
        f"(x{ratio:.2f}), KS D={d:.3f}"
    )
    check.status = _status(p, ratio, t.ratio_watch, t.ratio_alert, t)
    return check


def check_model_mix(base: list[Event], curr: list[Event], t: Thresholds) -> Check:
    a = [e.model for e in base if e.model]
    b = [e.model for e in curr if e.model]
    check = Check("model_mix", "traffic", OK, len(a), len(b), unit="PSI")
    if not a or not b:
        check.status = SKIPPED
        check.note = "no model field in the log"
        return check
    reason = _too_small(a, b, t)
    if reason:
        check.status, check.note = SKIPPED, reason
        return check
    models = sorted(set(a) | set(b))
    pa = [sum(1 for m in a if m == x) / len(a) for x in models]
    pb = [sum(1 for m in b if m == x) / len(b) for x in models]
    psi = stats.psi_from_proportions(pa, pb)
    check.effect = psi
    check.note = ", ".join(f"{m} {x:.0%}->{y:.0%}" for m, x, y in zip(models, pa, pb))
    check.status = ALERT if psi >= t.psi_alert else WATCH if psi >= t.psi_watch else OK
    return check


def _status(p: float | None, effect: float | None, watch: float, alert: float, t: Thresholds) -> str:
    """Significant *and* big enough to matter. A p-value on a huge sample can
    flag a difference nobody would act on, so both have to agree."""
    if effect is None:
        return SKIPPED
    if p is not None and p <= t.alpha and effect >= alert:
        return ALERT
    if p is not None and p <= t.alpha and effect >= watch:
        return WATCH
    return OK


CHECKS = (
    check_query_length,
    check_vocabulary,
    check_topic_mix,
    check_refusal_rate,
    check_empty_retrieval,
    check_page_mix,
    check_top_score,
    check_latency,
    check_model_mix,
)


def run_checks(
    base: list[Event], curr: list[Event], thresholds: Thresholds | None = None
) -> DriftReport:
    """Run every check, then apply a false-discovery-rate correction across the
    checks that produced a p-value.

    Without the correction, nine checks at alpha=0.05 give roughly a one in
    three chance of a false alert per report.
    """
    t = thresholds or Thresholds()
    checks = [fn(base, curr, t) for fn in CHECKS]

    tested = [c for c in checks if c.p_value is not None]
    keep = stats.benjamini_hochberg([c.p_value for c in tested], q=t.fdr_q)
    for check, survives in zip(tested, keep):
        if check.status == ALERT and not survives:
            # Significant on its own, but not after correcting for how many
            # checks ran. Downgrade rather than delete: the report still shows it.
            check.status = WATCH
            check.note += "; not significant after FDR correction"

    return DriftReport(
        baseline_n=len(base),
        current_n=len(curr),
        window_start=base[0].ts if base else None,
        window_end=curr[-1].ts if curr else None,
        checks=checks,
    )
