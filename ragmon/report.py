"""Markdown rendering. Every number in the report is one line of the JSON the
same command writes next to it, so a reader can check any claim."""
from __future__ import annotations

from .compare import Comparison
from .drift import DriftReport, SKIPPED, WATCH, ALERT

MARK = {ALERT: "**ALERT**", WATCH: "watch", SKIPPED: "skipped"}


def _fmt(value, unit: str = "") -> str:
    if value is None:
        return "-"
    if unit == "pp":
        return f"{value:.1%}"
    if unit == "share":
        return f"{value:.1%}"
    if unit == "ms":
        return f"{value:.0f} ms"
    if unit in ("bits", "divergence", "PSI"):
        return f"{value:.3f}"
    if unit == "score":
        return f"{value:.2f}"
    if unit == "tokens":
        return f"{value:.1f}"
    return f"{value:.3f}"


def drift_markdown(report: DriftReport) -> str:
    lines = ["# Drift report", ""]
    lines.append(f"- baseline window: **{report.baseline_n}** events")
    lines.append(f"- current window: **{report.current_n}** events")
    if report.window_start and report.window_end:
        lines.append(f"- covers {report.window_start.isoformat()} to {report.window_end.isoformat()}")
    lines.append("")
    lines.append(f"## Verdict: {MARK.get(report.verdict, report.verdict).upper().replace('**','')}")
    lines.append("")
    counts = {ALERT: 0, WATCH: 0, SKIPPED: 0}
    for c in report.checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    lines.append(
        f"{counts.get(ALERT,0)} alert, {counts.get(WATCH,0)} watch, "
        f"{counts.get(SKIPPED,0)} skipped, "
        f"{sum(1 for c in report.checks if c.status == 'ok')} ok."
    )
    lines.append("")
    lines.append("| check | family | baseline | current | effect | p | status |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in report.checks:
        effect = "-" if c.effect is None else f"{c.effect:.3f}"
        p = "-" if c.p_value is None else (f"{c.p_value:.4f}" if c.p_value >= 1e-4 else f"{c.p_value:.1e}")
        lines.append(
            f"| `{c.name}` | {c.family} | {_fmt(c.base, c.unit)} | {_fmt(c.curr, c.unit)} | "
            f"{effect} | {p} | {MARK.get(c.status, c.status)} |"
        )
    lines.append("")
    notes = [c for c in report.checks if c.note]
    if notes:
        lines.append("## What each check saw")
        lines.append("")
        for c in notes:
            lines.append(f"- `{c.name}` ({c.n_base} vs {c.n_curr} events): {c.note}")
        lines.append("")
    lines.append(
        "Effect sizes are in the check's own unit: KS D for distributions, "
        "percentage points for rates, bits for the retrieved-page mix, PSI for "
        "the model mix. p-values are Fisher exact for rates, two-sample KS for "
        "distributions, and a two-sample G-test for the two mix checks; "
        "they are corrected across checks with Benjamini-Hochberg at q=0.05."
    )
    lines.append("")
    return "\n".join(lines)


def compare_markdown(cmp: Comparison) -> str:
    lines = ["# Regression report", ""]
    lines.append(f"- before: `{cmp.before_system}`, {cmp.before_description}")
    lines.append(f"- after: `{cmp.after_system}`, {cmp.after_description}")
    scope = cmp.split or "all questions"
    lines.append(f"- scope: {scope}, {cmp.n_paired} paired questions")
    if cmp.n_before_only or cmp.n_after_only:
        lines.append(
            f"- not paired: {len(cmp.n_before_only)} only in the first run, "
            f"{len(cmp.n_after_only)} only in the second"
        )
    lines.append("")
    lines.append(f"## Verdict: {cmp.verdict.upper()}")
    lines.append("")
    lines.append("| | before | after | change |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| end to end | {cmp.before_pass}/{cmp.n_paired} ({cmp.pass_rate_before:.1%}) | "
        f"{cmp.after_pass}/{cmp.n_paired} ({cmp.pass_rate_after:.1%}) | {cmp.diff:+.1%} |"
    )
    if cmp.answer_rate_before is not None:
        lines.append(
            f"| answered (answerable questions) | {cmp.answer_rate_before:.1%} | "
            f"{cmp.answer_rate_after:.1%} | {cmp.answer_rate_after - cmp.answer_rate_before:+.1%} |"
        )
    lines.append("")
    lo, hi = cmp.diff_ci
    lines.append(f"- paired difference: **{cmp.diff:+.1%}**, 95% bootstrap interval [{lo:+.1%}, {hi:+.1%}]")
    lines.append(
        f"- McNemar exact on the {cmp.discordant_regressions + cmp.discordant_improvements} "
        f"questions that changed: **p = {cmp.mcnemar_p:.4f}** "
        f"({cmp.discordant_regressions} broke, {cmp.discordant_improvements} fixed)"
    )
    if cmp.answer_rate_p is not None:
        lines.append(f"- answer-rate change: McNemar p = {cmp.answer_rate_p:.4f}")
    lines.append(
        f"- with {cmp.n_paired} questions, this test can only reliably detect a change of about "
        f"**{cmp.mde:.0%}** (80% power, alpha 0.05, unpaired approximation; the pairing makes "
        "the real threshold smaller, so read this as a ceiling). A smaller change is not evidence of no change."
    )
    lines.append("")
    changed = [d for d in cmp.diffs if d.kind != "unchanged"]
    if changed:
        lines.append("## Questions whose result changed")
        lines.append("")
        lines.append("| question | before | after |")
        lines.append("|---|---|---|")
        for d in changed:
            mark = "broke" if d.kind == "regression" else "fixed"
            lines.append(f"| {d.item_id}: {d.question} | {'pass' if d.before else 'fail'} | {'pass' if d.after else 'fail'} ({mark}) |")
        lines.append("")
    return "\n".join(lines)


def drift_json(report: DriftReport) -> dict:
    return {
        "verdict": report.verdict,
        "baseline_n": report.baseline_n,
        "current_n": report.current_n,
        "window_start": report.window_start.isoformat() if report.window_start else None,
        "window_end": report.window_end.isoformat() if report.window_end else None,
        "checks": [
            {
                "name": c.name,
                "family": c.family,
                "status": c.status,
                "n_base": c.n_base,
                "n_curr": c.n_curr,
                "base": c.base,
                "curr": c.curr,
                "effect": c.effect,
                "p_value": c.p_value,
                "unit": c.unit,
                "note": c.note,
            }
            for c in report.checks
        ],
    }


def compare_json(cmp: Comparison) -> dict:
    return {
        "verdict": cmp.verdict,
        "before": {"system": cmp.before_system, "description": cmp.before_description,
                   "pass": cmp.before_pass, "rate": cmp.pass_rate_before},
        "after": {"system": cmp.after_system, "description": cmp.after_description,
                  "pass": cmp.after_pass, "rate": cmp.pass_rate_after},
        "n_paired": cmp.n_paired,
        "diff": cmp.diff,
        "diff_ci": list(cmp.diff_ci),
        "mcnemar_p": cmp.mcnemar_p,
        "regressions": cmp.discordant_regressions,
        "improvements": cmp.discordant_improvements,
        "mde": cmp.mde,
        "answer_rate_before": cmp.answer_rate_before,
        "answer_rate_after": cmp.answer_rate_after,
        "answer_rate_p": cmp.answer_rate_p,
        "changed_items": [
            {"item_id": d.item_id, "question": d.question, "kind": d.kind}
            for d in cmp.diffs
            if d.kind != "unchanged"
        ],
    }
