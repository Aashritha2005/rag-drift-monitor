"""Did the change make it worse, and is that bigger than noise?

Two eval runs over the same questions are a paired experiment: each question
is its own control. That pairing is why a 40-question set is not useless, and
also why an unpaired comparison of two percentages overstates the evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import stats
from .quality import Record, Run


@dataclass
class ItemDiff:
    item_id: str
    question: str
    before: bool
    after: bool
    kind: str  # regression | improvement | unchanged


@dataclass
class Comparison:
    before_system: str
    after_system: str
    before_description: str
    after_description: str
    n_paired: int
    n_before_only: list[str] = field(default_factory=list)
    n_after_only: list[str] = field(default_factory=list)
    before_pass: int = 0
    after_pass: int = 0
    discordant_regressions: int = 0  # passed before, fails after
    discordant_improvements: int = 0  # failed before, passes after
    mcnemar_p: float = 1.0
    diff: float = 0.0
    diff_ci: tuple[float, float] = (0.0, 0.0)
    mde: float = 0.0
    answer_rate_before: float | None = None
    answer_rate_after: float | None = None
    answer_rate_p: float | None = None
    diffs: list[ItemDiff] = field(default_factory=list)
    split: str | None = None

    @property
    def verdict(self) -> str:
        """A regression needs a significant drop in the paired test. A big
        drop that is not significant is a watch: worth another run, not a
        rollback."""
        if self.mcnemar_p <= 0.05 and self.discordant_regressions > self.discordant_improvements:
            return "alert"
        if self.diff < 0 and self.mcnemar_p <= 0.05:
            return "alert"
        if self.diff <= -self.mde:
            return "watch"
        return "ok"

    @property
    def pass_rate_before(self) -> float:
        return self.before_pass / self.n_paired if self.n_paired else 0.0

    @property
    def pass_rate_after(self) -> float:
        return self.after_pass / self.n_paired if self.n_paired else 0.0


def compare_runs(before: Run, after: Run, split: str | None = None) -> Comparison:
    b = before.by_id(split)
    a = after.by_id(split)
    shared = [i for i in b if i in a]
    if not shared:
        raise ValueError(
            "the two runs share no question ids; a paired comparison needs the same eval set"
        )
    flags_before = [b[i].passed() for i in shared]
    flags_after = [a[i].passed() for i in shared]

    regressions = sum(1 for x, y in zip(flags_before, flags_after) if x and not y)
    improvements = sum(1 for x, y in zip(flags_before, flags_after) if y and not x)

    cmp = Comparison(
        before_system=before.system,
        after_system=after.system,
        before_description=before.description,
        after_description=after.description,
        n_paired=len(shared),
        n_before_only=sorted(set(b) - set(a)),
        n_after_only=sorted(set(a) - set(b)),
        before_pass=sum(flags_before),
        after_pass=sum(flags_after),
        discordant_regressions=regressions,
        discordant_improvements=improvements,
        mcnemar_p=stats.mcnemar_exact(regressions, improvements),
        diff=(sum(flags_after) - sum(flags_before)) / len(shared),
        diff_ci=stats.rate_difference_ci(flags_before, flags_after),
        split=split,
    )
    cmp.mde = stats.mde_two_proportions(
        cmp.pass_rate_before or 0.5, len(shared)
    )

    # Answer rate, as a second paired signal: a system that stops answering is
    # failing even when its answered questions are still right.
    ans_before = [not b[i].abstained for i in shared if b[i].answerable]
    ans_after = [not a[i].abstained for i in shared if a[i].answerable]
    if ans_before:
        cmp.answer_rate_before = sum(ans_before) / len(ans_before)
        cmp.answer_rate_after = sum(ans_after) / len(ans_after)
        gained = sum(1 for x, y in zip(ans_before, ans_after) if y and not x)
        lost = sum(1 for x, y in zip(ans_before, ans_after) if x and not y)
        cmp.answer_rate_p = stats.mcnemar_exact(lost, gained)

    for item in shared:
        rb, ra = b[item], a[item]
        fb, fa = rb.passed(), ra.passed()
        kind = "unchanged"
        if fb and not fa:
            kind = "regression"
        elif fa and not fb:
            kind = "improvement"
        cmp.diffs.append(ItemDiff(item, rb.question, fb, fa, kind))
    return cmp


def flaky_items(cmp: Comparison) -> list[ItemDiff]:
    """Questions whose result changed either way. These are the ones to read:
    a regression list of two questions is a bug report, a number is not."""
    return [d for d in cmp.diffs if d.kind != "unchanged"]
