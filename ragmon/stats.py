"""Small statistical toolkit, standard library only.

Every function here is pure and deterministic (permutation and bootstrap
routines take a seed), so a report can be reproduced exactly from the logs it
was computed from.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence

# ---------------------------------------------------------------- intervals


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. Behaves at small n, where the
    normal approximation returns impossible bounds."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------------------------- proportions


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _hypergeom_logpmf(k: int, row1: int, col1: int, total: int) -> float:
    """P(X = k) for a 2x2 table with fixed margins."""
    return (
        _log_comb(col1, k)
        + _log_comb(total - col1, row1 - k)
        - _log_comb(total, row1)
    )


def fisher_exact(a_events: int, a_n: int, b_events: int, b_n: int) -> float:
    """Two-sided Fisher exact test on two proportions.

    Used for rate comparisons (refusal rate, empty-retrieval rate) because
    window sizes here are small enough that a chi-square approximation is a
    guess, not a test. Two-sided means "as or more extreme in either
    direction", computed by summing table probabilities no larger than the
    observed one.
    """
    if a_n <= 0 or b_n <= 0:
        return 1.0
    row1, row2 = a_n, b_n
    col1 = a_events + b_events
    total = row1 + row2
    if col1 == 0 or col1 == total:
        return 1.0
    lo = max(0, row1 - (total - col1))
    hi = min(row1, col1)
    observed = _hypergeom_logpmf(a_events, row1, col1, total)
    # A little slack so floating point cannot drop the observed table itself.
    cutoff = observed + 1e-9
    p = 0.0
    for k in range(lo, hi + 1):
        lp = _hypergeom_logpmf(k, row1, col1, total)
        if lp <= cutoff:
            p += math.exp(lp)
    return min(1.0, p)


def mcnemar_exact(discordant_b: int, discordant_c: int) -> float:
    """Two-sided exact McNemar test on paired pass/fail results.

    b = passed before, failed after. c = failed before, passed after. Under the
    null the two kinds of change are equally likely, so b is Binomial(b + c, 1/2).
    """
    n = discordant_b + discordant_c
    if n == 0:
        return 1.0
    k = min(discordant_b, discordant_c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def rate_difference_ci(
    a_flags: Sequence[bool],
    b_flags: Sequence[bool],
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Paired bootstrap percentile interval for rate(b) - rate(a).

    Paired because the same questions are scored before and after: resampling
    items keeps the pairing, which is the whole reason a 40-question set can
    still say something.
    """
    if not a_flags or len(a_flags) != len(b_flags):
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(a_flags)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ra = sum(1 for i in idx if a_flags[i]) / n
        rb = sum(1 for i in idx if b_flags[i]) / n
        diffs.append(rb - ra)
    diffs.sort()
    lo_q = (1 - confidence) / 2
    hi_q = 1 - lo_q
    lo = diffs[int(lo_q * (len(diffs) - 1))]
    hi = diffs[int(hi_q * (len(diffs) - 1))]
    return (lo, hi)


# --------------------------------------------------------- distribution tests


def _ks_q(lambda_: float) -> float:
    """Kolmogorov distribution survival function."""
    if lambda_ < 0.2:
        return 1.0
    total = 0.0
    for j in range(1, 101):
        term = 2 * (-1) ** (j - 1) * math.exp(-2 * j * j * lambda_ * lambda_)
        total += term
        if abs(term) < 1e-12:
            break
    return max(0.0, min(1.0, total))


def ks_two_sample(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov: (D, p).

    D is the largest gap between the two empirical CDFs, evaluated at every
    observed value so that ties (two requests with the same latency, the same
    token count) cannot produce a gap that does not exist. p uses the
    asymptotic Kolmogorov distribution with the small-sample correction; at
    these window sizes it is an approximation, and the report says so.
    """
    if len(a) < 2 or len(b) < 2:
        return (0.0, 1.0)
    xs = sorted(a)
    ys = sorted(b)
    grid = sorted(set(xs) | set(ys))
    d = 0.0
    i = j = 0
    for value in grid:
        while i < len(xs) and xs[i] <= value:
            i += 1
        while j < len(ys) and ys[j] <= value:
            j += 1
        d = max(d, abs(i / len(xs) - j / len(ys)))
    en = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    lam = (en + 0.12 + 0.11 / en) * d
    return (d, _ks_q(lam))


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (the definition numpy uses)."""
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def psi_from_proportions(p: Sequence[float], q: Sequence[float], eps: float = 1e-4) -> float:
    """Population Stability Index between two binned distributions.

    The usual rule of thumb: below 0.1 the population is stable, 0.1-0.25 is a
    moderate shift worth a look, above 0.25 is a real shift. A rule of thumb is
    all PSI is - it has no p-value, which is why the report shows it next to
    tests that do.
    """
    total = 0.0
    for pi, qi in zip(p, q):
        pi = max(pi, eps)
        qi = max(qi, eps)
        total += (qi - pi) * math.log(qi / pi)
    return total


def jensen_shannon(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = no overlap)."""
    p = [max(x, eps) for x in p]
    q = [max(x, eps) for x in q]
    sp, sq = sum(p), sum(q)
    p = [x / sp for x in p]
    q = [x / sq for x in q]
    m = [(x + y) / 2 for x, y in zip(p, q)]
    kl = lambda a, b: sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def binned_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Proportions per bin for a fixed set of edges (last edge is inclusive)."""
    if not values:
        return [0.0] * (len(edges) - 1)
    counts = [0] * (len(edges) - 1)
    for v in values:
        placed = False
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1 if v >= edges[-1] else 0] += 1
    n = sum(counts) or 1
    return [c / n for c in counts]


# ------------------------------------------------------------------ power


def power_two_proportions(p1: float, p2: float, n_per_group: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided two-proportion test (normal approx)."""
    if n_per_group <= 0:
        return 0.0
    if p1 == p2:
        return alpha
    pbar = (p1 + p2) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n_per_group)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    if se1 == 0:
        return 1.0
    z_alpha = _z_for(1 - alpha / 2)
    crit = z_alpha * se0
    diff = abs(p2 - p1)
    power = 1 - _phi((crit - diff) / se1) + _phi((-crit - diff) / se1)
    return max(0.0, min(1.0, power))


def mde_two_proportions(
    p1: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute difference in proportion this sample size can detect.

    Bisection on the power function. This is the number that stops a team from
    reading a 5-point drop on a 40-question set as a fact.
    """
    if n_per_group <= 0:
        return 1.0
    lo, hi = 1e-6, 1.0 - p1 if p1 < 1 else 1.0
    if hi <= lo:
        return 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        target = min(p1 + mid, 1.0)
        if power_two_proportions(p1, target, n_per_group, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _z_for(p: float) -> float:
    """Inverse standard normal CDF by bisection (no scipy here)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ------------------------------------------------------------- multiplicity


def benjamini_hochberg(pvals: Sequence[float], q: float = 0.05) -> list[bool]:
    """Which hypotheses pass Benjamini-Hochberg at false-discovery rate q.

    Running eight checks per report at alpha=0.05 would fire a false alert
    roughly one report in three. BH keeps the expected share of false alerts
    among the alerts it raises at or below q.
    """
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    keep = [False] * m
    cutoff_rank = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / m:
            cutoff_rank = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= cutoff_rank:
            keep[idx] = True
    return keep


def _gammainc_upper_reg(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x), by series and continued
    fraction. Needed for a chi-square p-value without scipy."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        # series for P(a, x)
        term = 1.0 / a
        total = term
        n = a
        for _ in range(1000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    # continued fraction for Q(a, x)
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q))


def chi2_sf(x: float, df: int) -> float:
    """Survival function of the chi-square distribution."""
    if df <= 0:
        return 1.0
    if x <= 0:
        return 1.0
    return _gammainc_upper_reg(df / 2.0, x / 2.0)


def g_test(counts_a: Sequence[int], counts_b: Sequence[int], min_expected: float = 5.0) -> tuple[float, float, int]:
    """Two-sample G-test (likelihood ratio) on two categorical samples: (G, p, df).

    Cells whose expected count is below `min_expected` are pooled into one
    "other" cell first: a chi-square tail is not trustworthy over cells that
    hold one or two observations, and pooling is the standard fix.
    """
    total_a = sum(counts_a)
    total_b = sum(counts_b)
    if total_a == 0 or total_b == 0:
        return (0.0, 1.0, 0)
    n = total_a + total_b
    keep = []
    pooled_a = pooled_b = 0
    for a, b in zip(counts_a, counts_b):
        expected = (a + b) / 2.0
        if expected >= min_expected:
            keep.append((a, b))
        else:
            pooled_a += a
            pooled_b += b
    if pooled_a or pooled_b:
        keep.append((pooled_a, pooled_b))
    if len(keep) < 2:
        return (0.0, 1.0, 0)
    g = 0.0
    for a, b in keep:
        expected = (a + b) / 2.0
        for observed in (a, b):
            if observed > 0:
                g += observed * math.log(observed / expected)
    g *= 2.0
    df = len(keep) - 1
    return (g, chi2_sf(g, df), df)
