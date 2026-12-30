import math

import pytest

from ragmon import stats


def test_wilson_interval_brackets_the_estimate():
    lo, hi = stats.wilson_interval(10, 40)
    assert lo < 0.25 < hi
    assert 0.0 <= lo <= hi <= 1.0


def test_wilson_interval_is_not_degenerate_at_the_edges():
    lo, hi = stats.wilson_interval(0, 20)
    assert lo == 0.0
    assert hi > 0.1  # the naive interval would say 0 to 0
    lo, hi = stats.wilson_interval(20, 20)
    assert hi == 1.0 and lo < 0.9


def test_wilson_interval_of_nothing_is_the_whole_range():
    assert stats.wilson_interval(0, 0) == (0.0, 1.0)


def test_fisher_exact_of_a_clean_split_is_small():
    p = stats.fisher_exact(2, 40, 25, 40)
    assert p < 0.001


def test_fisher_exact_of_identical_rates_is_one():
    assert stats.fisher_exact(10, 40, 10, 40) == pytest.approx(1.0, abs=1e-9)


def test_fisher_exact_handles_all_or_nothing_margins():
    assert stats.fisher_exact(0, 10, 0, 10) == 1.0
    assert stats.fisher_exact(10, 10, 10, 10) == 1.0


def test_fisher_exact_is_symmetric():
    assert stats.fisher_exact(3, 20, 9, 20) == pytest.approx(stats.fisher_exact(9, 20, 3, 20))


def test_mcnemar_of_no_discordant_pairs_is_one():
    assert stats.mcnemar_exact(0, 0) == 1.0


def test_mcnemar_symmetric_discordance_is_one():
    assert stats.mcnemar_exact(5, 5) == pytest.approx(1.0)


def test_mcnemar_lopsided_discordance_is_small():
    assert stats.mcnemar_exact(13, 3) < 0.05
    assert stats.mcnemar_exact(1, 9) == pytest.approx(0.021484375)


def test_ks_of_the_same_sample_is_flat():
    d, p = stats.ks_two_sample([1, 2, 3, 4], [1, 2, 3, 4])
    assert d == 0.0
    assert p == 1.0


def test_ks_detects_a_shift():
    a = list(range(100))
    b = [x + 50 for x in range(100)]
    d, p = stats.ks_two_sample(a, b)
    assert d == pytest.approx(0.5, abs=0.02)
    assert p < 1e-6


def test_ks_needs_two_points_per_side():
    assert stats.ks_two_sample([1], [1, 2, 3]) == (0.0, 1.0)


def test_quantile_matches_the_linear_definition():
    values = [1, 2, 3, 4]
    assert stats.quantile(values, 0.5) == pytest.approx(2.5)
    assert stats.quantile(values, 0.0) == 1
    assert stats.quantile(values, 1.0) == 4
    assert stats.quantile([7], 0.9) == 7


def test_psi_of_the_same_distribution_is_zero():
    assert stats.psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_the_shift():
    small = stats.psi_from_proportions([0.5, 0.5], [0.55, 0.45])
    large = stats.psi_from_proportions([0.5, 0.5], [0.9, 0.1])
    assert 0 < small < large


def test_psi_is_symmetric():
    a = stats.psi_from_proportions([0.7, 0.3], [0.4, 0.6])
    b = stats.psi_from_proportions([0.4, 0.6], [0.7, 0.3])
    assert a == pytest.approx(b)


def test_jensen_shannon_bounds():
    assert stats.jensen_shannon([1, 1], [1, 1]) == pytest.approx(0.0, abs=1e-9)
    assert stats.jensen_shannon([10, 0], [0, 10]) == pytest.approx(1.0, abs=1e-6)


def test_g_test_of_identical_counts_is_null():
    g, p, df = stats.g_test([10, 10, 10], [10, 10, 10])
    assert g == 0.0 and p == 1.0 and df == 2


def test_g_test_of_a_real_difference_is_significant():
    g, p, df = stats.g_test([40, 5, 5], [5, 5, 40])
    assert p < 0.001 and df == 2


def test_g_test_pools_sparse_cells():
    # Two counts of one and a big bulk: the sparse cells must be pooled, so df
    # stays small rather than one per observation.
    g, p, df = stats.g_test([1, 1, 40, 1], [1, 1, 42, 1])
    assert df <= 2
    assert p > 0.5


def test_chi2_survival_function_matches_the_textbook_values():
    assert stats.chi2_sf(3.841, 1) == pytest.approx(0.05, abs=0.001)
    assert stats.chi2_sf(5.991, 2) == pytest.approx(0.05, abs=0.001)
    assert stats.chi2_sf(0.0, 3) == 1.0


def test_power_rises_with_the_effect_and_with_n():
    small = stats.power_two_proportions(0.6, 0.65, 100)
    big = stats.power_two_proportions(0.6, 0.85, 100)
    more_n = stats.power_two_proportions(0.6, 0.65, 1000)
    assert small < big
    assert small < more_n


def test_power_of_no_effect_is_the_false_positive_rate():
    assert stats.power_two_proportions(0.6, 0.6, 100, alpha=0.05) == pytest.approx(0.05)


def test_mde_shrinks_as_the_sample_grows():
    mde_small = stats.mde_two_proportions(0.6, 40)
    mde_large = stats.mde_two_proportions(0.6, 4000)
    assert mde_small > mde_large
    assert 0.2 < mde_small < 0.4


def test_benjamini_hochberg_keeps_the_small_ones():
    keep = stats.benjamini_hochberg([0.001, 0.01, 0.04, 0.2, 0.5], q=0.05)
    assert keep[:2] == [True, True]
    assert keep[-1] is False


def test_benjamini_hochberg_on_nothing():
    assert stats.benjamini_hochberg([]) == []


def test_rate_difference_ci_brackets_the_observed_difference():
    a = [True] * 20 + [False] * 20
    b = [True] * 10 + [False] * 30
    lo, hi = stats.rate_difference_ci(a, b, n_boot=500, seed=1)
    assert lo < -0.25 < hi
    assert hi < 0  # every resample kept the second window worse


def test_rate_difference_ci_of_equal_windows_contains_zero():
    a = [True, False] * 20
    lo, hi = stats.rate_difference_ci(a, a, n_boot=300, seed=2)
    assert lo <= 0 <= hi


def test_z_for_is_the_inverse_of_phi():
    assert stats._z_for(0.975) == pytest.approx(1.96, abs=0.01)
    assert math.isclose(stats._phi(stats._z_for(0.9)), 0.9, abs_tol=1e-6)
