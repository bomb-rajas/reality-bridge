import numpy as np
import pytest
from scipy.stats import binomtest

from reality_bridge.arena.metrics import elo_ratings, mcnemar_exact, mmrv, spearman, wilson_ci


def test_wilson_50_of_100():
    lo, hi = wilson_ci(50, 100)
    assert round(lo, 3) == 0.404 and round(hi, 3) == 0.596


def test_mmrv_identical_ranking_is_zero():
    assert mmrv([0.1, 0.5, 0.9], [0.2, 0.6, 0.8]) == 0.0


def test_mmrv_swapped_pair_positive():
    assert mmrv([1.0, 2.0], [0.7, 0.3]) == pytest.approx(0.4)


def test_spearman_perfect_and_reversed():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(5, 5) == pytest.approx(1.0)
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)


def test_elo_winner_ranks_first():
    matches = [("A", "B", 1.0)] * 8 + [("B", "A", 1.0)] * 2 + [("B", "C", 1.0)] * 7 + [("C", "B", 1.0)] * 3
    matches += [("A", "C", 1.0)] * 9 + [("C", "A", 1.0)] * 1
    res = elo_ratings(matches, n_boot=50, seed=0)
    ranked = sorted(res, key=lambda k: -res[k][0])
    assert ranked == ["A", "B", "C"]
    lo, hi = res["A"][1], res["A"][2]
    assert lo <= res["A"][0] <= hi


def test_elo_deterministic_with_seed():
    matches = [("A", "B", 1.0), ("B", "A", 1.0), ("A", "B", 0.5)]
    assert elo_ratings(matches, n_boot=20, seed=3) == elo_ratings(matches, n_boot=20, seed=3)


@pytest.mark.parametrize("k,n", [(-1, 10), (11, 10), (0, 0), (1, 0)])
def test_wilson_rejects_invalid_counts(k, n):
    with pytest.raises(ValueError):
        wilson_ci(k, n)


def test_mmrv_sim_tie_with_real_difference_is_violation():
    # sim tie (ds == 0) while real differs: counted as a violation, per the docstring convention
    assert mmrv([1.0, 1.0], [0.2, 0.5]) == pytest.approx(0.3)


def test_mmrv_real_tie_is_not_violation():
    assert mmrv([1.0, 2.0], [0.5, 0.5]) == 0.0


def test_mcnemar_exact_matches_scipy_binomtest():
    assert mcnemar_exact(7, 2) == pytest.approx(binomtest(2, 9).pvalue, rel=1e-12)


def test_elo_draws_only_symmetric_ratings_equal():
    matches = [("A", "B", 0.5)] * 5 + [("B", "A", 0.5)] * 5
    res = elo_ratings(matches, n_boot=20, seed=0)
    assert abs(res["A"][0] - res["B"][0]) < 1.0


def test_elo_wins_with_draws_ranks_first():
    matches = [("A", "B", 1.0)] * 6 + [("A", "B", 0.5)] * 4 + [("B", "A", 1.0)] * 1
    res = elo_ratings(matches, n_boot=20, seed=0)
    assert res["A"][0] > res["B"][0]


def test_pearson_perfect_and_reversed():
    from reality_bridge.arena.metrics import pearson

    assert pearson([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_pearson_known_value():
    from reality_bridge.arena.metrics import pearson

    # x=[1,2,3,4], y=[1,3,2,4]: cov=1.0, var_x=5, var_y=5 -> r=0.8
    assert pearson([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_bootstrap_success_ci_contains_rate_and_is_seeded():
    from reality_bridge.arena.metrics import bootstrap_success_ci

    out = np.array([1] * 27 + [0] * 13, dtype=bool)
    rate, lo, hi = bootstrap_success_ci(out, n_boot=500, seed=3)
    assert rate == pytest.approx(0.675)
    assert lo <= rate <= hi
    assert bootstrap_success_ci(out, n_boot=500, seed=3) == (rate, lo, hi)


def test_bootstrap_success_ci_all_success_is_degenerate():
    from reality_bridge.arena.metrics import bootstrap_success_ci

    assert bootstrap_success_ci([True] * 40, n_boot=100) == (1.0, 1.0, 1.0)


def test_wilson_zero_successes_has_nonnegative_lower_bound():
    from reality_bridge.arena.metrics import wilson_ci

    lo, hi = wilson_ci(0, 40)
    assert lo == 0.0 and 0 < hi < 0.1
