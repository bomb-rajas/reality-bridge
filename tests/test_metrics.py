import numpy as np
import pytest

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
