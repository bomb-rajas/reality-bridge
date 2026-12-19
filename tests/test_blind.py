import numpy as np
import pytest

from reality_bridge.arena.blind import analyze, assign_labels, collect, matches, pairwise
from reality_bridge.arena.one_dof import POLICIES, policy_outcomes, run_arena

NAMES = ["minjerk", "step", "slow_ramp", "noisy_minjerk", "jitter"]
TARGETS = np.linspace(0.2, 1.8, 6)
DT = 0.01


def _identity_sim(params, ref, dt):
    return np.asarray(ref, dtype=float)


def test_labels_are_anonymous_permutation():
    m = assign_labels(NAMES, seed=0)
    assert sorted(m) == ["P0", "P1", "P2", "P3", "P4"]
    assert sorted(m.values()) == sorted(NAMES)
    assert not any(n in label for label in m for n in NAMES)


def test_label_mapping_is_seeded_and_varies_with_seed():
    assert assign_labels(NAMES, 7) == assign_labels(NAMES, 7)
    assert assign_labels(NAMES, 0) != assign_labels(NAMES, 1)


def test_unblinded_counts_equal_run_arena_counts():
    mapping = assign_labels(NAMES, seed=3)
    outcomes = collect(mapping, lambda name: policy_outcomes(_identity_sim, None, name, TARGETS, DT))
    assert set(outcomes) == set(mapping)  # collection returns labels only
    plain = run_arena(_identity_sim, None, TARGETS, DT)
    per, _ = analyze(outcomes, mapping, n_boot=20)
    for name in POLICIES:
        assert (per[name]["k"], per[name]["n"]) == plain[name]


def test_pairwise_discordant_counts():
    out = {"P0": np.array([1, 1, 0, 0], bool), "P1": np.array([1, 0, 1, 0], bool)}
    assert pairwise(out) == [("P0", "P1", 1, 1, 2)]


def test_matches_score_win_loss_draw():
    out = {"P0": np.array([1, 1, 0, 0], bool), "P1": np.array([1, 0, 1, 0], bool)}
    assert [s for _, _, s in matches(out)] == [0.5, 1.0, 0.0, 0.5]


def test_analyze_ranks_dominant_policy_first_and_reports_mcnemar():
    mapping = {"P0": "minjerk", "P1": "step"}
    outcomes = {"P0": np.ones(20, bool), "P1": np.zeros(20, bool)}
    per, pairs = analyze(outcomes, mapping, n_boot=50)
    assert per["minjerk"]["elo"][0] > per["step"]["elo"][0]
    lo, hi = per["minjerk"]["wilson"]
    assert lo < 1.0 and hi == pytest.approx(1.0)
    (a, b, a_only, b_only, p), = pairs
    assert (a, b, a_only, b_only) == ("minjerk", "step", 20, 0)
    assert p == pytest.approx(2 * 0.5**20)


def test_analyze_is_seeded():
    mapping = assign_labels(NAMES, seed=1)
    outcomes = collect(mapping, lambda name: policy_outcomes(_identity_sim, None, name, TARGETS, DT))
    assert analyze(outcomes, mapping, n_boot=20, seed=5) == analyze(outcomes, mapping, n_boot=20, seed=5)
