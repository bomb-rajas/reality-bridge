import numpy as np

from reality_bridge.sysid.excitation import multisine
from reality_bridge.sysid.fit import fit, fit_de, fit_multistart, sse
from reality_bridge.sysid.plant import PlantParams, lumped, simulate
from reality_bridge.sysid.uncertainty import episode_bootstrap, percentile_ci, same_basin

DT = 0.002
TRUTH = lumped(PlantParams(armature=0.08, damping=0.35, frictionloss=0.6, Kp=40.0, Kd=4.0))
NOMINAL = lumped(PlantParams(armature=0.0, damping=0.1, frictionloss=0.2, Kp=30.0, Kd=4.0))
FREE = ["Kp", "Kd", "frictionloss"]
BOUNDS = {"Kp": (5.0, 100.0), "Kd": (0.0, 20.0), "frictionloss": (0.0, 2.0)}


def _data(T=2.0, seed=0, cols=1):
    qr = multisine(T, DT, [0.4, 0.9, 1.6, 2.4], seed=seed, amp=0.5)
    Qc = np.stack([qr] * cols, axis=1)
    Qm = np.stack([simulate(TRUTH, qr, DT)[0]] * cols, axis=1)
    return Qc, Qm, np.ones_like(Qc, dtype=bool)


def test_de_recovers_noise_free_lumped_params_within_bounds():
    Qc, Qm, M = _data(cols=2)
    p, cost = fit_de(NOMINAL, Qc, Qm, FREE, BOUNDS, DT, M, seed=0, maxiter=40, popsize=10)
    for n in FREE:
        lo, hi = BOUNDS[n]
        assert lo <= getattr(p, n) <= hi
        assert abs(getattr(p, n) - getattr(TRUTH, n)) / getattr(TRUTH, n) < 0.05, n
    assert cost < 1e-3


def test_de_is_deterministic_for_fixed_seed():
    Qc, Qm, M = _data(cols=2)
    a, _ = fit_de(NOMINAL, Qc, Qm, FREE, BOUNDS, DT, M, seed=3, maxiter=10, popsize=6)
    b, _ = fit_de(NOMINAL, Qc, Qm, FREE, BOUNDS, DT, M, seed=3, maxiter=10, popsize=6)
    assert [getattr(a, n) for n in FREE] == [getattr(b, n) for n in FREE]


def test_vectorized_cost_matches_sse_for_each_candidate():
    # the DE objective is batched over candidates; it must equal the scalar sse for each candidate
    from reality_bridge.sysid.fit import _batch_cost

    Qc, Qm, M = _data(cols=2)
    X = np.array([[37.0, 20.0], [4.0, 1.0], [0.5, 0.2]])  # (p, S) with S=2 candidates
    got = _batch_cost(NOMINAL, FREE, Qc, Qm, M, DT)(X)
    for s in range(2):
        cand = dict(zip(FREE, X[:, s]))
        from dataclasses import replace
        ref = sse(replace(NOMINAL, **cand), Qc, Qm, FREE, DT, M)
        assert np.isclose(got[s], ref, rtol=1e-10)


def test_multistart_returns_lowest_cost_start():
    Qc, Qm, M = _data(cols=2)
    best, runs = fit_multistart(NOMINAL, Qc, Qm, FREE, BOUNDS, DT, M, n_starts=3, seed=1)
    costs = [c for _, c in runs]
    assert len(runs) == 3
    assert np.isclose(sse(best, Qc, Qm, FREE, DT, M), min(costs), rtol=1e-6)


def test_episode_bootstrap_resamples_columns_and_is_deterministic():
    Qc, Qm, M = _data(cols=5)
    seen = []

    def refit(qc, qm, m):
        seen.append(qc.shape[1])
        return np.array([qc.mean(), m.sum()], dtype=float)

    a = episode_bootstrap(refit, Qc, Qm, M, B=7, seed=2)
    assert a.shape == (7, 2) and seen == [5] * 7
    b = episode_bootstrap(refit, Qc, Qm, M, B=7, seed=2)
    assert np.array_equal(a, b)


def test_percentile_ci_brackets_known_normal_sample():
    rng = np.random.default_rng(0)
    lo, hi = percentile_ci(rng.normal(0.0, 1.0, size=(20000, 1)))
    assert -2.0 < lo[0] < -1.8 and 1.8 < hi[0] < 2.0


def test_same_basin_uses_bound_width_tolerance():
    w = np.array([100.0, 20.0])
    assert same_basin([50.5, 10.1], [50.0, 10.0], w, tol=0.02)
    assert not same_basin([53.0, 10.0], [50.0, 10.0], w, tol=0.02)


def test_unstable_parameters_give_finite_cost_not_nan():
    # explicit Euler diverges when Kd*dt is large (svla dt=1/30 s, Kd bound 200); the cost must stay finite
    qr = multisine(2.0, 1 / 30, [0.4, 0.9], seed=0, amp=0.5)
    unstable = PlantParams(Kp=900.0, Kd=190.0, frictionloss=1.0)
    c = sse(unstable, qr, qr, FREE, 1 / 30)
    assert np.isfinite(c)
    assert c > sse(PlantParams(Kp=30.0, Kd=4.0), qr, qr, FREE, 1 / 30)
