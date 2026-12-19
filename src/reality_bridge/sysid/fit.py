"""Identification of PlantParams: local bounded least-squares, global differential evolution, multi-start."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .plant import DT, PlantParams, simulate


def with_values(params: PlantParams, names, values) -> PlantParams:
    return dataclasses.replace(params, **{n: float(v) for n, v in zip(names, values)})


def _masked_resid(q, q_meas, mask):
    # shortcut: diverged (explicit Euler, large Kd*dt) trajectories are capped at +-1e3 rad so the cost stays finite, cap upgrade: use an implicit integrator
    r = np.clip(np.nan_to_num(q - q_meas, nan=1e3), -1e3, 1e3)
    return r if mask is None else np.where(mask, r, 0.0)


def sse(params, q_ref, q_meas, free, dt: float = DT, mask=None) -> float:
    """Sum of squared (masked) residuals of one parameter set. `free` is unused; kept for call symmetry."""
    q, _ = simulate(params, q_ref, dt)
    r = _masked_resid(q, q_meas, mask)
    return float(np.sum(r * r))


def fit(nominal_params: PlantParams, q_ref, q_meas, free, bounds, dt: float = DT, mask=None) -> PlantParams:
    """Identify `free` parameters by minimizing q_sim - q_meas (trf, bounded). Local: starts at `nominal_params`.

    `mask` (bool, same shape as q_meas) selects the residuals that count; use it for
    zero-padded multi-episode batches so padding does not enter the fit."""
    x0 = np.array([getattr(nominal_params, n) for n in free], dtype=float)
    lo = [bounds[n][0] for n in free]
    hi = [bounds[n][1] for n in free]

    def resid(x):
        q, _ = simulate(with_values(nominal_params, free, x), q_ref, dt)
        return _masked_resid(q, q_meas, mask).ravel()

    res = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac")
    return with_values(nominal_params, free, res.x)


def _batch_cost(nominal, free, Qc, Qm, M, dt):
    """Objective for scipy's vectorized DE: X has shape (p, S); returns the S summed squared residuals.

    Each candidate is simulated on every column (episode) at once: column j = s*C + c."""
    C = Qc.shape[1]

    def cost(X):
        S = X.shape[1]
        P = np.repeat(X, C, axis=1)
        params = dataclasses.replace(nominal, **{n: P[i] for i, n in enumerate(free)})
        q, _ = simulate(params, np.tile(Qc, (1, S)), dt)
        r = _masked_resid(q, np.tile(Qm, (1, S)), np.tile(M, (1, S)))
        return np.sum(r * r, axis=0).reshape(S, C).sum(axis=1)

    return cost


def fit_de(nominal_params, q_ref, q_meas, free, bounds, dt: float = DT, mask=None, seed: int = 0,
           maxiter: int = 100, popsize: int = 15):
    """Global search: scipy differential evolution over the same box as `fit`, no polish.

    Returns (params, sse). Candidates are evaluated in one vectorized simulate per generation.
    Pass the result as `nominal_params` to `fit` for a local polish."""
    lo = [bounds[n][0] for n in free]
    hi = [bounds[n][1] for n in free]
    M = np.ones_like(q_meas, dtype=bool) if mask is None else mask
    cost = _batch_cost(nominal_params, free, q_ref, q_meas, M, dt)
    res = differential_evolution(cost, list(zip(lo, hi)), seed=seed, maxiter=maxiter, popsize=popsize,
                                 vectorized=True, updating="deferred", polish=False, tol=1e-12)
    return with_values(nominal_params, free, res.x), float(res.fun)


def fit_multistart(nominal_params, q_ref, q_meas, free, bounds, dt: float = DT, mask=None,
                   n_starts: int = 8, seed: int = 0):
    """Local fits from n_starts uniform random points in the bounded box.

    Returns (best_params, [(params, sse), ...]) with one entry per start, in draw order."""
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_starts):
        x = [rng.uniform(*bounds[n]) for n in free]
        p = fit(with_values(nominal_params, free, x), q_ref, q_meas, free, bounds, dt, mask)
        runs.append((p, sse(p, q_ref, q_meas, free, dt, mask)))
    best = min(runs, key=lambda r: r[1])[0]
    return best, runs
