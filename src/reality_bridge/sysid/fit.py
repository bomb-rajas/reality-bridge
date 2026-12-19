"""Local bounded least-squares identification of PlantParams."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import least_squares

from .plant import DT, PlantParams, simulate


def with_values(params: PlantParams, names, values) -> PlantParams:
    return dataclasses.replace(params, **{n: float(v) for n, v in zip(names, values)})


def fit(nominal_params: PlantParams, q_ref, q_meas, free, bounds, dt: float = DT, mask=None) -> PlantParams:
    """Identify `free` parameters by minimizing q_sim - q_meas (trf, bounded).

    `mask` (bool, same shape as q_meas) selects the residuals that count; use it for
    zero-padded multi-episode batches so padding does not enter the fit."""
    x0 = np.array([getattr(nominal_params, n) for n in free], dtype=float)
    lo = [bounds[n][0] for n in free]
    hi = [bounds[n][1] for n in free]

    def resid(x):
        q, _ = simulate(with_values(nominal_params, free, x), q_ref, dt)
        r = q - q_meas
        return (r if mask is None else r[mask]).ravel()

    res = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac")
    return with_values(nominal_params, free, res.x)
