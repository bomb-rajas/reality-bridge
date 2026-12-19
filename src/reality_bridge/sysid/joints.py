"""Per-joint lumped fit on episodic logs, shared by scripts/fit_all_joints.py.

Same protocol as scripts/real_sysid.py: free-run from the commanded trajectory, lumped (Kp, Kd, frictionloss)
fitted on the fit episodes, error measured on held-out episodes. Padding is masked out of the fit and the error.
"""
from __future__ import annotations

import numpy as np

from .fit import fit
from .plant import DT, lumped, simulate
from .report import NOMINAL

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FREE = ["Kp", "Kd", "frictionloss"]
# wide on purpose: the real-data scale is unknown a priori (README 'Real data')
BOUNDS = {"Kp": (0.5, 1000.0), "Kd": (0.0, 200.0), "frictionloss": (0.0, 50.0)}


def pad(arrs):
    """Stack variable-length episodes into (T_max, n) with edge padding and a validity mask."""
    T = max(len(a) for a in arrs)
    Q = np.stack([np.pad(a, (0, T - len(a)), mode="edge") for a in arrs], axis=1)
    M = np.stack([np.arange(T) < len(a) for a in arrs], axis=1)
    return Q, M


def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def _at_bound(p, n):
    lo, hi = BOUNDS[n]
    tol = 1e-6 * (hi - lo)
    v = getattr(p, n)
    return v <= lo + tol or v >= hi - tol


def fit_joint(fit_eps, held_eps, dt=DT, nominal=NOMINAL):
    """fit_eps, held_eps: lists of (t, q_cmd, q_meas) in rad, as from adapters.load_lerobot_joint_log.

    Returns {"params": lumped PlantParams, "at_bound": names at a bound,
             "err_nominal", "err_fitted": 1-D masked held-out residuals (prediction - measured), rad}.
    """
    Qc, M = pad([c for _, c, _ in fit_eps])
    Qm, _ = pad([m for _, _, m in fit_eps])
    p = fit(lumped(nominal), Qc, Qm, FREE, BOUNDS, dt, mask=M)
    Qc_h, Mh = pad([c for _, c, _ in held_eps])
    Qm_h, _ = pad([m for _, _, m in held_eps])

    def err(params):
        return (simulate(params, Qc_h, dt)[0] - Qm_h)[Mh]

    return {"params": p, "at_bound": [n for n in FREE if _at_bound(p, n)],
            "err_nominal": err(nominal), "err_fitted": err(p)}
