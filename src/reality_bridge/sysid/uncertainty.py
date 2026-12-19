"""Episode-level bootstrap CIs on identified parameters and a basin-agreement test."""
from __future__ import annotations

import numpy as np


def episode_bootstrap(refit, Q_cmd, Q_meas, M, B: int = 200, seed: int = 0):
    """Resample episodes (columns of the padded batch) with replacement and refit each resample.

    refit(Qc, Qm, mask) -> 1-D array of identified values. Returns an array of shape (B, n_params)."""
    rng = np.random.default_rng(seed)
    n = Q_cmd.shape[1]
    out = None
    for b in range(B):
        idx = rng.integers(0, n, n)
        v = np.asarray(refit(Q_cmd[:, idx], Q_meas[:, idx], M[:, idx]), dtype=float)
        if out is None:
            out = np.empty((B, v.size))
        out[b] = v
    return out


def percentile_ci(samples, level: float = 0.95):
    """Percentile interval per column. Returns (lo, hi), each of shape (n_params,)."""
    a = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(np.asarray(samples, dtype=float), [a, 100.0 - a], axis=0)
    return lo, hi


def same_basin(theta, ref, widths, tol: float = 0.02) -> bool:
    """True if every parameter is within tol * width of the reference (width = bound range)."""
    d = np.abs(np.asarray(theta, dtype=float) - np.asarray(ref, dtype=float)) / np.asarray(widths, dtype=float)
    return bool(np.max(d) <= tol)
