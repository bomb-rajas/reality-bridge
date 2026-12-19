"""Evaluation metrics for policy arenas: Wilson CI, Elo/Bradley-Terry, rank agreement, exact McNemar."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom, pearsonr, spearmanr

ELO_SCALE = 400.0 / math.log(10.0)


def wilson_ci(k, n, z=1.96):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("wilson_ci needs n > 0 and 0 <= k <= n; got k=%r, n=%r" % (k, n))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)  # clip: float rounding gave -0.000 at k=0


def _bt_fit(names, idx, matches):
    # Bradley-Terry logistic NLL with a small ridge 1e-3*sum(theta^2) (gradient 2e-3*theta):
    # it fixes the scale (theta is re-centred to mean 0) and keeps undefeated or perfect records finite.
    # The ridge shrinks ratings slightly toward 1500. The 1e-12 terms guard log(0).
    a = np.array([idx[m[0]] for m in matches])
    b = np.array([idx[m[1]] for m in matches])
    s = np.array([m[2] for m in matches], dtype=float)

    def nll(theta):
        d = theta[a] - theta[b]
        p = 1 / (1 + np.exp(-d))
        f = -np.sum(s * np.log(p + 1e-12) + (1 - s) * np.log(1 - p + 1e-12)) + 1e-3 * np.sum(theta**2)
        g = np.zeros_like(theta)
        np.add.at(g, a, -(s - p))
        np.add.at(g, b, (s - p))
        return f, g + 2e-3 * theta

    theta = minimize(nll, np.zeros(len(names)), jac=True, method="L-BFGS-B").x
    return theta - theta.mean()


def elo_ratings(matches, n_boot=200, seed=0):
    """Bradley-Terry fit on (player_a, player_b, score_a in [0,1]) tuples.

    Returns {name: (elo, ci_lo, ci_hi)}; the CI is a percentile bootstrap over matches.
    Draws are score 0.5. The ridge in _bt_fit applies (see there).
    """
    names = sorted({m[0] for m in matches} | {m[1] for m in matches})
    idx = {n: i for i, n in enumerate(names)}
    point = ELO_SCALE * _bt_fit(names, idx, matches) + 1500.0
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(names)))
    for k in range(n_boot):
        pick = rng.integers(0, len(matches), len(matches))
        boots[k] = ELO_SCALE * _bt_fit(names, idx, [matches[i] for i in pick]) + 1500.0
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {n: (float(point[i]), float(lo[i]), float(hi[i])) for i, n in enumerate(names)}


def spearman(x, y):
    return float(spearmanr(x, y)[0])


def pearson(x, y):
    return float(pearsonr(x, y)[0])


def bootstrap_success_ci(outcomes, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for a success rate from per-target booleans.

    Returns (rate, lo, hi). With every outcome equal the interval has zero width, so use wilson_ci
    alongside it for small or saturated samples.
    """
    x = np.asarray(outcomes, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("bootstrap_success_ci needs at least one outcome")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, (n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def mmrv(sim_scores, real_scores):
    """Mean maximum rank violation (SIMPLER-style).

    For policy i: max over j of |real_i - real_j| for pairs whose sim ordering disagrees with the
    real ordering. A sim tie (ds == 0) with a real difference counts as a violation (ds*dr <= 0), so a
    tie that the real ordering breaks is penalised. This follows the convention requested for this
    repo; it was not checked against SIMPLER's source (no network access). Returns the mean over policies.
    """
    s = np.asarray(sim_scores, dtype=float)
    r = np.asarray(real_scores, dtype=float)
    ds = s[:, None] - s[None, :]
    dr = r[:, None] - r[None, :]
    viol = np.where(ds * dr <= 0, np.abs(dr), 0.0)
    return float(viol.max(axis=1).mean())


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))
