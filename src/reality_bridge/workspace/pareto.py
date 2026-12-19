"""Pareto ranks (non-dominated sorting) for maximized objectives."""
import numpy as np


def non_dominated_ranks(objs):
    """Rank per point: 0 for the Pareto front, 1 for the front once rank 0 is removed, and so on.

    Every column is maximized. Equal points do not dominate each other, so duplicates share a rank.
    """
    objs = np.asarray(objs, dtype=float)
    ranks = np.full(len(objs), -1)
    remaining = np.arange(len(objs))
    r = 0
    while remaining.size:
        sub = objs[remaining]
        # dom[i, j]: point j dominates point i (>= in every objective, > in at least one)
        dom = np.all(sub[None, :, :] >= sub[:, None, :], axis=2) & np.any(sub[None, :, :] > sub[:, None, :], axis=2)
        front = ~dom.any(axis=1)
        ranks[remaining[front]] = r
        remaining = remaining[~front]
        r += 1
    return ranks
