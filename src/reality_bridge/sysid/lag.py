"""Data-driven command-to-measurement lag, in samples, for logged (commanded, measured) episodes."""
import numpy as np


def estimate_lag(episodes, max_lag: int = 15):
    """Integer lag L minimizing the pooled MSE of q_meas[t] against q_cmd[t - L].

    episodes: iterable of (q_cmd, q_meas) 1-D arrays. Returns (best_lag, {lag: mse}).
    Unit-free in the sense that it uses samples; multiply by the sample period for seconds."""
    curve = {}
    for L in range(max_lag + 1):
        se, n = 0.0, 0
        for qc, qm in episodes:
            d = np.asarray(qm[L:], dtype=float) - np.asarray(qc[: len(qc) - L], dtype=float)
            se += float(np.sum(d * d))
            n += d.size
        curve[L] = se / n
    return min(curve, key=curve.get), curve
