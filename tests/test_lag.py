import numpy as np

from reality_bridge.sysid.lag import estimate_lag


def test_estimate_lag_recovers_known_shift():
    rng = np.random.default_rng(0)
    eps = []
    for _ in range(3):
        qc = np.cumsum(rng.normal(size=300))
        qm = np.concatenate([np.full(4, qc[0]), qc[:-4]])  # measured = commanded delayed by 4 frames
        eps.append((qc, qm))
    lag, curve = estimate_lag(eps, max_lag=10)
    assert lag == 4
    assert curve[4] == min(curve.values())
