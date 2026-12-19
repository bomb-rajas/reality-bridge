"""Hand-eye AX = XB (Park-Martin) on synthetic pairs with pose noise."""
import numpy as np

from reality_bridge.workspace.handeye import pose_error, solve_park_martin, synthetic_pairs


def test_zero_noise_recovers_x():
    As, Bs, X = synthetic_pairs(n=10, seed=0)
    X_est = solve_park_martin(As, Bs)
    rot_deg, trans_mm = pose_error(X_est, X)
    assert rot_deg < 1e-6 and trans_mm < 1e-6


def test_result_is_rigid_transform():
    As, Bs, _ = synthetic_pairs(n=10, seed=1, rot_noise_deg=1.0, trans_noise_mm=1.0)
    X_est = solve_park_martin(As, Bs)
    R = X_est[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0.999


def test_error_grows_with_noise_on_seed_mean():
    def mean_err(level):
        errs = [pose_error(solve_park_martin(*synthetic_pairs(20, s, level, level)[:2]),
                           synthetic_pairs(20, s)[2])[0] for s in range(30)]
        return float(np.mean(errs))

    assert mean_err(0.0) < mean_err(1.0) < mean_err(3.0)
