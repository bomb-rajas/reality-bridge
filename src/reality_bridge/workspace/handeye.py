"""Hand-eye calibration AX = XB, solved with the Park-Martin method (not Tsai-Lenz).

Rotation: alpha_i = log R_A_i, beta_i = log R_B_i satisfy alpha_i = R_X beta_i; R_X is the
orthogonal Procrustes (Kabsch) fit of alpha to beta. Translation: least squares on
(R_A_i - I) t_X = R_X t_B_i - t_A_i.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def solve_park_martin(As, Bs):
    """Return X (4, 4) with A_i X ~= X B_i, from stacks As, Bs of shape (N, 4, 4)."""
    As, Bs = np.asarray(As, float), np.asarray(Bs, float)
    alpha = Rotation.from_matrix(As[:, :3, :3]).as_rotvec()
    beta = Rotation.from_matrix(Bs[:, :3, :3]).as_rotvec()
    H = beta.T @ alpha  # maximises sum_i tr(R beta_i alpha_i^T)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)])
    Rx = Vt.T @ D @ U.T
    I3 = np.eye(3)
    M = np.concatenate([As[i, :3, :3] - I3 for i in range(len(As))])
    rhs = np.concatenate([Rx @ Bs[i, :3, 3] - As[i, :3, 3] for i in range(len(As))])
    tx, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = Rx, tx
    return X


def _random_motions(rng, n):
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = rng.uniform(0.3, 1.5, size=(n, 1))
    rots = Rotation.from_rotvec(axes * angles)
    trans = rng.uniform(-0.2, 0.2, size=(n, 3))
    return rots, trans


def _to_mat(rot, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = rot.as_matrix(), t
    return M


def synthetic_pairs(n, seed, rot_noise_deg=0.0, trans_noise_mm=0.0):
    """(As, Bs, X_true): B_i = X^-1 A_i X exactly, then each pose gets Gaussian noise.

    Noise: right-multiplied rotation with std rot_noise_deg (deg) and translation with std
    trans_noise_mm (mm) on every A_i and B_i. Clean draws come first so X_true is seed-only.
    """
    rng = np.random.default_rng(seed)
    X_rot = Rotation.random(random_state=rng)
    X = _to_mat(X_rot, rng.uniform(-0.1, 0.1, size=3))
    rots, trans = _random_motions(rng, n)
    As = np.stack([_to_mat(rots[i], trans[i]) for i in range(n)])
    Xi = np.linalg.inv(X)
    Bs = np.stack([Xi @ A @ X for A in As])
    if rot_noise_deg or trans_noise_mm:
        As = _perturb(As, rng, rot_noise_deg, trans_noise_mm)
        Bs = _perturb(Bs, rng, rot_noise_deg, trans_noise_mm)
    return As, Bs, X


def _perturb(Ms, rng, rot_deg, trans_mm):
    out = []
    for M in Ms:
        dr = Rotation.from_rotvec(rng.normal(0.0, np.deg2rad(rot_deg), size=3))
        dt = rng.normal(0.0, trans_mm / 1000.0, size=3)
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = dr.as_matrix(), dt
        out.append(M @ P)
    return np.stack(out)


def pose_error(X_est, X_true):
    """(rotation error in deg, translation error in mm)."""
    dR = Rotation.from_matrix(X_est[:3, :3].T @ X_true[:3, :3]).magnitude()
    dt = np.linalg.norm(X_est[:3, 3] - X_true[:3, 3]) * 1000.0
    return float(np.rad2deg(dR)), float(dt)
