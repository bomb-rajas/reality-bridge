"""Finite-difference sensitivities, Fisher information and identifiability diagnostics."""
import numpy as np


def sensitivity_jacobian(predict, theta, rel_step=1e-5):
    """Central-difference d(predict)/d(theta). predict: theta -> 1-D array. Returns (n_obs, n_params)."""
    theta = np.asarray(theta, dtype=float)
    cols = []
    for i in range(theta.size):
        h = rel_step * max(1.0, abs(theta[i]))
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        cols.append((predict(up) - predict(dn)).ravel() / (2 * h))
    return np.stack(cols, axis=1)


def fisher_information(J, sigma):
    """FIM for i.i.d. Gaussian noise with std sigma: J^T J / sigma^2."""
    return J.T @ J / sigma**2


def _scaled_cov(F, rel_floor=1e-12):
    # column-scale the FIM so badly scaled parameters do not mask near-singularity;
    # eigenvalues below rel_floor * max are floored, so a degenerate direction gives a large finite variance
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    Fn = F / np.outer(d, d)
    w, V = np.linalg.eigh((Fn + Fn.T) / 2)
    w = np.maximum(w, rel_floor * max(w.max(), 1e-300))
    cov_n = (V / w) @ V.T
    return cov_n, d


def cramer_rao_std(F):
    """Lower bound on parameter std: sqrt(diag(F^-1))."""
    cov_n, d = _scaled_cov(F)
    return np.sqrt(np.clip(np.diag(cov_n), 0, None)) / d


def correlation_matrix(F):
    cov_n, _ = _scaled_cov(F)
    s = np.sqrt(np.clip(np.diag(cov_n), 1e-300, None))
    with np.errstate(over="ignore", invalid="ignore"):
        corr = cov_n / np.outer(s, s)
    return np.clip(np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


def rank_deficient_params(F, names, thr=0.99):
    """Names whose absolute correlation with another parameter exceeds thr, or with zero sensitivity."""
    corr = correlation_matrix(F)
    flagged = []
    for i, n in enumerate(names):
        off = np.abs(np.delete(corr[i], i))
        if np.diag(F)[i] <= 0 or np.nanmax(off) > thr:
            flagged.append(n)
    return flagged
