"""Finite-difference sensitivities, Fisher information and identifiability diagnostics.

Parameters are column-scaled by sqrt(diag(F)) before the eigendecomposition, so the
spectrum is unit-free. Eigen-directions of the normalized FIM below IDENT_REL_THR * max
eigenvalue are treated as non-identifiable and excluded from the covariance; no floor is
applied, so a degenerate direction shows up as a small eigenvalue, not a large variance.
"""
import numpy as np

IDENT_REL_THR = 1e-8  # normalized-FIM eigenvalues below this fraction of the max are non-identifiable
NULL_THR = 0.1  # a parameter with a larger component (normalized coords) on a dropped direction is flagged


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


def _normalized(F):
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    Fn = F / np.outer(d, d)
    return (Fn + Fn.T) / 2, d


def fim_spectrum(F):
    """Eigenvalues (ascending) of the normalized FIM, condition number, and the smallest-eigenvalue
    direction in physical parameter units (unit norm, sign arbitrary).

    condition_number is inf when the smallest eigenvalue is not positive."""
    Fn, d = _normalized(F)
    w, V = np.linalg.eigh(Fn)
    phys = V[:, 0] / d
    phys = phys / np.linalg.norm(phys)
    cond = float(w[-1] / w[0]) if w[0] > 0 else float("inf")
    return {"eigenvalues": w, "condition_number": cond, "min_eigenvector": phys}


def _eig_split(F, rel_thr):
    # eigenpairs of the normalized FIM; keep = identifiable directions (eigenvalue > rel_thr * max)
    Fn, d = _normalized(F)
    w, V = np.linalg.eigh(Fn)
    keep = w > rel_thr * max(w[-1], 1e-300)
    return w, V, keep, d


def _identifiable_cov(F, rel_thr):
    # pseudo-inverse covariance over the identifiable directions (normalized coords)
    w, V, keep, d = _eig_split(F, rel_thr)
    cov_n = (V[:, keep] / w[keep]) @ V[:, keep].T
    return cov_n, d


def cramer_rao_std(F, rel_thr=IDENT_REL_THR, null_thr=NULL_THR):
    """Std lower bound from the identifiable subspace: sqrt(diag(cov)) in physical units.

    A parameter gets inf if it has zero sensitivity or a component above null_thr on a dropped
    (non-identifiable) direction, since then no bounded variance exists for it on its own."""
    w, V, keep, d = _eig_split(F, rel_thr)
    cov_n = (V[:, keep] / w[keep]) @ V[:, keep].T
    std = np.sqrt(np.clip(np.diag(cov_n), 0, None)) / d
    null = np.abs(V[:, ~keep]).max(axis=1) if (~keep).any() else np.zeros(len(d))
    return np.where((np.diag(F) > 0) & (null <= null_thr), std, np.inf)


def correlation_matrix(F, rel_thr=IDENT_REL_THR):
    cov_n, _ = _identifiable_cov(F, rel_thr)
    s = np.sqrt(np.clip(np.diag(cov_n), 1e-300, None))
    with np.errstate(over="ignore", invalid="ignore"):
        corr = cov_n / np.outer(s, s)
    return np.clip(np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


def rank_deficient_params(F, names, thr=0.99, null_thr=NULL_THR):
    """Names flagged as non-identifiable: zero sensitivity, |correlation| with another parameter
    above thr, or a component above null_thr (normalized coords) on a dropped eigen-direction."""
    corr = correlation_matrix(F)
    _, V, keep, _ = _eig_split(F, IDENT_REL_THR)
    null = np.abs(V[:, ~keep]).max(axis=1) if (~keep).any() else np.zeros(len(names))
    flagged = []
    for i, n in enumerate(names):
        off = np.abs(np.delete(corr[i], i))
        if np.diag(F)[i] <= 0 or np.nanmax(off) > thr or null[i] > null_thr:
            flagged.append(n)
    return flagged
