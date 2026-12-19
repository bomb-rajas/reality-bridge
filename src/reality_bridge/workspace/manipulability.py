"""Yoshikawa manipulability w = sqrt(det(J J^T)) of the tool-tip position, Jacobian by central differences."""
import numpy as np

from reality_bridge.workspace.reach import fk_chain


def jacobian_fd(spec, q, eps=1e-6):
    """(3, len(q)) central-difference Jacobian of the tool tip w.r.t. q (column 0 is pan, then pitch)."""
    q = np.asarray(q, dtype=float)
    cols = []
    for i in range(q.size):
        dq = np.zeros_like(q)
        dq[i] = eps
        tip_up = fk_chain(spec, (q + dq)[None])[0, -1]
        tip_dn = fk_chain(spec, (q - dq)[None])[0, -1]
        cols.append((tip_up - tip_dn) / (2 * eps))
    return np.stack(cols, axis=1)


def manipulability(J):
    """sqrt(det(J J^T)); the determinant is clipped at 0 first, since FD noise can push it slightly negative."""
    J = np.asarray(J, dtype=float)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
