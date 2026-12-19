"""Bimanual mounting search: symmetric rig (separation d, toe-in yaw psi), task-box overlap on a reach grid.

Arms are identical; the reach occupancy grid is built once in the arm-base frame and every
candidate mount reuses it. Overlap = |reach_L & reach_R & task| / |task|, on task sample points.
"""
import numpy as np

from reality_bridge.workspace.reach import lookup


def yaw_matrix(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rig_bases(d, psi):
    """Left base at (-d/2, 0, 0), yaw +psi; right base at (+d/2, 0, 0), yaw pi - psi.

    psi is the yaw measured from the base-to-base line: psi = 0 means the arms face each other,
    psi = pi/2 means both face the task box (+y).
    """
    left = (yaw_matrix(psi), np.array([-d / 2, 0.0, 0.0]))
    right = (yaw_matrix(np.pi - psi), np.array([d / 2, 0.0, 0.0]))
    return left, right


def box_points(lo, hi, shape):
    """Regular grid of points (prod(shape), 3) filling the box [lo, hi] including its faces."""
    axes = [np.linspace(lo[i], hi[i], shape[i]) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def reachable_mask(grid, lo, hi, voxel, base, points):
    """Points (world frame) reachable by an arm with base (R, t): local = R^T (p - t)."""
    R, t = base
    local = (points - t) @ R
    return lookup(grid, lo, hi, voxel, local)


def evaluate_mount(grid, lo, hi, voxel, task, left, right):
    """Return (overlap, left_coverage, right_coverage) as fractions of the task points."""
    l = reachable_mask(grid, lo, hi, voxel, left, task)
    r = reachable_mask(grid, lo, hi, voxel, right, task)
    return float((l & r).mean()), float(l.mean()), float(r.mean())


def grid_search(grid, lo, hi, voxel, task, ds, psis):
    """Overlap matrix (len(ds), len(psis)) of the symmetric rig over separation and toe-in yaw."""
    out = np.zeros((len(ds), len(psis)))
    for i, d in enumerate(ds):
        for j, psi in enumerate(psis):
            left, right = rig_bases(d, psi)
            out[i, j] = evaluate_mount(grid, lo, hi, voxel, task, left, right)[0]
    return out


def rig_objectives(grid, lo, hi, voxel, task, world, ds, psis):
    """(overlap, union) matrices over the (separation, yaw) grid.

    overlap: fraction of task points reached by both arms. union: reach volume of the rig, the fraction
    of world points reached by either arm times the volume of the box [lo, hi] (m^3).
    """
    box = float(np.prod(np.asarray(hi, float) - np.asarray(lo, float)))
    overlap = np.zeros((len(ds), len(psis)))
    union = np.zeros_like(overlap)
    for i, d in enumerate(ds):
        for j, psi in enumerate(psis):
            left, right = rig_bases(d, psi)
            l_task = reachable_mask(grid, lo, hi, voxel, left, task)
            r_task = reachable_mask(grid, lo, hi, voxel, right, task)
            overlap[i, j] = (l_task & r_task).mean()
            l_w = reachable_mask(grid, lo, hi, voxel, left, world)
            r_w = reachable_mask(grid, lo, hi, voxel, right, world)
            union[i, j] = (l_w | r_w).mean() * box
    return overlap, union


def best_mount(matrix, ds, psis):
    """(d, psi, overlap) at the grid argmax."""
    i, j = np.unravel_index(np.argmax(matrix), matrix.shape)
    return float(ds[i]), float(psis[j]), float(matrix[i, j])
