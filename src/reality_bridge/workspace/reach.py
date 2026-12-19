"""Serial-arm reachable workspace: planar/3D forward kinematics, joint sampling, voxel occupancy.

Geometry in PLACEHOLDER_SO101_LIKE is NOT measured SO-101 data: round placeholder numbers
chosen only to give a plausible tabletop-scale arm. Replace with real dimensions before any claim.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmSpec:
    link_lengths: tuple  # m, one per pitch link (shoulder->elbow, elbow->wrist, wrist->tool)
    joint_limits: tuple  # rad, (lo, hi) per pitch joint
    pan_limits: tuple  # rad, base yaw
    base_height: float  # m, shoulder height above the arm base origin


# PLACEHOLDER geometry and limits (not SO-101 measurements).
PLACEHOLDER_SO101_LIKE = ArmSpec(
    link_lengths=(0.10, 0.10, 0.10),
    joint_limits=((-1.5, 1.5), (-2.0, 2.0), (-1.5, 1.5)),
    pan_limits=(-math.pi / 2, math.pi / 2),
    base_height=0.10,
)


def planar_chain(link_lengths, pitch):
    """Joint origins (N, n+1, 2) of a pitch chain in the (r, z) plane; index 0 is the shoulder at the origin."""
    pitch = np.asarray(pitch, dtype=float)
    phi = np.cumsum(pitch, axis=1)
    L = np.asarray(link_lengths, dtype=float)
    r = np.concatenate([np.zeros((len(pitch), 1)), np.cumsum(L * np.sin(phi), axis=1)], axis=1)
    z = np.concatenate([np.zeros((len(pitch), 1)), np.cumsum(L * np.cos(phi), axis=1)], axis=1)
    return np.stack([r, z], axis=-1)


def fk_chain(spec, q):
    """Joint origins (N, n+1, 3) in the arm base frame. q (N, 1+n): column 0 is pan, the rest pitch."""
    q = np.asarray(q, dtype=float)
    rz = planar_chain(spec.link_lengths, q[:, 1:])
    c, s = np.cos(q[:, :1]), np.sin(q[:, :1])
    x = rz[..., 0] * c
    y = rz[..., 0] * s
    z = rz[..., 1] + spec.base_height
    return np.stack([x, y, z], axis=-1)


def sample_joints(spec, n, seed):
    """Uniform joint samples (n, 1+n_links) within pan and pitch limits, seeded."""
    rng = np.random.default_rng(seed)
    lims = np.array([spec.pan_limits, *spec.joint_limits], dtype=float)
    return rng.uniform(lims[:, 0], lims[:, 1], size=(n, len(lims)))


def tool_points(spec, n, seed):
    """Tool-tip positions (n, 3) in the arm base frame from n seeded joint samples."""
    return fk_chain(spec, sample_joints(spec, n, seed))[:, -1]


def occupancy(points, lo, hi, voxel):
    """Boolean voxel grid over the box [lo, hi); points outside the box are dropped."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    shape = np.ceil((hi - lo) / voxel).astype(int)
    idx = np.floor((np.asarray(points, float) - lo) / voxel).astype(int)
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    grid = np.zeros(tuple(shape), dtype=bool)
    grid[tuple(idx[ok].T)] = True
    return grid


def lookup(grid, lo, hi, voxel, points):
    """True where a point falls in an occupied voxel; points outside the box are False."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    idx = np.floor((np.asarray(points, float) - lo) / voxel).astype(int)
    ok = np.all((idx >= 0) & (idx < np.asarray(grid.shape)), axis=1)
    out = np.zeros(len(idx), dtype=bool)
    out[ok] = grid[tuple(idx[ok].T)]
    return out
