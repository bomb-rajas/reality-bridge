"""Bimanual mounting: rig placement, overlap fraction, grid search."""
import numpy as np
import pytest

from reality_bridge.workspace.mounting import (
    best_mount,
    box_points,
    evaluate_mount,
    grid_search,
    rig_bases,
    rig_objectives,
)
from reality_bridge.workspace.reach import PLACEHOLDER_SO101_LIKE, occupancy, tool_points

LO, HI, VOXEL = np.array([-0.35, -0.35, -0.25]), np.array([0.35, 0.35, 0.45]), 0.01
TASK = box_points(np.array([-0.1, 0.15, 0.0]), np.array([0.1, 0.35, 0.1]), (5, 5, 3))


def _reach_grid():
    pts = tool_points(PLACEHOLDER_SO101_LIKE, 150_000, seed=0)
    # Arm-base frame: the shoulder sits base_height above the table origin.
    return occupancy(pts, LO, HI, VOXEL)


def test_far_apart_arms_overlap_zero():
    grid = _reach_grid()
    left, right = rig_bases(d=1.0, psi=0.0)
    overlap, _, _ = evaluate_mount(grid, LO, HI, VOXEL, TASK, left, right)
    assert overlap == 0.0


def test_identical_arms_overlap_equals_single_arm_coverage():
    grid = _reach_grid()
    left, _ = rig_bases(d=0.3, psi=0.2)
    overlap, left_cov, right_cov = evaluate_mount(grid, LO, HI, VOXEL, TASK, left, left)
    assert overlap == left_cov == right_cov
    assert 0.0 < overlap <= 1.0


def test_best_mount_is_at_least_every_grid_entry():
    grid = _reach_grid()
    ds, psis = np.linspace(0.1, 0.5, 5), np.linspace(0.0, 0.6, 4)
    mat = grid_search(grid, LO, HI, VOXEL, TASK, ds, psis)
    d, psi, value = best_mount(mat, ds, psis)
    assert value == mat.max() >= mat.min()
    assert np.isclose(mat[np.argmin(abs(ds - d)), np.argmin(abs(psis - psi))], value)


def test_rig_objectives_match_single_mount_overlap():
    grid = _reach_grid()
    world = box_points(LO, HI, (5, 5, 5))
    ds, psis = np.array([0.1, 0.5]), np.array([0.0, np.pi / 2])
    ov, un = rig_objectives(grid, LO, HI, VOXEL, TASK, world, ds, psis)
    assert ov.shape == un.shape == (2, 2)
    assert np.all((ov >= 0) & (ov <= 1)) and np.all(un >= 0)
    left, right = rig_bases(0.1, np.pi / 2)
    assert ov[0, 1] == pytest.approx(evaluate_mount(grid, LO, HI, VOXEL, TASK, left, right)[0])
