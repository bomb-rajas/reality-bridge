"""Reach: planar/3D forward kinematics, sampling, voxel occupancy."""
import math

import numpy as np
import pytest

from reality_bridge.workspace.reach import (
    PLACEHOLDER_SO101_LIKE,
    fk_chain,
    lookup,
    occupancy,
    planar_chain,
    sample_joints,
    tool_points,
)


def test_zero_pitch_planar_chain_is_straight_up():
    pts = planar_chain((0.3, 0.2), np.zeros((1, 2)))
    assert np.allclose(pts[0, -1], [0.0, 0.5])


def test_two_link_tool_in_annulus():
    l1, l2 = 0.3, 0.2
    q = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(20000, 2))
    r = np.linalg.norm(planar_chain((l1, l2), q)[:, -1], axis=1)
    assert r.min() >= abs(l1 - l2) - 1e-9
    assert r.max() <= l1 + l2 + 1e-9


def test_two_link_monte_carlo_area_matches_annulus():
    l1, l2 = 0.3, 0.2
    q = np.random.default_rng(1).uniform(-math.pi, math.pi, size=(400_000, 2))
    tool = planar_chain((l1, l2), q)[:, -1]
    voxel = 0.005
    lo, hi = np.array([-0.55, -0.55]), np.array([0.55, 0.55])
    grid = occupancy(tool, lo, hi, voxel)
    area = grid.sum() * voxel**2
    exact = math.pi * ((l1 + l2) ** 2 - (l1 - l2) ** 2)
    # Tolerance is measured voxel-discretisation error, not a tuned value.
    assert area == pytest.approx(exact, rel=0.03)


def test_3d_tool_within_sum_of_links_from_shoulder():
    spec = PLACEHOLDER_SO101_LIKE
    pts = tool_points(spec, 50_000, seed=0)
    shoulder = np.array([0.0, 0.0, spec.base_height])
    reach = np.linalg.norm(pts - shoulder, axis=1)
    assert reach.max() <= sum(spec.link_lengths) + 1e-9


def test_fk_chain_returns_all_joint_origins():
    spec = PLACEHOLDER_SO101_LIKE
    q = sample_joints(spec, 5, seed=2)
    chain = fk_chain(spec, q)
    assert chain.shape == (5, len(spec.link_lengths) + 1, 3)
    assert np.allclose(chain[:, 0, 2], spec.base_height)


def test_sampling_is_seed_deterministic():
    a = tool_points(PLACEHOLDER_SO101_LIKE, 1000, seed=7)
    b = tool_points(PLACEHOLDER_SO101_LIKE, 1000, seed=7)
    assert np.array_equal(a, b)


def test_occupancy_lookup_roundtrip():
    lo, hi = np.zeros(3), np.ones(3)
    grid = occupancy(np.array([[0.5, 0.5, 0.5]]), lo, hi, 0.1)
    assert grid.shape == (10, 10, 10) and grid.sum() == 1
    hits = lookup(grid, lo, hi, 0.1, np.array([[0.51, 0.52, 0.53], [2.0, 0.5, 0.5]]))
    assert hits.tolist() == [True, False]
