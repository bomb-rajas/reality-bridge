import numpy as np

from reality_bridge.workspace.manipulability import jacobian_fd, manipulability
from reality_bridge.workspace.pareto import non_dominated_ranks
from reality_bridge.workspace.reach import ArmSpec


def test_pareto_hand_built_front():
    pts = [(1, 5), (2, 4), (3, 3), (2, 2), (0, 6)]  # (2,2) is dominated by (2,4); the rest are on the front
    assert list(non_dominated_ranks(pts)) == [0, 0, 0, 1, 0]


def test_pareto_duplicates_do_not_dominate_each_other():
    assert list(non_dominated_ranks([(1, 1), (1, 1), (0, 0)])) == [0, 0, 1]


def test_pareto_ranks_are_layered():
    ranks = non_dominated_ranks([(3, 3), (2, 2), (1, 1)])
    assert list(ranks) == [0, 1, 2]


def _two_link(l1, l2):
    return ArmSpec(link_lengths=(l1, l2), joint_limits=((-3, 3), (-3, 3)), pan_limits=(-1, 1), base_height=0.0)


def test_manipulability_two_link_planar_matches_l1_l2_sin_q2():
    l1, l2 = 0.3, 0.2
    spec = _two_link(l1, l2)
    for q1, q2 in [(0.4, 0.9), (-0.7, 2.1), (1.2, -0.5)]:
        J_rz = jacobian_fd(spec, [0.0, q1, q2])[[0, 2], 1:]  # planar (r, z) rows, pitch columns
        assert abs(manipulability(J_rz) - l1 * l2 * abs(np.sin(q2))) < 1e-8


def test_manipulability_with_pan_scales_by_tool_radius():
    l1, l2 = 0.3, 0.2
    spec = _two_link(l1, l2)
    q1, q2 = 0.4, 0.9
    r = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)  # pan=0: radial distance of the tool
    w = manipulability(jacobian_fd(spec, [0.0, q1, q2]))
    assert abs(w - abs(r) * l1 * l2 * abs(np.sin(q2))) < 1e-8


def test_manipulability_vanishes_at_full_extension():
    spec = _two_link(0.3, 0.2)
    assert manipulability(jacobian_fd(spec, [0.0, 0.4, 0.0])[:, 1:]) < 1e-6
