import dataclasses

import numpy as np
import pytest

pytest.importorskip("mujoco")

from reality_bridge.arena.one_dof import POLICIES, rollout_success  # noqa: E402
from reality_bridge.sysid.excitation import multisine  # noqa: E402
from reality_bridge.sysid.mj_joint import simulate_mj, xml  # noqa: E402
from reality_bridge.sysid.plant import DT, PlantParams, simulate  # noqa: E402

P = PlantParams(inertia=1.0, armature=0.2, damping=0.3, frictionloss=0.0, Kp=25.0, Kd=3.0, bias=0.4, delay_steps=2)


def test_xml_carries_joint_and_actuator_params():
    s = xml(P)
    for token in ['damping="0.3"', 'armature="0.2"', 'frictionloss="0.0"', 'gainprm="25.0"', 'biasprm="0.4 -25.0 -3.0"']:
        assert token in s, token


def test_mj_matches_analytic_plant_exactly_without_joint_damping():
    # same semi-implicit Euler, command latency and delay; MuJoCo's Euler treats dof damping implicitly,
    # so with damping=0 the two agree to round-off (measured max |dq| 2.2e-16)
    qr = multisine(3.0, DT, [0.5, 1.4], seed=2, amp=0.6)
    Pn = dataclasses.replace(P, damping=0.0)
    assert np.max(np.abs(simulate_mj(Pn, qr, DT) - simulate(Pn, qr, DT)[0])) < 1e-9


def test_mj_joint_damping_parity_gap_is_bounded():
    # with joint damping MuJoCo's implicit damping differs from the explicit analytic term: a documented gap
    qr = multisine(3.0, DT, [0.5, 1.4], seed=2, amp=0.6)
    gap = np.max(np.abs(simulate_mj(P, qr, DT) - simulate(P, qr, DT)[0]))
    assert gap < 1e-3


def test_mj_friction_parity_reports_residual():
    # with Coulomb friction MuJoCo uses its own constraint-based friction, so parity is approximate
    Pf = dataclasses.replace(P, frictionloss=0.5, armature=0.0, damping=0.1)
    qr = multisine(3.0, DT, [0.5, 1.4], seed=2, amp=0.6)
    gap = np.sqrt(np.mean((simulate_mj(Pf, qr, DT) - simulate(Pf, qr, DT)[0]) ** 2))
    assert gap < 0.01


def test_policies_hit_target_endpoints_and_are_seeded():
    T = 2.0
    for name, pol in POLICIES.items():
        r = pol(0.7, T, DT, seed=0)
        assert r.shape == (int(round(T / DT)),), name
    assert np.allclose(POLICIES["minjerk"](0.7, T, DT, seed=0)[-1], 0.7)
    a = POLICIES["noisy_minjerk"](0.7, T, DT, seed=4)
    assert np.array_equal(a, POLICIES["noisy_minjerk"](0.7, T, DT, seed=4))


def test_rollout_success_flags_tracked_target():
    # a well-tuned plant tracking a min-jerk reference reaches the target and is flagged a success
    tgt = 0.5
    ref = POLICIES["minjerk"](tgt, 2.0, DT, seed=0)
    ok, err = rollout_success(simulate_mj, P, ref, tgt, DT)
    assert ok and err < 0.05


def test_run_arena_counts_are_deterministic_and_bounded():
    from reality_bridge.arena.one_dof import run_arena
    from reality_bridge.sysid.plant import simulate

    targets = np.linspace(0.2, 1.8, 6)
    sim = lambda p, r, dt: simulate(p, r, dt)[0]
    a = run_arena(sim, P, targets, DT)
    assert a == run_arena(sim, P, targets, DT)
    assert set(a) == {"minjerk", "step", "slow_ramp", "noisy_minjerk", "jitter"}
    assert all(0 <= k <= n == len(targets) for k, n in a.values())
