import dataclasses

import numpy as np

from reality_bridge.sysid.excitation import multisine, slow_ramp
from reality_bridge.sysid.fit import fit
from reality_bridge.sysid.identifiability import (
    correlation_matrix,
    fisher_information,
    rank_deficient_params,
    sensitivity_jacobian,
)
from reality_bridge.sysid.plant import PlantParams, simulate

DT = 0.002
TRUTH = PlantParams(armature=0.08, damping=0.35, frictionloss=0.6, Kp=40.0, Kd=4.0)
NOMINAL = PlantParams(armature=0.0, damping=0.1, frictionloss=0.2, Kp=30.0, Kd=4.0)
BOUNDS = {"armature": (0.0, 0.5), "damping": (0.0, 2.0), "frictionloss": (0.0, 2.0), "Kp": (5.0, 100.0)}


def test_static_equilibrium_offset_from_bias():
    # steady state of tau = Kp*(qr - q) + bias is q = qr + bias/Kp
    p = dataclasses.replace(TRUTH, bias=2.0)
    q, qd = simulate(p, np.full(3000, 0.1), DT)
    assert abs(q[-1] - (0.1 + 2.0 / p.Kp)) < 1e-3
    assert abs(qd[-1]) < 1e-3


def test_vectorized_joints_match_single_joint():
    qr = multisine(2.0, DT, [0.5, 1.3], seed=1, amp=0.4)
    q1, _ = simulate(TRUTH, qr, DT)
    q2, _ = simulate(TRUTH, np.stack([qr, qr], axis=1), DT)
    assert np.allclose(q2[:, 0], q1) and np.allclose(q2[:, 1], q1)


def test_parameter_recovery_noise_free():
    # armature is structurally degenerate with Kp/damping/frictionloss when Kd is fixed (see
    # test_armature_flagged_as_degenerate), so recovery is checked on the identifiable combinations
    qr = multisine(4.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    q_meas, _ = simulate(TRUTH, qr, DT)
    free = ["armature", "damping", "frictionloss", "Kp"]
    got = fit(NOMINAL, qr, q_meas, free, BOUNDS, DT)
    q_got, _ = simulate(got, qr, DT)
    assert np.sqrt(np.mean((q_got - q_meas) ** 2)) < 1e-4
    for combo in (
        lambda p: p.Kp / (p.inertia + p.armature),
        lambda p: (p.Kd + p.damping) / (p.inertia + p.armature),
        lambda p: p.frictionloss / (p.inertia + p.armature),
    ):
        assert abs(combo(got) - combo(TRUTH)) / combo(TRUTH) < 0.01


def test_armature_flagged_as_degenerate():
    qr = multisine(3.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    free = ["armature", "damping", "frictionloss", "Kp"]

    def predict(x):
        return simulate(dataclasses.replace(TRUTH, **dict(zip(free, x))), qr, DT)[0]

    S = sensitivity_jacobian(predict, np.array([getattr(TRUTH, n) for n in free]))
    assert "armature" in rank_deficient_params(fisher_information(S, 0.01), free)


def test_collinear_params_flagged_rank_deficient():
    # Kd and damping both multiply qd in the same way, so their sensitivities are collinear
    qr = multisine(3.0, DT, [0.5, 1.2], seed=0, amp=0.5)
    names = ["damping", "Kd"]

    def predict(x):
        p = dataclasses.replace(TRUTH, damping=x[0], Kd=x[1])
        return simulate(p, qr, DT)[0]

    S = sensitivity_jacobian(predict, np.array([TRUTH.damping, TRUTH.Kd]))
    F = fisher_information(S, sigma=0.01)
    corr = correlation_matrix(F)
    assert abs(corr[0, 1]) > 0.99
    assert rank_deficient_params(F, names) == ["damping", "Kd"]


def test_well_conditioned_params_not_flagged():
    qr = multisine(3.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    free = ["damping", "frictionloss", "Kp"]

    def predict(x):
        p = dataclasses.replace(TRUTH, **dict(zip(free, x)))
        return simulate(p, qr, DT)[0]

    S = sensitivity_jacobian(predict, np.array([getattr(TRUTH, n) for n in free]))
    assert rank_deficient_params(fisher_information(S, 0.01), free) == []


def test_same_seed_is_deterministic():
    a = multisine(2.0, DT, [0.5, 1.3], seed=7, amp=0.4)
    b = multisine(2.0, DT, [0.5, 1.3], seed=7, amp=0.4)
    c = multisine(2.0, DT, [0.5, 1.3], seed=8, amp=0.4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert slow_ramp(1.0, DT, 0.5)[-1] == 0.5


def test_report_same_seed_identical_numbers():
    from reality_bridge.sysid import report

    a = report.run(seed=0, verbose=False)
    b = report.run(seed=0, verbose=False)
    assert a["rmse_after"] == b["rmse_after"] and a["identified"] == b["identified"]


def test_command_delay_equals_shifted_reference():
    qr = multisine(2.0, DT, [0.5, 1.3], seed=2, amp=0.4)
    d = 7
    shifted = np.concatenate([np.repeat(qr[:1], d), qr[:-d]])
    q_delay, _ = simulate(dataclasses.replace(TRUTH, delay_steps=d), qr, DT)
    q_shift, _ = simulate(TRUTH, shifted, DT)
    assert np.allclose(q_delay, q_shift)
