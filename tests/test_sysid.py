import dataclasses

import numpy as np
import pytest

from reality_bridge.sysid.excitation import multisine, slow_ramp
from reality_bridge.sysid.fit import fit
from reality_bridge.sysid.identifiability import (
    correlation_matrix,
    cramer_rao_std,
    fim_spectrum,
    fisher_information,
    rank_deficient_params,
    sensitivity_jacobian,
)
from reality_bridge.sysid.plant import PlantParams, lumped, simulate

DT = 0.002
TRUTH = PlantParams(armature=0.08, damping=0.35, frictionloss=0.6, Kp=40.0, Kd=4.0)
NOMINAL = PlantParams(armature=0.0, damping=0.1, frictionloss=0.2, Kp=30.0, Kd=4.0)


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


LUMPED_FREE = ["Kp", "Kd", "frictionloss"]
LUMPED_BOUNDS = {"Kp": (5.0, 100.0), "Kd": (0.0, 20.0), "frictionloss": (0.0, 2.0)}


def _fit_lumped(q_meas, qr):
    return fit(lumped(NOMINAL), qr, q_meas, LUMPED_FREE, LUMPED_BOUNDS, DT)


def test_lumped_recovery_noise_free():
    # only Kp/I, (Kd+damping)/I, frictionloss/I are identifiable, so the fit is over those
    qr = multisine(4.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    q_meas, _ = simulate(TRUTH, qr, DT)
    got = _fit_lumped(q_meas, qr)
    q_got, _ = simulate(got, qr, DT)
    assert np.sqrt(np.mean((q_got - q_meas) ** 2)) < 1e-4
    truth = lumped(TRUTH)
    for n in LUMPED_FREE:
        assert abs(getattr(got, n) - getattr(truth, n)) / getattr(truth, n) < 0.01, n


def test_lumped_recovery_under_noise():
    # sensor noise sigma = 0.002 rad (same as report.SIGMA); lumped estimates stay within 5% of truth
    qr = multisine(4.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    q_meas, _ = simulate(TRUTH, qr, DT)
    q_meas = q_meas + np.random.default_rng(1).normal(0.0, 0.002, q_meas.shape)
    got = _fit_lumped(q_meas, qr)
    truth = lumped(TRUTH)
    for n in LUMPED_FREE:
        assert abs(getattr(got, n) - getattr(truth, n)) / getattr(truth, n) < 0.05, n


def test_scaled_parameter_set_gives_identical_trajectory():
    # the raw-parameter degeneracy: scaling inertia by s and Kp, Kd+damping, frictionloss by s leaves
    # every trajectory unchanged (Kd fixed, so damping absorbs the change)
    qr = multisine(4.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    I_true = TRUTH.inertia + TRUTH.armature
    I_new = 1.0 + 0.5
    s = I_new / I_true
    scaled = dataclasses.replace(
        TRUTH, armature=0.5, Kp=TRUTH.Kp * s, damping=s * (TRUTH.Kd + TRUTH.damping) - TRUTH.Kd,
        frictionloss=TRUTH.frictionloss * s,
    )
    q_a, _ = simulate(TRUTH, qr, DT)
    q_b, _ = simulate(scaled, qr, DT)
    assert np.allclose(q_a, q_b, rtol=0, atol=1e-12)


def test_lumped_map_preserves_trajectory():
    qr = multisine(2.0, DT, [0.5, 1.3], seed=3, amp=0.4)
    p = dataclasses.replace(TRUTH, bias=0.7, delay_steps=3, friction_eps=0.02)
    assert np.allclose(simulate(p, qr, DT)[0], simulate(lumped(p), qr, DT)[0], rtol=0, atol=1e-12)


def test_cramer_rao_excludes_non_identifiable_direction():
    # diag(4, 0): second param has no sensitivity, so its bound is inf; first is 1/sqrt(4)
    std = cramer_rao_std(np.diag([4.0, 0.0]))
    assert std[0] == pytest.approx(0.5) and np.isinf(std[1])
    # rank-1 FIM: only theta1+theta2 is identifiable, so neither parameter has a bounded std on its own
    F = np.array([[1.0, 1.0], [1.0, 1.0]])
    spec = fim_spectrum(F)
    assert spec["eigenvalues"][0] < 1e-12 and spec["condition_number"] > 1e12
    assert np.all(np.isinf(cramer_rao_std(F)))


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


def test_fit_mask_ignores_padding():
    # a padded batch with garbage in the masked-out tail must give the same fit as the unpadded data
    from reality_bridge.sysid.fit import fit as fit_fn

    qr = multisine(4.0, DT, [0.4, 0.9, 1.6, 2.4], seed=0, amp=0.5)
    q_meas, _ = simulate(TRUTH, qr, DT)
    qr_pad = np.concatenate([qr, np.full(50, qr[-1])])
    q_pad = np.concatenate([q_meas, np.full(50, 99.0)])
    mask = np.arange(qr_pad.size) < qr.size
    a = fit_fn(lumped(NOMINAL), qr, q_meas, LUMPED_FREE, LUMPED_BOUNDS, DT)
    b = fit_fn(lumped(NOMINAL), qr_pad, q_pad, LUMPED_FREE, LUMPED_BOUNDS, DT, mask=mask)
    for n in LUMPED_FREE:
        assert getattr(a, n) == pytest.approx(getattr(b, n), rel=1e-6)


def test_design_seed_maximizes_min_eig_over_candidates():
    from reality_bridge.sysid import report

    scores = report.design_scores(8)
    assert scores[report.design_seed(8)] == max(scores)
    # the chosen phase design is at least as good as the previous fixed seed 0
    assert max(scores) >= scores[0]
    assert len(set(np.round(scores, 12))) > 1  # the search is not a no-op
