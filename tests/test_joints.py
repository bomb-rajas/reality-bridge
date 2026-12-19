import pathlib

import numpy as np
import pytest

from reality_bridge.sysid.adapters import load_lerobot_joint_log
from reality_bridge.sysid.excitation import multisine
from reality_bridge.sysid.joints import FREE, fit_joint, pad, rmse
from reality_bridge.sysid.plant import DT, PlantParams, lumped, simulate

REAL = pathlib.Path(__file__).resolve().parents[1] / "data" / "svla_so101_pickplace"
TRUE = PlantParams(armature=0.08, damping=0.35, frictionloss=0.6, Kp=40.0, Kd=4.0)


def _episodes(n, T, seed):
    out = []
    for i in range(n):
        qc = multisine(T, DT, [0.4, 0.9, 1.6, 2.4], seed=seed + i, amp=0.5)
        qm = simulate(TRUE, qc, DT)[0] + np.random.default_rng(seed + 100 + i).normal(0.0, 0.002, qc.shape)
        out.append((np.arange(len(qc)) * DT, qc, qm))
    return out


def test_pad_edge_fills_and_masks_short_episodes():
    Q, M = pad([np.array([1.0, 2.0, 3.0]), np.array([5.0])])
    assert Q.shape == (3, 2) and M.shape == (3, 2)
    assert np.allclose(Q[:, 1], 5.0)
    assert M[:, 0].all() and M[:, 1].tolist() == [True, False, False]


def test_fit_joint_recovers_lumped_params_and_beats_nominal_on_held_out():
    eps = _episodes(4, 6.0, seed=3)
    r = fit_joint(eps[:3], eps[3:])
    truth = lumped(TRUE)
    for n in FREE:
        assert getattr(r["params"], n) == pytest.approx(getattr(truth, n), rel=0.03), n
    assert r["at_bound"] == []
    assert rmse(r["err_fitted"]) < 0.5 * rmse(r["err_nominal"])


@pytest.mark.skipif(not REAL.exists(), reason="real dataset not downloaded (data/ is gitignored)")
def test_real_arm_joints_fitted_beats_nominal_held_out():
    for j in range(5):
        eps = load_lerobot_joint_log(REAL, j)
        r = fit_joint(eps[:35], eps[35:], float(np.median(np.diff(eps[0][0]))))
        assert rmse(r["err_fitted"]) < rmse(r["err_nominal"]), j
