import json

import numpy as np
import pytest

from reality_bridge.sysid.export import mjcf_model, to_dict, to_json, to_yaml
from reality_bridge.sysid.excitation import multisine
from reality_bridge.sysid.plant import DT, PlantParams, simulate

P = PlantParams(frictionloss=0.335, Kp=102.2326, Kd=13.0678)  # lumped form: inertia 1, armature 0, damping 0


def test_mjcf_model_carries_identified_values():
    s = mjcf_model("shoulder_pan", P)
    for tok in ['<joint name="shoulder_pan"', 'frictionloss="0.335"', 'diaginertia="1 1 1"',
                'gainprm="102.2326"', 'biasprm="0.0 -102.2326 -13.0678"']:
        assert tok in s, tok


def test_mjcf_model_matches_mj_joint_dynamics():
    pytest.importorskip("mujoco")
    from reality_bridge.sysid.export import simulate_mjcf
    from reality_bridge.sysid.mj_joint import simulate_mj

    qr = multisine(3.0, DT, [0.5, 1.4], seed=2, amp=0.6)
    assert np.max(np.abs(simulate_mjcf(mjcf_model("j", P), qr) - simulate_mj(P, qr, DT))) < 1e-12


def test_to_dict_keeps_identified_keys_and_json_round_trips():
    d = to_dict({"shoulder_pan": P, "gripper": PlantParams(Kp=50.0, Kd=2.0, frictionloss=0.1)})
    assert set(d["joints"]["gripper"]) == {"Kp", "Kd", "frictionloss"}
    assert json.loads(to_json(d)) == d


def test_yaml_exact_text_for_small_dict():
    d = {"form": "lumped", "joints": {"wrist_roll": {"Kp": 107.34, "Kd": 13.5, "n": 2}}}
    assert to_yaml(d) == 'form: "lumped"\njoints:\n  wrist_roll:\n    Kp: 107.34\n    Kd: 13.5\n    n: 2\n'
