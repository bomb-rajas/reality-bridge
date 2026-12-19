"""Export fitted lumped joint parameters as a standalone MJCF model, JSON and plain YAML.

Values are in the lumped canonical form (inertia 1, armature 0, damping 0) that the data identify, so the MJCF
joint uses those values directly. Units follow the adapter's pi/180 assumption and are unconfirmed.
The delay and the controller-side latency are not encoded in the MJCF. YAML is hand-written (no PyYAML dependency).
"""
from __future__ import annotations

import json

import numpy as np

from .plant import DT, PlantParams

UNITS = "rad, rad/s; stored dataset units converted by pi/180 (unconfirmed, see README)"


def mjcf_model(name: str, p: PlantParams, dt: float = DT) -> str:
    """One hinge joint with a position actuator, same dynamics as mj_joint.xml (force = Kp*(ctrl-q) - Kd*qd + bias)."""
    return f"""<mujoco model="{name}">
  <option timestep="{dt!r}" integrator="Euler"/>
  <worldbody>
    <body name="{name}">
      <joint name="{name}" type="hinge" axis="0 0 1" armature="0" damping="0" frictionloss="{p.frictionloss!r}"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="{name}" joint="{name}" gainprm="{p.Kp!r}" biastype="affine" biasprm="{p.bias!r} {-p.Kp!r} {-p.Kd!r}"/>
  </actuator>
</mujoco>
"""


def simulate_mjcf(xml: str, q_ref):
    """Replay an MJCF model with the command timing of plant.simulate (torque at step k uses ctrl = q_ref[k-1]).

    Needs mujoco, imported here so the rest of this module does not depend on it.
    """
    import mujoco

    qr = np.asarray(q_ref, dtype=float)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = qr[0]
    mujoco.mj_forward(model, data)
    q = np.empty(len(qr))
    q[0] = qr[0]
    for k in range(1, len(qr)):
        data.ctrl[0] = qr[k - 1]
        mujoco.mj_step(model, data)
        q[k] = data.qpos[0]
    return q


def to_dict(joints: dict) -> dict:
    return {"form": "lumped (inertia=1, armature=0, damping=0)", "units": UNITS,
            "joints": {n: {"Kp": float(p.Kp), "Kd": float(p.Kd), "frictionloss": float(p.frictionloss)}
                       for n, p in joints.items()}}


def to_json(d: dict) -> str:
    return json.dumps(d, indent=2) + "\n"


def _scalar(v):
    if isinstance(v, str):
        return json.dumps(v)  # a JSON string literal is a valid YAML double-quoted scalar
    if isinstance(v, int):
        return str(v)
    return repr(float(v))


def _yaml_lines(d: dict, indent: int) -> list:
    pad = "  " * indent
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"{pad}{k}:")
            lines += _yaml_lines(v, indent + 1)
        else:
            lines.append(f"{pad}{k}: {_scalar(v)}")
    return lines


def to_yaml(d: dict) -> str:
    return "\n".join(_yaml_lines(d, 0)) + "\n"
