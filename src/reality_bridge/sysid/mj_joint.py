"""SYNTHETIC 1-DoF MuJoCo joint built from PlantParams (not hardware).

Same equation of motion as sysid.plant.simulate: hinge with body inertia `inertia` (diag = 1 about the hinge
axis, mass 1 at the origin) plus `armature`; joint `damping` and `frictionloss` (MuJoCo's own friction, so parity
with the tanh-smoothed analytic model is approximate); and a position actuator with
force = Kp*(ctrl - q) - Kd*qd + bias. Command timing matches plant.simulate: the torque at step k uses ctrl = q_ref[k-1],
with delay_steps extra samples in front.
"""
import mujoco
import numpy as np

from .plant import DT, PlantParams


def xml(p: PlantParams, dt: float = DT) -> str:
    return f"""<mujoco model="one_dof">
  <option timestep="{dt}" integrator="Euler"/>
  <worldbody>
    <body name="link">
      <joint name="j" type="hinge" axis="0 0 1" armature="{p.armature}" damping="{p.damping}" frictionloss="{p.frictionloss}"/>
      <inertial pos="0 0 0" mass="1" diaginertia="{p.inertia} {p.inertia} {p.inertia}"/>
    </body>
  </worldbody>
  <actuator>
    <general name="a" joint="j" gainprm="{p.Kp}" biastype="affine" biasprm="{p.bias} {-p.Kp} {-p.Kd}"/>
  </actuator>
</mujoco>"""


def simulate_mj(params: PlantParams, q_ref, dt: float = DT):
    """Return q with shape (T,), stepping MuJoCo with the same command timing as plant.simulate (scalar joint only)."""
    qr = np.asarray(q_ref, dtype=float)
    T = qr.shape[0]
    d = int(params.delay_steps)
    qr = np.concatenate([np.repeat(qr[:1], min(d, T)), qr[: max(T - d, 0)]])
    model = mujoco.MjModel.from_xml_string(xml(params, dt))
    data = mujoco.MjData(model)
    data.qpos[0] = qr[0]
    mujoco.mj_forward(model, data)
    q = np.empty(T)
    q[0] = qr[0]
    for k in range(1, T):
        data.ctrl[0] = qr[k - 1]
        mujoco.mj_step(model, data)
        q[k] = data.qpos[0]
    return q
