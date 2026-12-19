"""Single-joint PD-controlled plant, vectorizable over independent joints.

Dynamics (explicit velocity update, then position update with the new velocity):
    tau = Kp*(q_ref[k-1] - q[k-1]) - Kd*qd[k-1] + bias
    (inertia + armature) * qdd = tau - damping*qd - frictionloss*tanh(qd/friction_eps)

The torque at step k uses q_ref[k-1], not q_ref[k]: the PD term sees the reference one
sample late. This is a built-in one-step latency on top of `delay_steps`, so the total
command latency is 1 + delay_steps samples.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

DT = 0.002
FRICTION_EPS = 0.05  # rad/s, smooths the Coulomb term near zero velocity


@dataclass(frozen=True)
class PlantParams:
    inertia: float = 1.0
    armature: float = 0.0
    damping: float = 0.0
    frictionloss: float = 0.0
    Kp: float = 30.0
    Kd: float = 3.0
    bias: float = 0.0
    delay_steps: int = 0  # extra pure command delay, in samples, on top of the built-in one-step latency
    friction_eps: float = FRICTION_EPS  # tanh smoothing width of the Coulomb term (rad/s)


def lumped(p: PlantParams) -> PlantParams:
    """Canonical form with inertia=1, armature=0, damping=0 that gives identical trajectories.

    Dividing the equation of motion by I = inertia + armature leaves only Kp/I, (Kd+damping)/I,
    bias/I and frictionloss/I, so these four are what the data can identify. Kd and damping
    enter only through their sum, which is why armature, damping and Kp are not separable.
    """
    I = p.inertia + p.armature
    return dataclasses.replace(
        p, inertia=1.0, armature=0.0, damping=0.0,
        Kp=p.Kp / I, Kd=(p.Kd + p.damping) / I, bias=p.bias / I, frictionloss=p.frictionloss / I,
    )


def simulate(params: PlantParams, q_ref, dt: float = DT):
    """Return (q, qd) with the same shape as q_ref (T,) or (T, N).

    Scalar params broadcast over N joints; array-valued params of shape (N,) give per-joint plants.
    The state starts at q[0] = q_ref[0] with zero velocity.
    """
    qr = np.asarray(q_ref, dtype=float)
    T = qr.shape[0]
    d = int(params.delay_steps)
    if d > 0:
        head = np.repeat(qr[:1], min(d, T), axis=0)
        qr = np.concatenate([head, qr[: T - d]], axis=0) if d < T else head
    I = params.inertia + params.armature
    q = np.empty_like(qr)
    qd = np.empty_like(qr)
    x = qr[0].copy()
    v = np.zeros_like(x)
    q[0], qd[0] = x, v
    for k in range(1, T):
        tau = params.Kp * (qr[k - 1] - x) - params.Kd * v + params.bias
        acc = (tau - params.damping * v - params.frictionloss * np.tanh(v / params.friction_eps)) / I
        v = v + dt * acc
        x = x + dt * v
        q[k], qd[k] = x, v
    return q, qd
