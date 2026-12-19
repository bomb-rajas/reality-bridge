"""Single-joint PD-controlled plant, vectorizable over independent joints.

Dynamics (semi-implicit Euler):
    tau = Kp*(q_ref - q) - Kd*qd + bias
    (inertia + armature) * qdd = tau - damping*qd - frictionloss*tanh(qd/FRICTION_EPS)
"""
from __future__ import annotations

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
    delay_steps: int = 0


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
        acc = (tau - params.damping * v - params.frictionloss * np.tanh(v / FRICTION_EPS)) / I
        v = v + dt * acc
        x = x + dt * v
        q[k], qd[k] = x, v
    return q, qd
