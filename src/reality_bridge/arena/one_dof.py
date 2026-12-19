"""SYNTHETIC one-DoF reach arena: open-loop reference policies and a success check.

A policy maps (target, horizon T, dt, seed) to a reference trajectory (action chunk) of length round(T/dt).
Success: final position within TOL of the target and final speed below VEL_TOL (finite difference).
"""
import numpy as np

HORIZON = 2.0  # s
TOL = 0.05  # rad, final position error
VEL_TOL = 0.1  # rad/s, final speed
JITTER_AMP, JITTER_HZ = 0.15, 12.0  # rad, Hz
NOISE_STD = 0.05  # rad, per-sample command noise


def _t(T, dt):
    return np.arange(int(round(T / dt))) * dt


def _minjerk(target, T, dt, t_move=1.0):
    s = np.clip(_t(T, dt) / t_move, 0.0, 1.0)
    return target * (10 * s**3 - 15 * s**4 + 6 * s**5)


def minjerk(target, T, dt, seed=0):
    return _minjerk(target, T, dt)


def step(target, T, dt, seed=0):
    return np.full(len(_t(T, dt)), float(target))


def slow_ramp(target, T, dt, seed=0):
    return np.linspace(0.0, target, len(_t(T, dt)))


def noisy_minjerk(target, T, dt, seed=0):
    rng = np.random.default_rng(seed)
    return _minjerk(target, T, dt) + rng.normal(0.0, NOISE_STD, len(_t(T, dt)))


def jitter(target, T, dt, seed=0):
    return _minjerk(target, T, dt) + JITTER_AMP * np.sin(2 * np.pi * JITTER_HZ * _t(T, dt))


POLICIES = {"minjerk": minjerk, "step": step, "slow_ramp": slow_ramp, "noisy_minjerk": noisy_minjerk, "jitter": jitter}


def rollout_success(sim, params, ref, target, dt):
    """sim(params, ref, dt) -> q. Returns (success: bool, final |q - target|)."""
    q = sim(params, ref, dt)
    err = abs(float(q[-1]) - float(target))
    speed = abs(float(q[-1]) - float(q[-2])) / dt
    return bool(err < TOL and speed < VEL_TOL), err


def policy_outcomes(sim, params, name, targets, dt):
    """Per-target success booleans for one policy; seed = target index (the seed is not the trial order)."""
    pol = POLICIES[name]
    return np.array([rollout_success(sim, params, pol(t, HORIZON, dt, seed=i), t, dt)[0] for i, t in enumerate(targets)], dtype=bool)


def run_arena(sim, params, targets, dt):
    """Success counts {policy: (k, n)} over `targets`; one rollout per target, seed = index (no pseudo-replication)."""
    out = {}
    for name in POLICIES:
        ks = policy_outcomes(sim, params, name, targets, dt)
        out[name] = (int(ks.sum()), len(ks))
    return out
