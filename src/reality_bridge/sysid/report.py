"""Held-out before/after study on a synthetic pseudo-real plant (not real hardware)."""
from __future__ import annotations

import dataclasses

import numpy as np

from .excitation import chirp_ref, multisine, slow_ramp, steps
from .fit import fit
from .identifiability import cramer_rao_std, correlation_matrix, fisher_information, sensitivity_jacobian
from .plant import DT, PlantParams, simulate

T_FIT = 6.0
T_HELD = 6.0
SIGMA = 0.002  # sensor noise std (rad) on the synthetic measurements
NOMINAL = PlantParams(armature=0.0, damping=0.1, frictionloss=0.2, Kp=30.0, Kd=4.0)
PSEUDO_REAL = PlantParams(armature=0.08, damping=0.35, frictionloss=0.6, Kp=40.0, Kd=4.0)
FREE = ["armature", "damping", "frictionloss", "Kp"]
BOUNDS = {"armature": (0.0, 0.5), "damping": (0.0, 2.0), "frictionloss": (0.0, 2.0), "Kp": (5.0, 100.0)}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _measure(params, q_ref, seed):
    q, _ = simulate(params, q_ref, DT)
    return q + np.random.default_rng(seed).normal(0.0, SIGMA, q.shape)


def _excitation_stats(q_ref, params, free):
    def predict(x):
        p = dataclasses.replace(params, **dict(zip(free, x)))
        return simulate(p, q_ref, DT)[0]

    S = sensitivity_jacobian(predict, np.array([getattr(params, n) for n in free]))
    F = fisher_information(S, SIGMA)
    corr = correlation_matrix(F)
    off = np.abs(corr - np.diag(np.diag(corr)))
    return cramer_rao_std(F), float(np.nanmax(off))


def run(seed: int = 0, verbose: bool = True) -> dict:
    n_fit = int(round(T_FIT / DT))
    q_ref_fit = multisine(T_FIT, DT, [0.4, 0.9, 1.6, 2.4], seed=seed, amp=0.5)
    q_meas_fit = _measure(PSEUDO_REAL, q_ref_fit, seed=seed + 1)
    held = {
        "step": steps(T_HELD, DT, amp=0.5, period=1.0),
        "chirp": chirp_ref(T_HELD, DT, amp=0.5, f0=0.2, f1=3.0),
    }
    held_meas = {k: _measure(PSEUDO_REAL, r, seed=seed + 10 + i) for i, (k, r) in enumerate(held.items())}

    identified = fit(NOMINAL, q_ref_fit, q_meas_fit, FREE, BOUNDS, DT)
    before = {k: rmse(simulate(NOMINAL, held[k], DT)[0], held_meas[k]) for k in held}
    after = {k: rmse(simulate(identified, held[k], DT)[0], held_meas[k]) for k in held}
    reduction = {k: 100.0 * (1 - after[k] / before[k]) for k in held}

    ms_std, ms_corr = _excitation_stats(q_ref_fit, PSEUDO_REAL, FREE)
    ramp_std, ramp_corr = _excitation_stats(slow_ramp(T_FIT, DT, 0.5), PSEUDO_REAL, FREE)

    out = {
        "seed": seed,
        "n_fit_samples": n_fit,
        "free": FREE,
        "identified": {n: getattr(identified, n) for n in FREE},
        "pseudo_real_true": {n: getattr(PSEUDO_REAL, n) for n in FREE},
        "rmse_before": before,
        "rmse_after": after,
        "reduction_pct": reduction,
        "cr_std_multisine": dict(zip(FREE, ms_std.tolist())),
        "cr_std_ramp": dict(zip(FREE, ramp_std.tolist())),
        "max_abs_corr_multisine": ms_corr,
        "max_abs_corr_ramp": ramp_corr,
        "_arrays": {"held": held, "held_meas": held_meas, "identified": identified},
    }
    if verbose:
        print("Synthetic pseudo-real plant (not real hardware); device=cpu; seed=%d" % seed)
        print("free params: %s" % ", ".join(FREE))
        for n in FREE:
            print("  %-12s true=%.4f identified=%.4f" % (n, out["pseudo_real_true"][n], out["identified"][n]))
        for k in held:
            print("held-out %-6s RMSE before=%.5f after=%.5f reduction=%.1f%%" % (k, before[k], after[k], reduction[k]))
        print("Cramer-Rao std (multisine): " + ", ".join("%s=%.4g" % (n, out["cr_std_multisine"][n]) for n in FREE))
        print("Cramer-Rao std (ramp):      " + ", ".join("%s=%.4g" % (n, out["cr_std_ramp"][n]) for n in FREE))
        print("max |correlation| multisine=%.4f ramp=%.4f" % (ms_corr, ramp_corr))
    return out


if __name__ == "__main__":
    run()
