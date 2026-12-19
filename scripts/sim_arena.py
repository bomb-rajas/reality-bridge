"""SYNTHETIC: MuJoCo parity and policy arena against the pseudo-real analytic plant.

Usage: .venv/bin/python scripts/sim_arena.py   (requires the `sim` extra: mujoco>=3)
Everything here is synthetic: the "real" plant is report.PSEUDO_REAL, not hardware.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from reality_bridge.arena.metrics import mmrv, spearman, wilson_ci  # noqa: E402
from reality_bridge.arena.one_dof import HORIZON, POLICIES, run_arena  # noqa: E402
from reality_bridge.sysid import report  # noqa: E402
from reality_bridge.sysid.excitation import chirp_ref, steps  # noqa: E402
from reality_bridge.sysid.mj_joint import simulate_mj  # noqa: E402
from reality_bridge.sysid.plant import DT, lumped, simulate  # noqa: E402

TARGETS = np.linspace(0.2, 1.8, 40)


def analytic(p, r, dt):
    return simulate(p, r, dt)[0]


def parity(p_mj, truth):
    """Open-loop RMSE (rad) of MuJoCo params p_mj vs the pseudo-real analytic plant, on held-out refs."""
    errs = {}
    for name, ref in {"step": steps(6.0, DT, amp=0.5, period=1.0), "chirp": chirp_ref(6.0, DT, amp=0.5, f0=0.2, f1=3.0)}.items():
        errs[name] = report.rmse(simulate_mj(p_mj, ref, DT), simulate(truth, ref, DT)[0])
    return errs


def main() -> int:
    truth = report.PSEUDO_REAL
    # calibration on pseudo-real data, same protocol as report.run (synthetic noise SIGMA)
    sc = report._scenario(truth, seed=0)
    cal = sc["_arrays"]["identified"]
    nominal = lumped(report.NOMINAL)
    print("== SYNTHETIC parity: open-loop RMSE (rad) vs pseudo-real analytic plant ==")
    print("nominal MuJoCo    ", {k: round(v, 5) for k, v in parity(nominal, truth).items()})
    print("calibrated MuJoCo ", {k: round(v, 5) for k, v in parity(cal, truth).items()})
    print("calibrated params", {n: round(getattr(cal, n), 4) for n in report.FREE})

    print("\n== SYNTHETIC arena: success over %d targets in [0.2, 1.8] rad, Wilson 95%% CI ==" % len(TARGETS))
    sources = {
        "pseudo_real": (analytic, truth),
        "nominal_sim": (simulate_mj, nominal),
        "calibrated_sim": (simulate_mj, cal),
    }
    rates = {}
    for src, (sim, p) in sources.items():
        res = run_arena(sim, p, TARGETS, DT)
        rates[src] = {k: res[k][0] / res[k][1] for k in POLICIES}
        print(src)
        for k, (ok, n) in res.items():
            lo, hi = (max(0.0, v) for v in wilson_ci(ok, n))
            print("  %-14s %2d/%d  rate %.3f  CI [%.3f, %.3f]" % (k, ok, n, ok / n, lo, hi))
    names = list(POLICIES)
    real = [rates["pseudo_real"][k] for k in names]
    for src in ("nominal_sim", "calibrated_sim"):
        s = [rates[src][k] for k in names]
        print("%s vs pseudo_real: spearman %.3f  mmrv %.3f" % (src, spearman(s, real), mmrv(s, real)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
