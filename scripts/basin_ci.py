"""Task 1: global DE vs local single-start basins, and episode-bootstrap CIs vs FIM Cramer-Rao.

Part A (SYNTHETIC pseudo-real plant, not hardware): K data seeds from report.PSEUDO_REAL.
Part B (REAL svla_so101_pickplace logs, units unconfirmed): per joint, fit episodes only.
Basin reference = DE result polished by local least_squares. A local fit is "same basin" if its SSE is
within 1e-3 (relative) of the reference SSE AND every parameter is within 5% (relative) of the reference.
Usage: .venv/bin/python scripts/basin_ci.py [--boot 100] [--seeds 12] [--skip-real]
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import real_sysid as rs  # noqa: E402
from reality_bridge.sysid import report  # noqa: E402
from reality_bridge.sysid.adapters import load_lerobot_joint_log  # noqa: E402
from reality_bridge.sysid.excitation import multisine  # noqa: E402
from reality_bridge.sysid.fit import fit, fit_de, fit_multistart, sse, with_values  # noqa: E402
from reality_bridge.sysid.identifiability import cramer_rao_std, fisher_information, sensitivity_jacobian  # noqa: E402
from reality_bridge.sysid.plant import lumped, simulate  # noqa: E402
from reality_bridge.sysid.uncertainty import episode_bootstrap, percentile_ci, same_basin  # noqa: E402

FREE = report.FREE
N_RANDOM = 8  # random-start local fits per problem
SSE_REL, PARAM_REL = 1e-3, 0.05


def classify(local_p, ref_p, ref_sse, local_sse):
    cost_ok = local_sse <= ref_sse * (1 + SSE_REL) + 1e-12
    param_ok = same_basin([getattr(local_p, n) for n in FREE], [getattr(ref_p, n) for n in FREE],
                          [abs(getattr(ref_p, n)) for n in FREE], tol=PARAM_REL)
    return cost_ok, param_ok


def basin_study(name, nominal, Qc, Qm, M, bounds, dt, seed):
    """Reference = DE + polish. Compares the fixed single start (nominal) and N_RANDOM uniform random starts."""
    p_de, _ = fit_de(nominal, Qc, Qm, FREE, bounds, dt, M, seed=seed, maxiter=100, popsize=15)
    ref = fit(p_de, Qc, Qm, FREE, bounds, dt, M)
    ref_sse = sse(ref, Qc, Qm, FREE, dt, M)
    local = fit(nominal, Qc, Qm, FREE, bounds, dt, M)
    local_sse = sse(local, Qc, Qm, FREE, dt, M)
    c_loc, p_loc = classify(local, ref, ref_sse, local_sse)
    _, runs = fit_multistart(nominal, Qc, Qm, FREE, bounds, dt, M, n_starts=N_RANDOM, seed=seed)
    rnd = [classify(p, ref, ref_sse, s) for p, s in runs]
    return {"name": name, "ref": ref, "ref_sse": ref_sse, "local_cost_ok": c_loc, "local_param_ok": p_loc,
            "rnd_cost_ok": sum(c for c, _ in rnd), "rnd_param_ok": sum(p for _, p in rnd), "n_rnd": len(rnd)}


def part_a(n_seeds):
    print("== A. SYNTHETIC pseudo-real plant (report.PSEUDO_REAL, sigma=%g rad), %d data seeds ==" % (report.SIGMA, n_seeds))
    nominal = lumped(report.NOMINAL)
    truth = lumped(report.PSEUDO_REAL)
    lc = lp = rc = rp = nr = 0
    for seed in range(n_seeds):
        qr = multisine(report.T_FIT, report.DT, report.FIT_FREQS, seed=seed, amp=0.5)
        qm = simulate(report.PSEUDO_REAL, qr, report.DT)[0] + np.random.default_rng(seed + 1).normal(0, report.SIGMA, qr.shape)
        Qc, Qm = qr[:, None], qm[:, None]
        M = np.ones_like(Qc, dtype=bool)
        r = basin_study("seed%d" % seed, nominal, Qc, Qm, M, report.BOUNDS, report.DT, seed)
        lc += r["local_cost_ok"]; lp += r["local_param_ok"]; rc += r["rnd_cost_ok"]; rp += r["rnd_param_ok"]; nr += r["n_rnd"]
        err = max(abs(getattr(r["ref"], n) - getattr(truth, n)) / getattr(truth, n) for n in FREE)
        print("seed %2d  ref SSE=%.4g  local same-basin cost=%s param=%s  random starts cost-ok %d/%d  max rel err of ref vs truth=%.3f%%" % (
            seed, r["ref_sse"], r["local_cost_ok"], r["local_param_ok"], r["rnd_cost_ok"], r["n_rnd"], 100 * err))
    print("SUMMARY A: fixed single start (nominal) same-basin: cost %d/%d, params %d/%d; random single starts: cost %d/%d, params %d/%d\n" % (
        lc, n_seeds, lp, n_seeds, rc, nr, rp, nr))


def part_b(boot):
    cfg = rs.DATASETS["svla"]
    DATA, N_FIT = cfg["root"], cfg["n_fit"]
    DT = float(np.median(np.diff(load_lerobot_joint_log(DATA, 0)[0][0])))
    bounds = rs.BOUNDS
    widths = {n: bounds[n][1] - bounds[n][0] for n in FREE}
    print("== B. REAL svla_so101_pickplace, fit episodes 0-%d, units unconfirmed (stored units -> rad by pi/180) ==" % (N_FIT - 1))
    lc = lp = rc = rp = nr = 0
    for j, name in cfg["joints"].items():
        eps = load_lerobot_joint_log(DATA, j)[:N_FIT]
        Qc, M = rs.pad([c for _, c, _ in eps])
        Qm, _ = rs.pad([m for _, _, m in eps])
        t0 = time.time()
        r = basin_study(name, lumped(report.NOMINAL), Qc, Qm, M, bounds, DT, seed=j)
        lc += r["local_cost_ok"]; lp += r["local_param_ok"]; rc += r["rnd_cost_ok"]; rp += r["rnd_param_ok"]; nr += r["n_rnd"]
        ref = r["ref"]
        print("%-14s ref (DE+polish) Kp=%.3f Kd=%.3f fric=%.4f SSE=%.4g | fixed start same-basin cost=%s param=%s | random cost-ok %d/%d param-ok %d/%d (%.0f s)" % (
            name, ref.Kp, ref.Kd, ref.frictionloss, r["ref_sse"], r["local_cost_ok"], r["local_param_ok"],
            r["rnd_cost_ok"], r["n_rnd"], r["rnd_param_ok"], r["n_rnd"], time.time() - t0))
        # FIM Cramer-Rao at the reference point vs episode-bootstrap CI (refits warm-started at ref)
        sig = float(np.std(simulate(ref, Qc, DT)[0][M] - Qm[M])) or 1e-12

        def predict(x):
            return simulate(with_values(ref, FREE, x), Qc, DT)[0][M]

        S = sensitivity_jacobian(predict, np.array([getattr(ref, n) for n in FREE]))
        cr = cramer_rao_std(fisher_information(S, sig))

        def refit(qc, qm, m):
            p = fit(ref, qc, qm, FREE, bounds, DT, m)
            return [getattr(p, n) for n in FREE]

        samples = episode_bootstrap(refit, Qc, Qm, M, B=boot, seed=j)
        lo, hi = percentile_ci(samples)
        for i, n in enumerate(FREE):
            half = (hi[i] - lo[i]) / 2
            print("   %-12s %-12s est=%10.4f  boot95%%=[%10.4f, %10.4f] halfwidth=%10.4f  CR 1.96*std=%10.4f  ratio=%6.2f  bootstrap sd=%.4f" % (
                name, n, getattr(ref, n), lo[i], hi[i], half, 1.96 * cr[i], half / (1.96 * cr[i]) if cr[i] > 0 else float("inf"), samples[:, i].std(ddof=1)))
    print("SUMMARY B: fixed single start (nominal) same-basin: cost %d/%d, params %d/%d; random single starts: cost %d/%d, params %d/%d" % (
        lc, len(cfg["joints"]), lp, len(cfg["joints"]), rc, nr, rp, nr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--skip-real", action="store_true")
    a = ap.parse_args()
    part_a(a.seeds)
    if not a.skip_real:
        part_b(a.boot)
