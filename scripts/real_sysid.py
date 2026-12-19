"""Lumped sysid of SO-101 joints on logged teleop data (lerobot/svla_so101_pickplace).

Commanded (action) -> measured (observation.state), free-run from the commanded trajectory.
Fit on episodes 0-34, held-out RMSE on episodes 35-49. Gripper excluded (see GRIPPER_NOTE).
Usage: .venv/bin/python scripts/real_sysid.py [--dataset svla|koch]   (CPU only)
koch: lerobot koch_pick_place_1_lego from the sibling datasets/ folder; joint names are motor_0..motor_5
(meta/info.json has robot_type 'unknown'; motor_5 is assumed to be the gripper, unverified).
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # run without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from reality_bridge.sysid import report  # noqa: E402
from reality_bridge.sysid.adapters import load_lerobot_joint_log  # noqa: E402
from reality_bridge.sysid.excitation import multisine  # noqa: E402
from reality_bridge.sysid.fit import fit, with_values  # noqa: E402
from reality_bridge.sysid.identifiability import (  # noqa: E402
    correlation_matrix, fim_spectrum, fisher_information, sensitivity_jacobian)
from reality_bridge.sysid.lag import estimate_lag  # noqa: E402
from reality_bridge.sysid.plant import lumped, simulate  # noqa: E402

SVLA_JOINTS = {0: "shoulder_pan", 1: "shoulder_lift", 2: "elbow_flex", 3: "wrist_flex", 4: "wrist_roll"}
DATASETS = {
    # n_fit: first n_fit episodes fit, the rest held out (70/30 split for both)
    "svla": {"root": ROOT / "data" / "svla_so101_pickplace", "n_fit": 35, "n_total": 50, "joints": SVLA_JOINTS},
    "koch": {"root": ROOT.parent / "datasets" / "koch_pick_place_1_lego", "n_fit": 71, "n_total": 102,
             "joints": {j: "motor_%d" % j for j in range(5)}},
}
GRIPPER_NOTE = ("gripper (index 5) excluded: when grasping, the object blocks the follower, so measured "
                "!= commanded regardless of the plant, and there is no contact or current signal")
FREE = ["Kp", "Kd", "frictionloss"]
FREE_BIAS = FREE + ["bias"]  # ablation: constant offset (crude gravity term)
# wide bounds on purpose: the real-data scale is unknown a priori; fitted values are checked against them
BOUNDS = {"Kp": (0.5, 1000.0), "Kd": (0.0, 200.0), "frictionloss": (0.0, 50.0), "bias": (-50.0, 50.0)}


def pad(arrs):
    """Stack variable-length episodes into (T_max, n) with edge padding and a validity mask."""
    T = max(len(a) for a in arrs)
    Q = np.stack([np.pad(a, (0, T - len(a)), mode="edge") for a in arrs], axis=1)
    M = np.stack([np.arange(T) < len(a) for a in arrs], axis=1)
    return Q, M


def to_stored(x):
    """rad -> stored dataset units. Inverse of the adapter's pi/180 step, so printed errors are in stored units."""
    return np.rad2deg(x)


def hits_bound(p, n):
    lo, hi = BOUNDS[n]
    tol = 1e-6 * (hi - lo)
    return getattr(p, n) <= lo + tol or getattr(p, n) >= hi - tol


def main(dataset: str = "svla"):
    t0 = time.process_time()
    cfg = DATASETS[dataset]
    DATA, N_FIT, JOINTS = cfg["root"], cfg["n_fit"], cfg["joints"]
    if not DATA.exists():
        print("real data not found at %s; see README 'Real data' for the download command" % DATA)
        return 1
    DT = float(np.median(np.diff(load_lerobot_joint_log(DATA, 0)[0][0])))  # 1/30 s from timestamps
    start = np.array([[to_stored(qm[0] - qc[0]) for _, qc, qm in load_lerobot_joint_log(DATA, j)] for j in JOINTS])
    print("start offset measured-minus-commanded at frame 0, all %d episodes (stored units): %s" % (cfg["n_total"], ", ".join(
        "%s mean=%.2f max|.|=%.2f" % (JOINTS[j], start[i].mean(), np.abs(start[i]).max()) for i, j in enumerate(JOINTS))))
    print("dataset: %s; dt=%.6f s (median timestamp step); units: stored dataset units (unconfirmed; treated as degrees only for the rad conversion)" % (DATA, DT))
    print(GRIPPER_NOTE)
    print("fit: episodes 0-%d (%d); held-out: episodes %d-%d (%d)\n" % (
        N_FIT - 1, N_FIT, N_FIT, cfg["n_total"] - 1, cfg["n_total"] - N_FIT))

    rows, pooled = {}, {}
    fim_rows = {}
    for j, name in JOINTS.items():
        eps = load_lerobot_joint_log(DATA, j)
        tr, te = eps[:N_FIT], eps[N_FIT:]
        Qc_tr, M_tr = pad([c for _, c, _ in tr])
        Qm_tr, _ = pad([m for _, _, m in tr])
        Qc_te, M_te = pad([c for _, c, _ in te])
        Qm_te, _ = pad([m for _, _, m in te])

        p = fit(lumped(report.NOMINAL), Qc_tr, Qm_tr, FREE, BOUNDS, DT, mask=M_tr)
        pb = fit(lumped(report.NOMINAL), Qc_tr, Qm_tr, FREE_BIAS, BOUNDS, DT, mask=M_tr)

        def err(pred):  # masked held-out error, stored units
            return to_stored(pred - Qm_te)[M_te]

        errs = {
            "nominal": err(simulate(report.NOMINAL, Qc_te, DT)[0]),
            "fitted": err(simulate(p, Qc_te, DT)[0]),
            "fitted+bias": err(simulate(pb, Qc_te, DT)[0]),
            "state=action": to_stored(Qc_te - Qm_te)[M_te],
            # persistence uses the measured previous sample: a one-step reference, not a commanded->measured model
            "persistence": np.concatenate([to_stored(np.diff(m)) for _, _, m in te]),
        }
        rows[name] = {k: float(np.sqrt(np.mean(v ** 2))) for k, v in errs.items()}
        for k, v in errs.items():
            pooled.setdefault(k, []).append(v)
        rows[name]["fit"] = {n: getattr(p, n) for n in FREE}
        rows[name]["bias_fit"] = pb.bias
        rows[name]["at_bound"] = [n for n in FREE if hits_bound(p, n)]
        rows[name]["lag"], _ = estimate_lag([(c, m) for _, c, m in tr], max_lag=15)
        rows[name]["kd_kp"] = p.Kd / p.Kp  # unit-scale invariant: Kp, Kd scale together under a stored-unit change

        # identifiability: FIM of the training data at the fitted point vs a multisine of the same duration
        sig = float(np.std(simulate(p, Qc_tr, DT)[0][M_tr] - Qm_tr[M_tr])) or 1e-12

        def spectrum(Qref, mask):
            def predict(x):
                q = simulate(with_values(p, FREE, x), Qref, DT)[0]
                return q[mask] if mask is not None else q
            S = sensitivity_jacobian(predict, np.array([getattr(p, n) for n in FREE]))
            F = fisher_information(S, sig)
            off = np.abs(correlation_matrix(F) - np.eye(len(FREE)))
            spec = fim_spectrum(F)
            return spec["eigenvalues"], spec["condition_number"], float(off.max())

        n_tr = int(M_tr.sum())
        ms = multisine(n_tr * DT, DT, report.FIT_FREQS, seed=0, amp=0.5)
        fim_rows[name] = {"real": spectrum(Qc_tr, M_tr), "multisine": spectrum(ms, None)}

    print("held-out RMSE (stored dataset units, free-run, %d episodes), fitted params and bounds check" % (cfg["n_total"] - N_FIT))
    hdr = "%-14s %8s %8s %9s | %8s %8s %11s %12s %12s" % (
        "joint", "Kp", "Kd", "fric", "nominal", "fitted", "fit+bias", "state=action", "persistence")
    print(hdr)
    for name, r in rows.items():
        f = r["fit"]
        print("%-14s %8.3f %8.3f %9.3f | %8.3f %8.3f %11.3f %12.3f %12.3f%s" % (
            name, f["Kp"], f["Kd"], f["frictionloss"], r["nominal"], r["fitted"], r["fitted+bias"],
            r["state=action"], r["persistence"], "  AT BOUND: %s" % ",".join(r["at_bound"]) if r["at_bound"] else ""))
    P = {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in pooled.items()}
    print("%-14s %8s %8s %9s | %8.3f %8.3f %11.3f %12.3f %12.3f" % (
        "pooled", "", "", "", P["nominal"], P["fitted"], P["fitted+bias"],
        P["state=action"], P["persistence"]))
    print("dimensionless (unit-free): Kd/Kp [s], data lag [samples, argmin MSE over 0..15] and [ms]: %s" % "; ".join(
        "%s Kd/Kp=%.4f lag=%d (%.0f ms)" % (n, rows[n]["kd_kp"], rows[n]["lag"], 1000 * rows[n]["lag"] * DT) for n in rows))
    print("bias ablation (fit+bias, bias units rad/s^2 under the pi/180 assumption): %s" % ", ".join(
        "%s=%.3f" % (n, rows[n]["bias_fit"]) for n in rows))

    print("\nFIM on training data at fitted params (normalized, unit-free; params %s)" % ", ".join(FREE))
    for name, d in fim_rows.items():
        for kind in ("real", "multisine"):
            eig, cond, mc = d[kind]
            print("%-14s %-10s eig=%s cond=%.3g max|corr|=%.4f" % (
                name, kind, np.array2string(eig, precision=4), cond, mc))
    print("\nelapsed CPU: %.1f s" % (time.process_time() - t0))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="svla")
    sys.exit(main(ap.parse_args().dataset))
