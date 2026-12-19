"""Fit all six SO-101 joints on lerobot/svla_so101_pickplace in one command, then export and plot.

Protocol: episodes 0-34 fit, 35-49 held out, free-run from the commanded trajectory (as scripts/real_sysid.py).
The gripper is fitted too, but it is contact-affected (README), so it is shown separately and left out of the pooled row.
Writes build/exports/so101_lumped.{json,yaml}, build/exports/so101_lumped_mjcf/<joint>.xml (build/ is gitignored)
and assets/sim_vs_real_heldout.png. If mujoco is installed, also replays the exported MJCF on the held-out episodes.
Usage: .venv/bin/python scripts/fit_all_joints.py   (CPU only)
"""
import importlib.util
import pathlib
import sys

import matplotlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # run without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reality_bridge.sysid.adapters import load_lerobot_joint_log  # noqa: E402
from reality_bridge.sysid.export import mjcf_model, simulate_mjcf, to_dict, to_json, to_yaml  # noqa: E402
from reality_bridge.sysid.joints import SO101_JOINTS, fit_joint, rmse  # noqa: E402
from reality_bridge.sysid.plant import simulate  # noqa: E402
from reality_bridge.sysid.report import NOMINAL  # noqa: E402

DATA = ROOT / "data" / "svla_so101_pickplace"
EXPORTS = ROOT / "build" / "exports"
ASSETS = ROOT / "assets"
N_FIT, N_TOTAL = 35, 50
GRIPPER = "gripper"
DEG = 180.0 / np.pi  # errors printed in stored units, as in scripts/real_sysid.py


def main() -> int:
    if not DATA.exists():
        print("real data not found at %s; see README 'Real data' for the download command" % DATA)
        return 1
    logs = {name: load_lerobot_joint_log(DATA, j) for j, name in enumerate(SO101_JOINTS)}
    dt = float(np.median(np.diff(logs[SO101_JOINTS[0]][0][0])))
    res = {n: fit_joint(logs[n][:N_FIT], logs[n][N_FIT:], dt) for n in SO101_JOINTS}

    print("svla_so101_pickplace: fit episodes 0-%d, held-out %d-%d, dt=%.6f s; RMSE in stored units (unconfirmed deg)"
          % (N_FIT - 1, N_FIT, N_TOTAL - 1, dt))
    params = {n: res[n]["params"] for n in SO101_JOINTS}
    held = {n: logs[n][N_FIT:] for n in SO101_JOINTS}
    has_mj = importlib.util.find_spec("mujoco") is not None  # MJCF replay column needs mujoco

    def mjcf_err(name):
        # exported MJCF replayed on each held-out episode, residuals vs the measured trajectory (rad)
        xml = mjcf_model(name, params[name], dt)
        return np.concatenate([simulate_mjcf(xml, qc) - qm for _, qc, qm in held[name]])

    print("%-14s %8s %8s %9s | %9s %9s %9s %10s  %s" % (
        "joint", "Kp", "Kd", "fric", "nominal", "fitted", "mjcf", "reduction", "note"))

    def row(name, note=""):
        p, r = res[name]["params"], res[name]
        nom, fitted = rmse(r["err_nominal"]) * DEG, rmse(r["err_fitted"]) * DEG
        mj = "%9.3f" % (rmse(mjcf_err(name)) * DEG) if has_mj else "%9s" % "n/a"
        bound = "AT BOUND: %s" % ",".join(r["at_bound"]) if r["at_bound"] else ""
        print("%-14s %8.3f %8.3f %9.3f | %9.3f %9.3f %s %9.1f%%  %s" % (
            name, p.Kp, p.Kd, p.frictionloss, nom, fitted, mj, 100 * (1 - fitted / nom), " ".join(s for s in (note, bound) if s)))

    arm = [n for n in SO101_JOINTS if n != GRIPPER]
    for n in arm:
        row(n)
    arm_nom = rmse(np.concatenate([res[n]["err_nominal"] for n in arm])) * DEG
    arm_fit = rmse(np.concatenate([res[n]["err_fitted"] for n in arm])) * DEG
    arm_mj = "%9.3f" % (rmse(np.concatenate([mjcf_err(n) for n in arm])) * DEG) if has_mj else "%9s" % "n/a"
    print("%-14s %8s %8s %9s | %9.3f %9.3f %s %9.1f%%  pooled over the 5 arm joints" % (
        "arm pooled", "", "", "", arm_nom, arm_fit, arm_mj, 100 * (1 - arm_fit / arm_nom)))
    row(GRIPPER, "contact-affected (excluded from pooled)")

    (EXPORTS / "so101_lumped_mjcf").mkdir(parents=True, exist_ok=True)
    (EXPORTS / "so101_lumped.json").write_text(to_json(to_dict(params)))
    (EXPORTS / "so101_lumped.yaml").write_text(to_yaml(to_dict(params)))
    for n in SO101_JOINTS:
        (EXPORTS / "so101_lumped_mjcf" / ("%s.xml" % n)).write_text(mjcf_model(n, params[n], dt))

    # sim vs real: first held-out episode, free-run from the commanded trajectory
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
    for ax, n in zip(axes.ravel(), SO101_JOINTS):
        t, qc, qm = logs[n][N_FIT]
        ax.plot(t, DEG * qm, color="0.55", lw=1.2, label="real (measured)")
        ax.plot(t, DEG * qc, ":", color="0.2", lw=1, label="commanded")
        ax.plot(t, DEG * simulate(NOMINAL, qc, dt)[0], "--", lw=1, label="nominal sim")
        ax.plot(t, DEG * simulate(params[n], qc, dt)[0], lw=1.2, label="fitted sim")
        ax.set_title("%s (held-out episode %d)" % (n, N_FIT))
        ax.set_ylabel("stored units")
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "sim_vs_real_heldout.png", dpi=110)
    plt.close(fig)
    print("\nwrote: %s" % ", ".join(str(p) for p in [
        EXPORTS / "so101_lumped.json", EXPORTS / "so101_lumped.yaml", EXPORTS / "so101_lumped_mjcf",
        ASSETS / "sim_vs_real_heldout.png"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
