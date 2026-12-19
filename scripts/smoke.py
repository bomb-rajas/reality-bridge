"""End-to-end smoke run: synthetic sysid study, metric toy example, and figure export.

Usage: .venv/bin/python scripts/smoke.py   (device=cpu, seed=0, expected runtime well under 60 s)
"""
import pathlib
import sys

import matplotlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # run without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reality_bridge.arena.metrics import elo_ratings, mcnemar_exact, mmrv, spearman, wilson_ci  # noqa: E402
from reality_bridge.sysid import report  # noqa: E402
from reality_bridge.sysid.plant import simulate  # noqa: E402

ASSETS = ROOT / "assets"
SEED = 0


def main() -> int:
    ASSETS.mkdir(exist_ok=True)
    print("== sysid: synthetic pseudo-real plant ==")
    out = report.run(seed=SEED, verbose=True)
    arrs = out["_arrays"]

    # held-out overlay: measured vs before/after prediction for each held-out trajectory
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
    for ax, k in zip(axes, arrs["held"]):
        ref = arrs["held"][k]
        t = np.arange(len(ref)) * report.DT
        ax.plot(t, arrs["held_meas"][k], color="0.6", lw=0.8, label="pseudo-real measured (noisy)")
        ax.plot(t, simulate(report.NOMINAL, ref, report.DT)[0], "--", label="nominal (before)")
        ax.plot(t, simulate(arrs["identified"], ref, report.DT)[0], label="identified (after)")
        ax.set_title("held-out: %s" % k)
        ax.set_ylabel("q (rad)")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(ASSETS / "sysid_heldout_overlay.png", dpi=110)
    plt.close(fig)

    # before/after RMSE bars
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = list(out["rmse_before"])
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [out["rmse_before"][k] for k in keys], 0.4, label="before (nominal)")
    ax.bar(x + 0.2, [out["rmse_after"][k] for k in keys], 0.4, label="after (identified)")
    ax.set_xticks(x, keys)
    ax.set_ylabel("position RMSE (rad)")
    ax.set_title("held-out RMSE, synthetic pseudo-real plant")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "sysid_before_after.png", dpi=110)
    plt.close(fig)

    print("\n== arena metrics: toy example ==")
    lo, hi = wilson_ci(50, 100)
    print("wilson_ci(50,100) = (%.4f, %.4f)" % (lo, hi))
    sim = [0.31, 0.45, 0.62, 0.70]
    real = [0.52, 0.20, 0.55, 0.80]
    print("mmrv(sim, real) = %.4f" % mmrv(sim, real))
    print("spearman(sim, real) = %.4f" % spearman(sim, real))
    print("mcnemar_exact(7, 2) = %.4f" % mcnemar_exact(7, 2))
    matches = [("pi0", "pi1", 1.0)] * 6 + [("pi1", "pi0", 1.0)] * 2 + [("pi1", "pi2", 1.0)] * 5 + [("pi2", "pi1", 1.0)] * 3
    matches += [("pi0", "pi2", 1.0)] * 7 + [("pi2", "pi0", 1.0)] * 1
    elo = elo_ratings(matches, n_boot=100, seed=SEED)
    for name in sorted(elo, key=lambda n: -elo[n][0]):
        print("elo %s = %.1f [%.1f, %.1f]" % (name, *elo[name]))

    # asserts: only what is true in this run
    red = min(out["reduction_pct"].values())
    red_mis = min(out["mismatch"]["reduction_pct"].values())
    assert red >= 50.0, "held-out RMSE reduction below 50%%: %s" % out["reduction_pct"]
    assert red_mis >= 50.0, "held-out RMSE reduction under mismatch below 50%%: %s" % out["mismatch"]["reduction_pct"]
    ms_eig = out["excitation"]["multisine"]["min_eig"]
    ramp_eig = out["excitation"]["ramp"]["min_eig"]
    assert ms_eig > ramp_eig, (ms_eig, ramp_eig)
    assert lo < 0.5 < hi
    assert sorted(elo, key=lambda n: -elo[n][0])[0] == "pi0"
    print("\nassertions passed: min held-out RMSE reduction = %.1f%% (>= 50%%; under mismatch %.1f%%); "
          "multisine min FIM eigenvalue %.4g > ramp %.4g" % (red, red_mis, ms_eig, ramp_eig))
    return 0


if __name__ == "__main__":
    sys.exit(main())
