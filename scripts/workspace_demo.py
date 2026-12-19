"""Seeded workspace study: reach volume, bimanual mounting grid, camera placement, hand-eye noise sweep.

Usage: .venv/bin/python scripts/workspace_demo.py   (CPU, seed=0, numpy/scipy/matplotlib only)
Geometry is PLACEHOLDER_SO101_LIKE (not measured SO-101 dimensions); numbers describe that placeholder.
"""
import pathlib
import sys

import matplotlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reality_bridge.workspace import camera as cam_mod  # noqa: E402
from reality_bridge.workspace.pareto import non_dominated_ranks  # noqa: E402
from reality_bridge.workspace import handeye, mounting  # noqa: E402
from reality_bridge.workspace.reach import (  # noqa: E402
    PLACEHOLDER_SO101_LIKE as SPEC, fk_chain, occupancy, planar_chain, sample_joints, tool_points,
)

ASSETS = ROOT / "assets"
SEED = 0
N_REACH = 400_000
VOXEL = 0.01
LO, HI = np.array([-0.35, -0.35, -0.25]), np.array([0.35, 0.35, 0.45])
TASK_LO, TASK_HI, TASK_SHAPE = np.array([-0.10, 0.15, 0.00]), np.array([0.10, 0.35, 0.10]), (9, 9, 5)
DS = np.linspace(0.10, 0.50, 21)
PSIS = np.linspace(0.0, np.pi / 2, 19)  # 0 = arms face each other, pi/2 = both face the task box
K = dict(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
RADIUS, PER_LINK, POSTURES = 0.02, 6, 30
NAMED_CAMS = {
    "overhead": ((0.0, 0.25, 0.80), (0.0, 0.25, 0.05)),
    "side_left": ((-0.45, 0.10, 0.35), (0.0, 0.25, 0.05)),
    "front_low": ((0.0, -0.45, 0.25), (0.0, 0.25, 0.05)),
}
NOISE_LEVELS = [0.0, 0.1, 0.3, 1.0, 3.0]
N_MOTIONS, N_SEEDS = 20, 30


def rel(p):
    return str(pathlib.Path(p).relative_to(ROOT))


def reach_study(rng_seed):
    print("== reach (placeholder SO-101-like arm) ==")
    pts = tool_points(SPEC, N_REACH, rng_seed)
    grid = occupancy(pts, LO, HI, VOXEL)
    vol_l = grid.sum() * VOXEL**3 * 1e3
    q = sample_joints(SPEC, N_REACH, rng_seed)
    planar = planar_chain(SPEC.link_lengths, q[:, 1:])[:, -1]
    pgrid = occupancy(planar, LO[[0, 2]], HI[[0, 2]], VOXEL)
    print(f"3D reach volume: {vol_l:.2f} L  (voxel {VOXEL} m, {N_REACH} samples)")
    print(f"planar (r,z) reach area: {pgrid.sum() * VOXEL**2:.4f} m^2  (same voxel, sagittal plane)")
    return grid


def mount_study(grid):
    print("== bimanual mounting grid ==")
    task = mounting.box_points(TASK_LO, TASK_HI, TASK_SHAPE)
    mat = mounting.grid_search(grid, LO, HI, VOXEL, task, DS, PSIS)
    d, psi, best = mounting.best_mount(mat, DS, PSIS)
    left, right = mounting.rig_bases(d, psi)
    ov, lc, rc = mounting.evaluate_mount(grid, LO, HI, VOXEL, task, left, right)
    print(f"grid: {len(DS)} separations x {len(PSIS)} yaws, task points {len(task)}, voxel {VOXEL} m")
    print(f"best: d={d:.2f} m, psi={np.rad2deg(psi):.1f} deg, overlap={100 * best:.1f}% of task")
    print(f"at best: left-only coverage {100 * lc:.1f}%, right-only {100 * rc:.1f}%")
    print("psi is the yaw from the base-to-base line: 0 = arms face each other, 90 = both face the task")
    return task, mat, (d, psi, left, right)


def sensitivity_study():
    """Re-run the mount grid on other reach seeds and at 4x samples: the optimum is sample-limited."""
    print("== mount sensitivity (reach seed / sample count) ==")
    task = mounting.box_points(TASK_LO, TASK_HI, TASK_SHAPE)
    for n, seed in [(N_REACH, SEED + 1), (N_REACH, SEED + 2), (4 * N_REACH, SEED)]:
        grid = occupancy(tool_points(SPEC, n, seed), LO, HI, VOXEL)
        mat = mounting.grid_search(grid, LO, HI, VOXEL, task, DS, PSIS)
        d, psi, best = mounting.best_mount(mat, DS, PSIS)
        print(f"N={n} seed={seed}: best d={d:.2f} m, psi={np.rad2deg(psi):.1f} deg, overlap={100 * best:.1f}% | "
              f"d=0.10 over psi: {100 * mat[0].min():.1f}% to {100 * mat[0].max():.1f}%")


def camera_study(grid, mount):
    print("== camera placement ==")
    d, psi, left, right = mount
    task = mounting.box_points(TASK_LO, TASK_HI, TASK_SHAPE)
    q = sample_joints(SPEC, POSTURES, SEED + 1)
    sphere_sets = []
    for j in range(POSTURES):
        spheres = []
        for R, t in (left, right):
            world = fk_chain(SPEC, q[j : j + 1])[0] @ R.T + t
            spheres.append(cam_mod.capsule_spheres(world, PER_LINK))
        sphere_sets.append(np.concatenate(spheres))
    scores = {}
    for name, (pos, tgt) in NAMED_CAMS.items():
        cam = cam_mod.Camera(position=pos, target=tgt, **K)
        scores[name] = cam_mod.score_camera(cam, task, sphere_sets, RADIUS)
    ring = {}
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 16, endpoint=False)):
        pos = (0.6 * np.cos(ang), 0.25 + 0.6 * np.sin(ang), 0.45)
        ring[f"ring_{k:02d}"] = cam_mod.score_camera(cam_mod.Camera(pos, (0.0, 0.25, 0.05), **K), task, sphere_sets, RADIUS)
    best_ring = max(ring, key=lambda k: ring[k][0])
    for name, (c, px) in scores.items():
        open_c = cam_mod.score_camera(cam_mod.Camera(*NAMED_CAMS[name], **K), task, [np.empty((0, 3))], RADIUS)[0]
        print(f"{name:10s}: coverage {100 * c:.1f}% (in view, no occluders {100 * open_c:.1f}%), density {px:.3f} px/mm")
    print(f"best of 16-camera ring ({best_ring}): coverage {100 * ring[best_ring][0]:.1f}%")
    print(f"occluders: {POSTURES} postures x 2 arms x {3 * PER_LINK} spheres, radius {RADIUS} m")
    return scores, ring[best_ring][0]


def handeye_study():
    print("== hand-eye AX=XB (Park-Martin), synthetic, mean over seeds ==")
    rows = []
    for lvl in NOISE_LEVELS:
        errs = []
        for s in range(N_SEEDS):
            As, Bs, X = handeye.synthetic_pairs(N_MOTIONS, SEED + s, lvl, lvl)
            errs.append(handeye.pose_error(handeye.solve_park_martin(As, Bs), X))
        e = np.array(errs)
        rows.append((lvl, e[:, 0].mean(), e[:, 1].mean()))
        print(f"noise {lvl:4.1f} (deg, mm): rot err {e[:, 0].mean():.4f} deg, trans err {e[:, 1].mean():.4f} mm")
    return rows


def plot_overlap(task, mat, d, psi, left, right, grid):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    im = ax[0].imshow(100 * mat, origin="lower", aspect="auto", extent=[np.rad2deg(PSIS[0]), np.rad2deg(PSIS[-1]), DS[0], DS[-1]], cmap="viridis")
    ax[0].plot(np.rad2deg(psi), d, "r*", ms=14)
    ax[0].set(xlabel="yaw from base-to-base line psi (deg): 0 = face each other, 90 = both face task", ylabel="base separation d (m)", title="Bimanual task overlap (%)")
    fig.colorbar(im, ax=ax[0])
    lm = mounting.reachable_mask(grid, LO, HI, VOXEL, left, task)
    rm = mounting.reachable_mask(grid, LO, HI, VOXEL, right, task)
    cls = np.where(lm & rm, 0, np.where(lm, 1, np.where(rm, 2, 3)))
    colors = np.array(["#2a9d8f", "#e76f51", "#264653", "#bbbbbb"])
    ax[1].scatter(task[:, 0], task[:, 1], c=colors[cls], s=18)
    ax[1].scatter([left[1][0], right[1][0]], [0, 0], marker="s", c="k", s=60)
    ax[1].set(xlabel="x (m)", ylabel="y (m)", title="Top-down at best mount\nteal both, orange left, navy right, grey none", aspect="equal")
    fig.tight_layout()
    fig.savefig(ASSETS / "workspace_overlap.png", dpi=120)
    plt.close(fig)


def plot_cameras(scores, best_ring):
    names = list(scores) + ["best_ring"]
    vals = [100 * scores[n][0] for n in scores] + [100 * best_ring]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, vals, color=["#264653"] * len(scores) + ["#2a9d8f"])
    ax.set(ylabel="task coverage, visible and unoccluded (%)", ylim=(0, 100), title="Camera placement, occluded by placeholder arms")
    fig.tight_layout()
    fig.savefig(ASSETS / "workspace_camera_occlusion.png", dpi=120)
    plt.close(fig)


def plot_handeye(rows):
    lv = [r[0] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(lv, [r[1] for r in rows], "o-")
    ax[0].set(xlabel="pose noise level (deg and mm, std)", ylabel="rotation error (deg)", title="AX=XB rotation error")
    ax[1].plot(lv, [r[2] for r in rows], "o-", color="#e76f51")
    ax[1].set(xlabel="pose noise level (deg and mm, std)", ylabel="translation error (mm)", title="AX=XB translation error")
    fig.tight_layout()
    fig.savefig(ASSETS / "workspace_hand_eye_error.png", dpi=120)
    plt.close(fig)


def pareto_study():
    """Pareto front over (task overlap, rig reach volume) at 400k and 1.6M reach samples.

    Front membership is compared across the two sample counts; if the sets differ, the front is sample-limited.
    """
    print("== mount Pareto front: maximize task overlap and rig reach volume (union of both arms, world box) ==")
    task = mounting.box_points(TASK_LO, TASK_HI, TASK_SHAPE)
    world = mounting.box_points(LO, HI, np.round((HI - LO) / 0.02).astype(int) + 1)
    fronts = {}
    for n in (N_REACH, 4 * N_REACH):
        grid = occupancy(tool_points(SPEC, n, SEED), LO, HI, VOXEL)
        ov, un = mounting.rig_objectives(grid, LO, HI, VOXEL, task, world, DS, PSIS)
        flat = np.stack([ov.ravel(), un.ravel()], axis=1)
        front = np.flatnonzero(non_dominated_ranks(flat) == 0)
        fronts[n] = set(front.tolist())
        print(f"N={n}: front {len(front)} of {len(flat)} mounts (world grid {len(world)} points, voxel 0.02 m)")
        for k in front[np.argsort(-flat[front, 1])]:
            i, j = np.unravel_index(k, ov.shape)
            print(f"  d={DS[i]:.2f} m psi={np.rad2deg(PSIS[j]):5.1f} deg overlap={100 * ov[i, j]:5.1f}% reach volume={1000 * un[i, j]:6.1f} L")
    same = fronts[N_REACH] == fronts[4 * N_REACH]
    print(f"front identical at {N_REACH} and {4 * N_REACH} samples: {same}" + ("" if same else " (sample-limited, do not report as converged)"))


def main():
    ASSETS.mkdir(exist_ok=True)
    grid = reach_study(SEED)
    task, mat, mount = mount_study(grid)
    sensitivity_study()
    scores, best_ring = camera_study(grid, mount)
    rows = handeye_study()
    plot_overlap(task, mat, mount[0], mount[1], mount[2], mount[3], grid)
    plot_cameras(scores, best_ring)
    plot_handeye(rows)
    for f in ("workspace_overlap.png", "workspace_camera_occlusion.png", "workspace_hand_eye_error.png"):
        print("wrote", rel(ASSETS / f))
    pareto_study()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
