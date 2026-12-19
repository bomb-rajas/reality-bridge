# RealityBridge

System identification with identifiability diagnostics, plus a policy evaluation arena with Wilson CIs, rank-agreement metrics and Elo; Phase A is a numpy/scipy joint-plant slice running on CPU, with no hardware results.

```mermaid
flowchart LR
  subgraph implemented [Implemented, tested]
    plant[sysid.plant] --> fit[sysid.fit]
    exc[sysid.excitation] --> fit
    fit --> idf[sysid.identifiability]
    fit --> rep[sysid.report]
    fit --> unc[sysid.uncertainty: DE, multistart, bootstrap]
    met[arena.metrics: Wilson, bootstrap, Pearson, Elo, McNemar]
    reach[workspace.reach] --> mnt[workspace.mounting]
    reach --> man[workspace.manipulability: Yoshikawa]
    mnt --> par[workspace.pareto]
    cam[workspace.camera]
    hand[workspace.handeye]
  end
  subgraph synthetic [Synthetic MuJoCo check, optional extra sim]
    mjj[sysid.mj_joint] --> arena1[arena.one_dof]
    arena1 --> blind[arena.blind: seeded labels, unblinding, Elo, McNemar]
    met --> blind
  end
  subgraph joints [Multi-joint driver, svla]
    jf[sysid.joints.fit_joint] --> exp[sysid.export: MJCF, JSON, YAML]
    jf --> plot[assets/sim_vs_real_heldout.png]
  end
  subgraph planned [Planned]
    suite[MuJoCo task suite and domain-shift twins]
    fail[failure taxonomy, regression diff report]
  end
```

## Quickstart

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,sim]' && .venv/bin/python -m pytest -q && .venv/bin/python scripts/smoke.py
```

The `sim` extra (`mujoco>=3`) is needed only by `sysid/mj_joint.py`, `scripts/sim_arena.py` and their tests; those tests skip if mujoco is missing.

`pyproject.toml` sets `pythonpath = ["src"]` for pytest. `scripts/smoke.py` prepends `src/` to `sys.path` when it is not already there.

## Feature checklist

Status: **done** = code and a passing test (or smoke assertion) exist; **partial** = code exists without a dedicated test; **planned** = not implemented.

sysid
- [x] Parametric PD joint plant: Coulomb friction, viscous damping, armature, Kp/Kd, torque bias, command delay, friction smoothing width (`sysid/plant.py`; tests: static bias offset, vectorized joints, command delay, lumped-map trajectory equivalence)
- [x] Lumped canonical form `plant.lumped` (inertia=1, armature=0, damping=0; Kp/I, (Kd+damping)/I, bias/I, frictionloss/I) (tests: lumped-map equivalence, scaled-parameter equivalence)
- [x] Persistent-excitation multisine (`sysid/excitation.py`; seeded determinism test)
- [partial] Chirp and step held-out trajectories (`chirp_ref`, `steps`; exercised by smoke, no unit test)
- [x] Local bounded least-squares identification, `scipy.optimize.least_squares` trf, over the lumped parameters (`sysid/fit.py`; noise-free and noisy lumped recovery tests)
- [x] Global differential-evolution optimizer (`fit_de`, vectorized over candidates; tests: recovery of known parameters, seed determinism, batch cost equals `sse`, finite cost for diverged parameters)
- [x] Multi-start local fit (`fit_multistart`; test: returns the lowest-SSE run)
- [x] Episode-level bootstrap CIs on fitted parameters, svla only (`uncertainty.episode_bootstrap`, `percentile_ci`; tests for shape, seed determinism, normal-quantile CI)
- [x] Lag estimator, argmin MSE over candidate sample lags (`sysid/lag.py`; test)
- [x] MuJoCo 1-DoF joint generated from PlantParams (`sysid/mj_joint.py`; tests: XML tokens, exact match with damping=0, bounded gap with damping, friction parity, determinism)
- [x] Finite-difference sensitivity Jacobian, FIM eigen-spectrum with condition number and smallest-eigenvalue direction, correlation matrix, Cramér-Rao std over identifiable directions, rank-deficiency flags (`sysid/identifiability.py`; tests: collinear pair flagged, armature degeneracy flagged, well-conditioned set not flagged, CR excludes dropped direction)
- [x] Held-out before/after report on a synthetic pseudo-real plant, noise-only and with model mismatch (`sysid/report.py`; smoke assertions, same-seed determinism test)
- [x] Excitation phase search: 16 candidate multisine phase seeds, pick the one maximizing the min normalized FIM eigenvalue at the nominal prior on the training excitation (`sysid/report.py:design_scores`, `design_seed`; test: chosen seed is the argmax over candidates). Frequencies are fixed; only phases are searched. No held-out or truth data is used
- [ ] Bootstrap CIs on held-out error (not built)
- [x] Exporters: standalone MJCF model per joint (`sysid/export.py:mjcf_model`; tests: identified values present, replay of the exported MJCF in MuJoCo matches `mj_joint.simulate_mj` to 1e-12 on a synthetic trajectory; the real-data replay is in the six-joint section), JSON and plain YAML (`to_dict`, `to_json`, `to_yaml`; tests: exact YAML text, JSON round trip). Not done: an simulator-specific SysID schema, and no external importer has read these files
- [x] Multi-joint fit driver: all six SO-101 joints in one command with a summary table (`scripts/fit_all_joints.py`, `sysid/joints.py`; tests: synthetic lumped recovery within 3%, held-out improvement, real arm-joint held-out improvement when data is present)
- [x] Sim-vs-real trajectory plot on a held-out episode, six joints (`assets/sim_vs_real_heldout.png`, written by `scripts/fit_all_joints.py`; visual check only, no pixel test)
- [partial] Log adapter: LeRobot parquet only (`adapters.load_lerobot_joint_log`); no CSV, MCAP or other-robot loader

workspace
- [partial] Symmetric two-arm rig, separation d and yaw psi from the base-to-base line (0 = arms face each other, 90 = both face the task) only; no pedestal height, tilt or fore-aft offset (`workspace/mounting.py`; tests: far-apart arms give 0%, identical arms equal single-arm coverage, grid best is at least every entry)
- [partial] Placeholder pitch-plus-pan arm FK returning all joint origins, joint sampling, voxel occupancy (`workspace/reach.py`; tests: zero-pitch position, two-link annulus, Monte Carlo area within 3%, 3D reach bound, seed determinism). Finite-difference Jacobian (see manipulability below); no damped least-squares IK
- [partial] Task-box overlap fraction on a reach grid (`workspace/mounting.py`); the value is sample-limited (see the measured section). No isotropy index, no capsule self-collision
- [partial] Pinhole visibility and sphere-approximated arm occlusion, scored over sampled postures (`workspace/camera.py`; tests: behind-camera, on-axis, straddling and shifted capsule, empty-scene coverage). No wrist or handover cameras, no ablation beyond the demo ring
- [x] AX=XB hand-eye calibration, Park-Martin (`workspace/handeye.py`, not Tsai-Lenz; tests: zero-noise recovery, output is a rigid transform, error grows with noise on a seed mean). Synthetic data only
- [x] Pareto front (non-dominated sort) over mounting parameters, maximizing task overlap and rig reach volume (`workspace/pareto.py`, `mounting.rig_objectives`, `scripts/workspace_demo.py:pareto_study`; tests: hand-built front, duplicate points, layered ranks). The front is sample-limited, see the Pareto section
- [x] Yoshikawa manipulability w = sqrt(det(J J^T)), J by central differences of the tool tip (`workspace/manipulability.py`; tests: 2-link planar identity w = l1·l2·|sin q2| to 1e-8, pan scaling, w ~ 0 at full extension). Tested on the planar chain only; no manipulability numbers are reported

arena
- [x] Wilson score interval (`arena/metrics.py`; known-value test, 50/100 gives (0.4038, 0.5962); rejects k outside [0, n] and n <= 0 with ValueError)
- [x] Bradley-Terry / Elo fit with percentile bootstrap CI (`elo_ratings`; winner-ranks-first, draws-only symmetry, win-with-draws ordering, seed determinism tests)
- [x] Spearman rank correlation (`spearman`; tests)
- [x] MMRV, SIMPLER-style mean maximum rank violation (`mmrv`; identical-ranking, swapped-pair, sim-tie and real-tie tests)
- [x] Exact McNemar test (`mcnemar_exact`; known-value test and equality with `scipy.stats.binomtest(2, 9).pvalue`)
- [x] Pearson correlation (`arena/metrics.py:pearson`; tests: perfect +1 and -1, known value 0.8)
- [partial] One-DoF MuJoCo reach arena with 5 open-loop reference policies (`arena/one_dof.py`; synthetic). No task suite, no domain-shift twins, no Policy protocol
- [x] Wilson CIs on success rates in the synthetic arena (`scripts/sim_arena.py`)
- [x] Percentile bootstrap CI for success rates (`arena/metrics.py:bootstrap_success_ci`; tests: contains the rate, seed determinism, all-success gives zero width). The zero width at 40/40 is why Wilson is still reported
- [x] Blind randomized A/B protocol (`arena/blind.py`: seeded shuffle to labels P0..P4, results keyed by label, names attached only at unblinding; tests: labels contain no policy name, unblinded counts equal `run_arena`, seeded mapping is reproducible). Wired into `scripts/sim_arena.py`
- [ ] Failure taxonomy (not built)
- [ ] Regression diff report (not built)

## Optimizer study (synthetic and svla)

Command: `.venv/bin/python scripts/basin_ci.py --seeds 12 --boot 100` (CPU). Part A is the synthetic pseudo-real plant (`report.PSEUDO_REAL`, measurement noise sigma 0.002 rad). Part B is svla, fit episodes 0-34, units as stored (unconfirmed). The reference is differential evolution followed by a local polish. "Same basin" means the SSE is within 1e-3 relative of the reference and every parameter is within 5% relative of it.

Output, copied from that run:

```
== A. SYNTHETIC pseudo-real plant (report.PSEUDO_REAL, sigma=0.002 rad), 12 data seeds ==
seed  0  ref SSE=0.01189  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.529%
seed  1  ref SSE=0.01203  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.410%
seed  2  ref SSE=0.01211  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.574%
seed  3  ref SSE=0.0118  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.262%
seed  4  ref SSE=0.01192  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=1.006%
seed  5  ref SSE=0.01215  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.252%
seed  6  ref SSE=0.01181  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=1.102%
seed  7  ref SSE=0.01253  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=1.025%
seed  8  ref SSE=0.01227  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.091%
seed  9  ref SSE=0.01192  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.065%
seed 10  ref SSE=0.01226  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.054%
seed 11  ref SSE=0.0118  local same-basin cost=True param=True  random starts cost-ok 8/8  max rel err of ref vs truth=0.368%
SUMMARY A: fixed single start (nominal) same-basin: cost 12/12, params 12/12; random single starts: cost 96/96, params 96/96

== B. REAL svla_so101_pickplace, fit episodes 0-34, units unconfirmed (stored units -> rad by pi/180) ==
shoulder_pan   ref (DE+polish) Kp=102.233 Kd=13.068 fric=0.3351 SSE=0.411 | fixed start same-basin cost=True param=True | random cost-ok 7/8 param-ok 7/8 (8 s)
   shoulder_pan Kp           est=  102.2326  boot95%=[  101.1498,   103.2765] halfwidth=    1.0634  CR 1.96*std=    0.6125  ratio=  1.74  bootstrap sd=0.5100
   shoulder_pan Kd           est=   13.0678  boot95%=[   12.9602,    13.1651] halfwidth=    0.1025  CR 1.96*std=    0.0824  ratio=  1.24  bootstrap sd=0.0542
   shoulder_pan frictionloss est=    0.3351  boot95%=[    0.2985,     0.3797] halfwidth=    0.0406  CR 1.96*std=    0.0349  ratio=  1.16  bootstrap sd=0.0221
shoulder_lift  ref (DE+polish) Kp=93.757 Kd=11.677 fric=0.8465 SSE=3.429 | fixed start same-basin cost=True param=True | random cost-ok 8/8 param-ok 8/8 (7 s)
   shoulder_lift Kp           est=   93.7567  boot95%=[   92.0978,    95.7926] halfwidth=    1.8474  CR 1.96*std=    0.8032  ratio=  2.30  bootstrap sd=0.9678
   shoulder_lift Kd           est=   11.6774  boot95%=[   11.5533,    11.8294] halfwidth=    0.1381  CR 1.96*std=    0.1085  ratio=  1.27  bootstrap sd=0.0807
   shoulder_lift frictionloss est=    0.8465  boot95%=[    0.6414,     1.1277] halfwidth=    0.2431  CR 1.96*std=    0.0660  ratio=  3.68  bootstrap sd=0.1326
elbow_flex     ref (DE+polish) Kp=116.684 Kd=13.383 fric=4.4149 SSE=8.862 | fixed start same-basin cost=False param=True | random cost-ok 3/8 param-ok 4/8 (13 s)
   elbow_flex   Kp           est=  116.6842  boot95%=[  113.1988,   123.0950] halfwidth=    4.9481  CR 1.96*std=    0.0303  ratio=163.08  bootstrap sd=2.5678
   elbow_flex   Kd           est=   13.3829  boot95%=[   12.7502,    14.1352] halfwidth=    0.6925  CR 1.96*std=    0.0043  ratio=162.68  bootstrap sd=0.3673
   elbow_flex   frictionloss est=    4.4149  boot95%=[    4.2847,     4.8147] halfwidth=    0.2650  CR 1.96*std=    0.0002  ratio=1643.80  bootstrap sd=0.1418
wrist_flex     ref (DE+polish) Kp=116.730 Kd=13.993 fric=1.0538 SSE=0.3638 | fixed start same-basin cost=True param=True | random cost-ok 7/8 param-ok 7/8 (24 s)
   wrist_flex   Kp           est=  116.7297  boot95%=[  115.7997,   117.8243] halfwidth=    1.0123  CR 1.96*std=    0.7590  ratio=  1.33  bootstrap sd=0.5617
   wrist_flex   Kd           est=   13.9927  boot95%=[   13.8268,    14.1090] halfwidth=    0.1411  CR 1.96*std=    0.1027  ratio=  1.37  bootstrap sd=0.0705
   wrist_flex   frictionloss est=    1.0538  boot95%=[    0.9593,     1.1761] halfwidth=    0.1084  CR 1.96*std=    0.0455  ratio=  2.38  bootstrap sd=0.0646
wrist_roll     ref (DE+polish) Kp=107.340 Kd=13.516 fric=0.2255 SSE=0.1092 | fixed start same-basin cost=True param=True | random cost-ok 8/8 param-ok 8/8 (8 s)
   wrist_roll   Kp           est=  107.3400  boot95%=[  106.4710,   108.6660] halfwidth=    1.0975  CR 1.96*std=    0.8144  ratio=  1.35  bootstrap sd=0.5767
   wrist_roll   Kd           est=   13.5161  boot95%=[   13.4150,    13.5919] halfwidth=    0.0885  CR 1.96*std=    0.1120  ratio=  0.79  bootstrap sd=0.0459
   wrist_roll   frictionloss est=    0.2255  boot95%=[    0.1932,     0.2699] halfwidth=    0.0384  CR 1.96*std=    0.0246  ratio=  1.56  bootstrap sd=0.0195
SUMMARY B: fixed single start (nominal) same-basin: cost 4/5, params 5/5; random single starts: cost 33/40, params 34/40
```

Reading the numbers:
- **Synthetic basin.** On the pseudo-real plant, a single local start from the nominal parameters lands in the reference basin in 12 of 12 data seeds. Eight random starts per seed also all land in it (96 of 96). The reference is within 0.05% to 1.1% (max relative error) of the true lumped values. This is the easy case: the lumped problem is well posed here.
- **Real svla basin.** Local single starts from the nominal parameters match the reference on 4 of 5 joints; elbow_flex does not (its cost is higher, so the local fit stops at a worse minimum). Random single starts are not reliable on real data: 33 of 40 reach the reference cost and 34 of 40 the reference parameters. Global DE with polish is therefore needed on real logs.
- **Bootstrap vs Cramér-Rao.** The "ratio" is the bootstrap 95% half-width divided by 1.96 times the FIM Cramér-Rao std (noise sigma = residual std, white-noise assumption). On shoulder_pan, shoulder_lift and wrist_flex the bootstrap intervals are 1.2 to 3.7 times wider than the CR prediction; on wrist_roll Kd it is 0.79 times. On elbow_flex the bootstrap is 160 to 1600 times wider. That gap means the residuals are not white and the model is misspecified there (gravity and other unmodelled terms, per the bias ablation in the real-data section). The CR number is therefore an optimistic bound for this data, not a calibrated uncertainty. I did not investigate the elbow cause further.
- **Scope of the bootstrap.** B = 100 resamples of the 35 fit episodes, refits warm-started at the reference. Koch has no bootstrap run.

## Second arm: koch_pick_place_1_lego

Command: `.venv/bin/python scripts/real_sysid.py --dataset koch`. Same protocol as svla (lumped fit, free run, held-out episodes). The robot type is not recorded, and motor_5 (gripper) is excluded by the same argument as svla; that exclusion is assumed, not checked. Units are unconfirmed.

Output, copied from that run (absolute path shortened):

```
start offset measured-minus-commanded at frame 0, all 102 episodes (stored units): motor_0 mean=-0.04 max|.|=3.87, motor_1 mean=-2.52 max|.|=3.25, motor_2 mean=2.96 max|.|=3.78, motor_3 mean=1.37 max|.|=4.48, motor_4 mean=0.06 max|.|=0.70
dataset: ../datasets/koch_pick_place_1_lego; dt=0.033333 s (median timestamp step); units: stored dataset units (unconfirmed; treated as degrees only for the rad conversion)
gripper (index 5) excluded: when grasping, the object blocks the follower, so measured != commanded regardless of the plant, and there is no contact or current signal
fit: episodes 0-70 (71); held-out: episodes 71-101 (31)

held-out RMSE (stored dataset units, free-run, 31 episodes), fitted params and bounds check
joint                Kp       Kd      fric |  nominal   fitted    fit+bias state=action  persistence
motor_0         322.764   22.516     1.621 |    3.024    0.207       0.206        2.451        1.093
motor_1         212.007   16.644     2.774 |    2.443    1.832       1.090        2.725        0.676
motor_2         429.149   24.448     3.877 |    4.364    2.279       1.996        3.217        1.138
motor_3         175.723   15.783     5.737 |    3.547    1.774       1.578        4.399        1.109
motor_4         226.060   21.194     2.730 |    2.547    0.373       0.353        3.321        1.066
pooled                                     |    3.263    1.541       1.251        3.291        1.031
dimensionless (unit-free): Kd/Kp [s], data lag [samples, argmin MSE over 0..15] and [ms]: motor_0 Kd/Kp=0.0698 lag=2 (67 ms); motor_1 Kd/Kp=0.0785 lag=3 (100 ms); motor_2 Kd/Kp=0.0570 lag=2 (67 ms); motor_3 Kd/Kp=0.0898 lag=3 (100 ms); motor_4 Kd/Kp=0.0938 lag=3 (100 ms)
bias ablation (fit+bias, bias units rad/s^2 under the pi/180 assumption): motor_0=0.112, motor_1=-6.429, motor_2=-5.603, motor_3=3.818, motor_4=-0.982

FIM on training data at fitted params (normalized, unit-free; params Kp, Kd, frictionloss)
motor_0        real       eig=[0.0053 0.3342 2.6605] cond=502 max|corr|=0.9881
motor_0        multisine  eig=[0.0775 0.2241 2.6984] cond=34.8 max|corr|=0.7303
motor_1        real       eig=[2.5369e-04 2.9706e-02 2.9700e+00] cond=1.17e+04 max|corr|=0.9941
motor_1        multisine  eig=[0.0806 0.2696 2.6498] cond=32.9 max|corr|=0.7924
motor_2        real       eig=[2.5015e-04 2.2930e-02 2.9768e+00] cond=1.19e+04 max|corr|=0.9927
motor_2        multisine  eig=[0.0869 0.202  2.7111] cond=31.2 max|corr|=0.6425
motor_3        real       eig=[0.0196 0.54   2.4403] cond=124 max|corr|=0.9666
motor_3        multisine  eig=[0.0839 0.2642 2.6519] cond=31.6 max|corr|=0.7638
motor_4        real       eig=[0.0201 0.5331 2.4468] cond=122 max|corr|=0.9696
motor_4        multisine  eig=[0.0865 0.1873 2.7262] cond=31.5 max|corr|=0.6550

elapsed CPU: 13.0 s
```

Cross-arm comparison (dimensionless only; Kd/Kp is unit-free because scaling q scales Kp and Kd equally, and lag is in samples):
- Kd/Kp is 0.113 to 0.128 s on svla and 0.057 to 0.094 s on koch. The koch values are lower on every joint.
- Data lag is 4 samples (133 ms) on all five svla joints and 2 to 3 samples (67 to 100 ms) on koch.
- Held-out pooled RMSE (stored units): svla fitted 0.990, koch fitted 1.541. Against persistence: svla 1.370, koch 1.031. Koch's fitted plant is worse than persistence pooled and on motor_1 to motor_3; the fitted plant is better only on motor_0 and motor_4. The two datasets were not generated by the same controller, so these are not directly comparable and no claim of arm-independence is made.
- Real-data conditioning is worse on koch: motor_1 and motor_2 have FIM condition numbers near 1.2e4 (the multisine gives about 33). Their smallest eigenvalues are about 2.5e-4, so Kp and Kd are nearly collinear in the teleop data there.

## Real data (svla)

Source: [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), license apache-2.0. 50 teleoperation episodes, 11939 frames, 30 fps, 6 joints. Columns used: `action` (commanded joint target, leader arm) and `observation.state` (measured follower position). The dataset is gitignored under `data/`.

Command: `.venv/bin/python scripts/real_sysid.py --dataset svla` (CPU, 2.4 s of CPU time in the run below). Loader: `reality_bridge.sysid.adapters.load_lerobot_joint_log`.

Output, copied from that run (absolute path shortened):

```
start offset measured-minus-commanded at frame 0, all 50 episodes (stored units): shoulder_pan mean=0.23 max|.|=7.28, shoulder_lift mean=0.47 max|.|=0.83, elbow_flex mean=-0.56 max|.|=0.89, wrist_flex mean=-0.10 max|.|=0.58, wrist_roll mean=-0.21 max|.|=2.93
dataset: data/svla_so101_pickplace; dt=0.033333 s (median timestamp step); units: stored dataset units (unconfirmed; treated as degrees only for the rad conversion)
gripper (index 5) excluded: when grasping, the object blocks the follower, so measured != commanded regardless of the plant, and there is no contact or current signal
fit: episodes 0-34 (35); held-out: episodes 35-49 (15)

held-out RMSE (stored dataset units, free-run, 15 episodes), fitted params and bounds check
joint                Kp       Kd      fric |  nominal   fitted    fit+bias state=action  persistence
shoulder_pan    102.233   13.068     0.335 |    3.961    0.388       0.385        7.969        2.012
shoulder_lift    93.756   11.677     0.846 |    3.842    1.017       0.664        5.976        1.504
elbow_flex      116.442   13.133     4.582 |    3.965    1.871       1.231        5.280        1.152
wrist_flex      116.730   13.993     1.054 |    3.198    0.392       0.395        3.620        0.935
wrist_roll      107.340   13.516     0.225 |    2.043    0.256       0.255        3.701        0.932
pooled                                     |    3.481    0.990       0.682        5.548        1.370
dimensionless (unit-free): Kd/Kp [s], data lag [samples, argmin MSE over 0..15] and [ms]: shoulder_pan Kd/Kp=0.1278 lag=4 (133 ms); shoulder_lift Kd/Kp=0.1245 lag=4 (133 ms); elbow_flex Kd/Kp=0.1128 lag=4 (133 ms); wrist_flex Kd/Kp=0.1199 lag=4 (133 ms); wrist_roll Kd/Kp=0.1259 lag=4 (133 ms)
bias ablation (fit+bias, bias units rad/s^2 under the pi/180 assumption): shoulder_pan=-0.035, shoulder_lift=1.456, elbow_flex=3.510, wrist_flex=0.171, wrist_roll=-0.052

FIM on training data at fitted params (normalized, unit-free; params Kp, Kd, frictionloss)
shoulder_pan   real       eig=[0.029  0.2922 2.6787] cond=92.2 max|corr|=0.9284
shoulder_pan   multisine  eig=[0.0774 0.3212 2.6014] cond=33.6 max|corr|=0.8215
shoulder_lift  real       eig=[0.0545 0.2945 2.651 ] cond=48.6 max|corr|=0.8694
shoulder_lift  multisine  eig=[0.0849 0.3348 2.5802] cond=30.4 max|corr|=0.8162
elbow_flex     real       eig=[2.7064e-03 1.3821e-01 2.8591e+00] cond=1.06e+03 max|corr|=0.9863
elbow_flex     multisine  eig=[0.1062 0.2406 2.6532] cond=25 max|corr|=0.7063
wrist_flex     real       eig=[0.0528 0.2283 2.7189] cond=51.5 max|corr|=0.8424
wrist_flex     multisine  eig=[0.09   0.2841 2.6259] cond=29.2 max|corr|=0.7722
wrist_roll     real       eig=[0.0311 0.2252 2.7437] cond=88.4 max|corr|=0.9037
wrist_roll     multisine  eig=[0.0779 0.308  2.6141] cond=33.5 max|corr|=0.8150

elapsed CPU: 2.4 s
```

Reading the numbers (svla):
- **Fitted vs baselines.** On held-out episodes the fitted free-run plant beats `state=action` on every joint (pooled 0.990 vs 5.548, stored units) and beats the one-step persistence reference pooled (0.990 vs 1.370). It also beats the nominal parameters (pooled 3.481). Against persistence, elbow_flex is worse (1.871 vs 1.152; fit+bias 1.231). `persistence` uses the measured previous sample, so it is a one-step reference, not a commanded-to-measured model; the comparison is informative but not like-for-like.
- **Bias helps where gravity acts.** A constant `bias` lowers pooled error to 0.682, mostly on shoulder_lift and elbow_flex. A constant offset is a crude stand-in for configuration-dependent gravity torque, which is not modelled.
- **Identifiability.** The real-data FIM condition number is 1.6 to 2.7 times the multisine's on four joints (shoulder_pan 92 vs 34, shoulder_lift 49 vs 30, wrist_flex 52 vs 29, wrist_roll 88 vs 34). On elbow_flex it is about 42 times worse (1060 vs 25). Max |correlation| is 0.84 to 0.99 on real data against 0.71 to 0.82 for the multisine.
- **No fitted value hit a bound.** Bounds were wide (Kp in [0.5, 1000]) on purpose; none were reached.

Caveats:
- **Teleop, not excitation.** The motions are operator-driven pick-and-place, with narrow and correlated frequency content.
- **Position only.** No torque or current is logged, so armature, damping and Kp remain non-separable (see `plant.lumped` and the FIM output).
- **SO-101 follower controller unmodelled.** Kp, Kd and frictionloss are effective parameters of whatever the follower does, not physical quantities.
- **Units not verified.** The task treats the stored values as degrees. That is an assumption. In `file-000.parquet` the commanded `shoulder_lift` hits exactly -100 in 12 frames and `elbow_flex` hits exactly 100 in 58 frames, which looks like LeRobot's normalized [-100, 100] range rather than degrees. The printed RMSE, offset and baseline figures are in stored units. The fitted Kp, Kd, frictionloss and bias are in the rad-based model, so their absolute scale depends on the assumption. Kd/Kp is unit-free and is the safer comparison.
- **Robot type.** `meta/info.json` records `robot_type: so100_follower` while the dataset is named SO-101.
- **Gripper excluded** (reason in the output header).
- **Initial state.** Simulation starts from the commanded position at each episode start. The measured start differs by up to 7.28 (shoulder_pan) and 2.93 (wrist_roll), in stored units.
- **Not hardware validation.** These numbers show that a fitted lumped model predicts this logged teleop data better than the trivial baselines above. They do not establish hardware sysid.

## Six-joint driver and exports (svla)

Command: `.venv/bin/python scripts/fit_all_joints.py` (CPU; `time` on the last run: 10.558 s wall, 7.95 s user). Same protocol as `real_sysid.py`: lumped (Kp, Kd, frictionloss) fitted on episodes 0-34, held-out RMSE on 35-49, stored units. All six joints are fitted; the gripper is contact-affected (see the gripper note above), so it is left out of the pooled row. The arm rows and pooled numbers match the `real_sysid.py` run in the real-data section. The `mjcf` column replays each exported MJCF file in MuJoCo on the same held-out episodes (RMSE against the measured trajectory); it is `n/a` if mujoco is not installed.

Output, copied from that run:

```
svla_so101_pickplace: fit episodes 0-34, held-out 35-49, dt=0.033333 s; RMSE in stored units (unconfirmed deg)
joint                Kp       Kd      fric |   nominal    fitted      mjcf  reduction  note
shoulder_pan    102.233   13.068     0.335 |     3.961     0.388     0.386      90.2%  
shoulder_lift    93.756   11.677     0.846 |     3.842     1.017     1.042      73.5%  
elbow_flex      116.442   13.133     4.582 |     3.965     1.871     1.709      52.8%  
wrist_flex      116.730   13.993     1.054 |     3.198     0.392     0.396      87.7%  
wrist_roll      107.340   13.516     0.225 |     2.043     0.256     0.253      87.5%  
arm pooled                                 |     3.481     0.990     0.935      71.5%  pooled over the 5 arm joints
gripper         143.089   19.184     4.183 |     3.682     2.574     2.319      30.1%  contact-affected (excluded from pooled)
```

Files written by the same command:
- `build/exports/so101_lumped.json` and `build/exports/so101_lumped.yaml`: lumped Kp, Kd, frictionloss per joint, with the units note. `build/` is gitignored.
- `build/exports/so101_lumped_mjcf/<joint>.xml`: one standalone MJCF model per joint, in the lumped canonical form (inertia 1, armature 0, damping 0). The values are per unit inertia, so these files are not a drop-in patch for an SO-101 MJCF that has real link inertias.
- `assets/sim_vs_real_heldout.png`: held-out episode 35, measured vs commanded vs nominal sim vs fitted sim, all six joints.

Reading the numbers:
- **Gripper.** The grasp plateau (measured near 7 while commanded near 1.5, read by eye from the plot) is the object blocking the follower, so the gripper fit mostly describes contact, not the plant. Its exported values should not be used as a gripper model.
- **Export replay differs from the fit.** On held-out data the replayed MJCF is close to but not the same as the fitted analytic sim: arm pooled 0.935 (mjcf) vs 0.990 (fitted), and per joint the gap is up to 0.162 in stored units (elbow_flex 1.709 vs 1.871). The gripper is 2.319 vs 2.574. The likely causes (MuJoCo's own friction model, and the delay that the MJCF does not encode) were not tested. No other simulator or importer has read the files. The units follow the same unconfirmed pi/180 assumption as the rest of the real-data section.

## Synthetic MuJoCo parity and arena

Everything in this section is SYNTHETIC: the "real" plant is `report.PSEUDO_REAL`, an analytic model with perturbed parameters, not hardware. Command: `.venv/bin/python scripts/sim_arena.py` (needs the `sim` extra). Calibration uses the same protocol as `report.run` (multisine excitation, sigma 0.002 rad, seed 0).

Output, copied from that run:

```
== SYNTHETIC parity: open-loop RMSE (rad) vs pseudo-real analytic plant ==
nominal MuJoCo     {'step': 0.06674, 'chirp': 0.073}
calibrated MuJoCo  {'step': 0.00055, 'chirp': 0.00115}
calibrated params {'Kp': 37.0378, 'Kd': 4.0261, 'frictionloss': 0.5575}

== SYNTHETIC arena: success over 40 targets in [0.2, 1.8] rad, Wilson 95% CI ==
pseudo_real
  minjerk        27/40  rate 0.675  CI [0.520, 0.799]
  step           40/40  rate 1.000  CI [0.912, 1.000]
  slow_ramp       0/40  rate 0.000  CI [0.000, 0.088]
  noisy_minjerk  26/40  rate 0.650  CI [0.495, 0.779]
  jitter         37/40  rate 0.925  CI [0.801, 0.974]
nominal_sim
  minjerk        21/40  rate 0.525  CI [0.375, 0.671]
  step           40/40  rate 1.000  CI [0.912, 1.000]
  slow_ramp       0/40  rate 0.000  CI [0.000, 0.088]
  noisy_minjerk  21/40  rate 0.525  CI [0.375, 0.671]
  jitter         31/40  rate 0.775  CI [0.625, 0.877]
calibrated_sim
  minjerk        26/40  rate 0.650  CI [0.495, 0.779]
  step           40/40  rate 1.000  CI [0.912, 1.000]
  slow_ramp       0/40  rate 0.000  CI [0.000, 0.088]
  noisy_minjerk  26/40  rate 0.650  CI [0.495, 0.779]
  jitter         37/40  rate 0.925  CI [0.801, 0.974]
nominal_sim vs pseudo_real: spearman 0.975  mmrv 0.010
calibrated_sim vs pseudo_real: spearman 0.975  mmrv 0.010
nominal_sim vs pseudo_real: pearson 0.9807
calibrated_sim vs pseudo_real: pearson 0.9996

== BLIND A/B (labels P0..P4 from seed 0; unblinded after collection): Wilson 95%, bootstrap 95% on rate, Elo (bootstrap over matches), McNemar per pair ==
pseudo_real
  slow_ramp       0/40  Wilson [0.000, 0.088]  boot [0.000, 0.000]  Elo  1177.2 [ 1118.0,  1215.2]
  jitter         37/40  Wilson [0.801, 0.974]  boot [0.825, 1.000]  Elo  1627.1 [ 1605.7,  1650.2]
  noisy_minjerk  26/40  Wilson [0.495, 0.779]  boot [0.500, 0.800]  Elo  1512.8 [ 1489.7,  1536.4]
  minjerk        27/40  Wilson [0.520, 0.799]  boot [0.525, 0.800]  Elo  1523.2 [ 1493.6,  1548.2]
  step           40/40  Wilson [0.912, 1.000]  boot [1.000, 1.000]  Elo  1659.7 [ 1639.7,  1684.6]
  slow_ramp vs jitter: a-only  0, b-only 37, McNemar p 0.0000
  slow_ramp vs noisy_minjerk: a-only  0, b-only 26, McNemar p 0.0000
  slow_ramp vs minjerk: a-only  0, b-only 27, McNemar p 0.0000
  slow_ramp vs step: a-only  0, b-only 40, McNemar p 0.0000
  jitter vs noisy_minjerk: a-only 11, b-only  0, McNemar p 0.0010
  jitter vs minjerk: a-only 10, b-only  0, McNemar p 0.0020
  jitter vs step: a-only  0, b-only  3, McNemar p 0.2500
  noisy_minjerk vs minjerk: a-only  1, b-only  2, McNemar p 1.0000
  noisy_minjerk vs step: a-only  0, b-only 14, McNemar p 0.0001
  minjerk vs step: a-only  0, b-only 13, McNemar p 0.0002
nominal_sim
  slow_ramp       0/40  Wilson [0.000, 0.088]  boot [0.000, 0.000]  Elo  1244.7 [ 1204.2,  1281.5]
  jitter         31/40  Wilson [0.625, 0.877]  boot [0.650, 0.900]  Elo  1589.9 [ 1563.0,  1613.4]
  noisy_minjerk  21/40  Wilson [0.375, 0.671]  boot [0.375, 0.675]  Elo  1488.3 [ 1465.4,  1509.7]
  minjerk        21/40  Wilson [0.375, 0.671]  boot [0.375, 0.675]  Elo  1488.3 [ 1463.4,  1509.8]
  step           40/40  Wilson [0.912, 1.000]  boot [1.000, 1.000]  Elo  1688.9 [ 1665.6,  1720.1]
  slow_ramp vs jitter: a-only  0, b-only 31, McNemar p 0.0000
  slow_ramp vs noisy_minjerk: a-only  0, b-only 21, McNemar p 0.0000
  slow_ramp vs minjerk: a-only  0, b-only 21, McNemar p 0.0000
  slow_ramp vs step: a-only  0, b-only 40, McNemar p 0.0000
  jitter vs noisy_minjerk: a-only 10, b-only  0, McNemar p 0.0020
  jitter vs minjerk: a-only 10, b-only  0, McNemar p 0.0020
  jitter vs step: a-only  0, b-only  9, McNemar p 0.0039
  noisy_minjerk vs minjerk: a-only  2, b-only  2, McNemar p 1.0000
  noisy_minjerk vs step: a-only  0, b-only 19, McNemar p 0.0000
  minjerk vs step: a-only  0, b-only 19, McNemar p 0.0000
calibrated_sim
  slow_ramp       0/40  Wilson [0.000, 0.088]  boot [0.000, 0.000]  Elo  1181.7 [ 1125.3,  1218.2]
  jitter         37/40  Wilson [0.801, 0.974]  boot [0.825, 1.000]  Elo  1628.6 [ 1608.6,  1650.6]
  noisy_minjerk  26/40  Wilson [0.495, 0.779]  boot [0.500, 0.800]  Elo  1514.2 [ 1493.4,  1535.4]
  minjerk        26/40  Wilson [0.495, 0.779]  boot [0.500, 0.800]  Elo  1514.2 [ 1487.7,  1539.6]
  step           40/40  Wilson [0.912, 1.000]  boot [1.000, 1.000]  Elo  1661.3 [ 1641.5,  1688.3]
  slow_ramp vs jitter: a-only  0, b-only 37, McNemar p 0.0000
  slow_ramp vs noisy_minjerk: a-only  0, b-only 26, McNemar p 0.0000
  slow_ramp vs minjerk: a-only  0, b-only 26, McNemar p 0.0000
  slow_ramp vs step: a-only  0, b-only 40, McNemar p 0.0000
  jitter vs noisy_minjerk: a-only 11, b-only  0, McNemar p 0.0010
  jitter vs minjerk: a-only 11, b-only  0, McNemar p 0.0010
  jitter vs step: a-only  0, b-only  3, McNemar p 0.2500
  noisy_minjerk vs minjerk: a-only  1, b-only  1, McNemar p 1.0000
  noisy_minjerk vs step: a-only  0, b-only 14, McNemar p 0.0001
  minjerk vs step: a-only  0, b-only 14, McNemar p 0.0001
```

Reading the numbers (synthetic):
- **Parity.** Calibration cuts open-loop error against the pseudo-real plant by about 60x to 120x (step 0.06674 to 0.00055 rad; chirp 0.073 to 0.00115 rad). This check is partly circular: the calibrated MuJoCo model and the analytic fit share the same lumped structure, so it tests the MuJoCo mapping and the calibration, not an independent physics model. The residual gap is from MuJoCo's implicit joint damping (see `test_mj_joint_damping_parity_gap_is_bounded`).
- **Arena.** The calibrated sim matches the pseudo-real plant to within one rollout on every policy (minjerk 26/40 vs 27/40; the rest equal). Spearman is 0.975 for both the nominal and calibrated sims; the tie (minjerk and noisy_minjerk both 26/40 in the calibrated sim, 27 and 26 on the plant) is why it is not 1. Pearson on success rates is 0.9807 (nominal) and 0.9996 (calibrated). The nominal sim under-predicts success on minjerk, noisy_minjerk and jitter (21 vs 27, 21 vs 26, 31 vs 37 of 40). The policy set is weak: `step` and `slow_ramp` saturate at 40/40 and 0/40, and with five policies, Spearman 0.975 and MMRV 0.010 carry little information. Treat these as a demonstration of the metric pipeline, not as a validated ranking.
- **Blind A/B.** Results are keyed by seeded labels P0..P4 (`BLIND_SEED = 0`) during collection, and policy names are attached only at unblinding. The collector still calls each policy by name, so this is label bookkeeping, not hiding names from the code that runs rollouts. The unblinded counts equal the plain `run_arena` counts (tested). Rate CIs are Wilson 95% and percentile bootstrap 95%. The bootstrap interval is zero-width at 40/40 and 0/40, so read Wilson for those. Elo (bootstrap 95%) resamples matches, and each target contributes all 10 pairs, so the matches are not independent and the Elo intervals are optimistic. McNemar (exact, two-sided) is per pair on discordant targets. For `slow_ramp` against any other policy p is 0.0000 because every discordant target favours the other policy; that reflects the saturated policy, not ranking quality.
- **Success definition.** Final position within 0.05 rad of the target and final speed below 0.1 rad/s after a 2 s horizon. These are my choices, not a standard.

## Verified results (smoke, sysid core)

Synthetic pseudo-real plant, not real hardware. Command: `.venv/bin/python scripts/smoke.py`, seed 0, device cpu. Output copied from that run:

```
== sysid: synthetic pseudo-real plant ==
Synthetic pseudo-real plant (not real hardware); device=cpu; seed=0
free lumped params: Kp, Kd, frictionloss (inertia=1 canonical form)
  Kp           lumped true=37.0370 identified=37.0378
  Kd           lumped true=4.0278 identified=4.0261
  frictionloss lumped true=0.5556 identified=0.5575
held-out step   RMSE before=0.06665 after=0.00200 reduction=97.0%
held-out chirp  RMSE before=0.07290 after=0.00202 reduction=97.2%
mismatch (delay_steps=2, friction_eps=0.02):
  Kp           lumped true=37.0370 identified=36.3695
  Kd           lumped true=4.0278 identified=3.9505
  frictionloss lumped true=0.5556 identified=0.5856
held-out step   RMSE before=0.06059 after=0.00584 reduction=90.4%
held-out chirp  RMSE before=0.06922 after=0.00497 reduction=92.8%
multisine FIM eig=[0.0579 0.4665 2.4756] cond=42.77 max|corr|=0.9045
          min-eig direction (Kp, Kd, frictionloss, physical units)=[-0.035 -0.48   0.877]
          CR std: Kp=0.004208, Kd=0.001937, frictionloss=0.003542
ramp      FIM eig=[1.2501e-04 2.7203e-03 2.9972e+00] cond=2.397e+04 max|corr|=0.9543
          min-eig direction (Kp, Kd, frictionloss, physical units)=[ 0.983 -0.178  0.04 ]
          CR std: Kp=2.772, Kd=0.5398, frictionloss=0.1095

== arena metrics: toy example ==
wilson_ci(50,100) = (0.4038, 0.5962)
mmrv(sim, real) = 0.1600
spearman(sim, real) = 0.8000
mcnemar_exact(7, 2) = 0.1797
elo pi0 = 1672.9 [1549.6, 2110.6]
elo pi1 = 1464.8 [1180.7, 1597.7]
elo pi2 = 1362.4 [1160.6, 1483.7]

assertions passed: min held-out RMSE reduction = 97.0% (>= 50%; under mismatch 90.4%); multisine min FIM eigenvalue 0.05788 > ramp 0.000125
```

Reading the numbers (sysid core):
- **Lumped parameters.** Dividing the equation of motion by I = inertia + armature leaves Kp/I, (Kd+damping)/I and frictionloss/I as the only identifiable combinations (`plant.lumped`). Recovery in the smoke run: Kp 37.0378 vs 37.0370, Kd 4.0261 vs 4.0278, frictionloss 0.5575 vs 0.5556.
- **Excitation design.** The fit multisine's phases are chosen by search over 16 seeds, maximizing the minimum normalized FIM eigenvalue at the nominal prior on the training excitation (seed 1 wins: min eig 0.0756, seed 0 gives 0.0429, median 0.0448). The min eig at the true parameters rose from 0.0333 to 0.0579 in the smoke run. The held-out reductions barely moved, so this improves conditioning, not held-out accuracy. The earlier 90.5% mismatch figure is superseded by 90.4%.
- **Degeneracy is real.** Scaling inertia by s and Kp, damping+Kd and frictionloss by s gives the same trajectory (`test_scaled_parameter_set_gives_identical_trajectory`). The FIM flags armature (`test_armature_flagged_as_degenerate`). Separating armature needs measured torque or current.
- **Noise-floor ceiling.** On the no-mismatch scenario, after-RMSE 0.00200 (step) and 0.00202 (chirp) matches the measurement noise sigma of 0.002 rad.
- **Model mismatch.** Under `delay_steps=2`, `friction_eps=0.02`, the reduction is 90.4% (step) and 92.8% (chirp), with after-RMSE about 2.9x and 2.5x the noise floor. The lumped estimates are biased: Kp about 1.8% low, frictionloss about 5.4% high. The resume text used 90.5%, which is the pre-change value.
- **Arena metrics.** `mmrv` counts a sim tie (ds == 0) against a real difference as a violation (ds*dr <= 0). This is the convention requested for this repo; it was not checked against SIMPLER's source, which is not available offline. `mcnemar_exact(b, c)` is the two-sided exact binomial test; `mcnemar_exact(7, 2) = 0.1797` equals `scipy.stats.binomtest(2, 9).pvalue`.

Pytest (final run, this commit): `.venv/bin/python -m pytest -q` gives `95 passed in 11.32s` (wall time varies between runs). The MuJoCo tests run because the `sim` extra is installed; the real-data shape test runs because `data/` is present.

## Workspace study (placeholder geometry, synthetic)

Command: `.venv/bin/python scripts/workspace_demo.py` (seed 0; two runs gave identical stdout). The arm is a placeholder pitch-plus-pan chain with 0.10 m links and 0.10 m shoulder height, not SO-101 dimensions, so the numbers below describe that placeholder only.

- Reach: 3D tool-tip volume 88.08 L, unclipped (400,000 samples, 0.01 m voxels; includes tips below the table plane, down to about -0.2 m); planar sagittal reach area 0.2319 m^2.
- Bimanual mount: grid of 21 separations (0.10 to 0.50 m) by 19 yaws psi (0 to 90 deg; 0 = arms face each other, 90 = both face the task), 405 task points. Seed 0, 400k samples: best d = 0.10 m, psi = 25 deg, overlap 48.6% of the task box (left-only 55.8%, right-only 55.3%). Overlap falls with d overall, but not monotonically (30 of 380 separation steps increase, by at most 5.4 points). The optimum sits on the lower edge of the grid in all four runs below; no self-collision check bounds d.
  - Sample sensitivity: the best yaw moves with the reach seed (seed 1: psi 75 deg, 47.2%; seed 2: psi 30 deg, 46.4%) and overlap rises with sample count (the Pareto study below gives 58.8% at 1.6M samples for d = 0.10 m, psi = 25 deg; the 1.6M grid argmax was not re-run this session, so the earlier note's psi 5 deg is unchecked). The yaw optimum is not resolved at 400k samples and the overlap level is an undersampled estimate; the 48.6% is not a converged value.
- Camera (30 arm postures, 2 arms, 18 spheres each, radius 0.02 m): overhead 99.0% visible and unoccluded (100.0% with no occluders), side-left 99.1% (100.0%), front-low 58.0% (100.0%). Best of a 16-camera ring: 99.8%. Occlusion, not field of view, causes the front-low loss; the other two lose about 1%.
- Hand-eye, Park-Martin, 20 synthetic motions, mean over 30 seeds, noise is the std of rotation (deg) and translation (mm) on every relative motion A_i and B_i (not absolute robot or camera poses): level 0.1 gives 0.069 deg and 0.147 mm; 0.3 gives 0.208 deg and 0.441 mm; 1.0 gives 0.692 deg and 1.480 mm; 3.0 gives 2.072 deg and 4.559 mm. Zero noise recovers X to below 1e-6 deg in the test.
- Figures: `assets/workspace_overlap.png`, `assets/workspace_camera_occlusion.png`, `assets/workspace_hand_eye_error.png`.

## Mounting Pareto front (workspace, placeholder geometry)

Command: `.venv/bin/python scripts/workspace_demo.py` (the Pareto block is appended after the earlier workspace output; the earlier lines are unchanged). Objectives, both maximized: task overlap (fraction of the 405 task points reached by both arms) and rig reach volume (union of both arms' reach over a 0.02 m world grid, times the volume of the sampling box). The 399 mounts are the same grid as above. Front membership is compared between 400k and 1.6M reach samples.

Output, copied from that run:

```
== mount Pareto front: maximize task overlap and rig reach volume (union of both arms, world box) ==
N=400000: front 23 of 399 mounts (world grid 46656 points, voxel 0.02 m)
  d=0.32 m psi= 60.0 deg overlap= 19.3% reach volume= 130.7 L
  d=0.28 m psi= 90.0 deg overlap= 23.2% reach volume= 130.6 L
  d=0.28 m psi= 60.0 deg overlap= 25.2% reach volume= 130.6 L
  d=0.28 m psi= 55.0 deg overlap= 26.4% reach volume= 129.8 L
  d=0.26 m psi=  0.0 deg overlap= 28.1% reach volume= 129.5 L
  d=0.24 m psi= 60.0 deg overlap= 28.6% reach volume= 128.7 L
  d=0.26 m psi= 30.0 deg overlap= 30.6% reach volume= 128.6 L
  d=0.24 m psi= 70.0 deg overlap= 31.6% reach volume= 128.2 L
  d=0.24 m psi= 45.0 deg overlap= 32.8% reach volume= 128.1 L
  d=0.22 m psi= 85.0 deg overlap= 33.6% reach volume= 126.3 L
  d=0.22 m psi= 80.0 deg overlap= 34.1% reach volume= 126.1 L
  d=0.22 m psi= 60.0 deg overlap= 34.3% reach volume= 126.1 L
  d=0.22 m psi= 75.0 deg overlap= 34.6% reach volume= 126.0 L
  d=0.22 m psi= 30.0 deg overlap= 34.8% reach volume= 125.7 L
  d=0.20 m psi= 60.0 deg overlap= 35.6% reach volume= 124.8 L
  d=0.20 m psi= 30.0 deg overlap= 37.0% reach volume= 124.6 L
  d=0.18 m psi= 75.0 deg overlap= 39.8% reach volume= 121.8 L
  d=0.16 m psi= 90.0 deg overlap= 40.2% reach volume= 119.5 L
  d=0.16 m psi= 30.0 deg overlap= 44.7% reach volume= 119.4 L
  d=0.12 m psi= 30.0 deg overlap= 45.2% reach volume= 112.9 L
  d=0.12 m psi= 75.0 deg overlap= 46.4% reach volume= 112.1 L
  d=0.10 m psi= 70.0 deg overlap= 46.7% reach volume= 108.2 L
  d=0.10 m psi= 25.0 deg overlap= 48.6% reach volume= 108.2 L
N=1600000: front 28 of 399 mounts (world grid 46656 points, voxel 0.02 m)
  d=0.36 m psi= 75.0 deg overlap= 15.3% reach volume= 143.5 L
  d=0.36 m psi= 15.0 deg overlap= 15.8% reach volume= 143.4 L
  d=0.32 m psi= 75.0 deg overlap= 23.0% reach volume= 143.4 L
  d=0.32 m psi= 45.0 deg overlap= 24.9% reach volume= 143.4 L
  d=0.32 m psi= 60.0 deg overlap= 25.4% reach volume= 143.3 L
  d=0.30 m psi= 90.0 deg overlap= 26.7% reach volume= 143.2 L
  d=0.30 m psi=  0.0 deg overlap= 27.2% reach volume= 142.7 L
  d=0.30 m psi= 25.0 deg overlap= 28.4% reach volume= 142.7 L
  d=0.28 m psi= 75.0 deg overlap= 32.3% reach volume= 142.4 L
  d=0.28 m psi= 60.0 deg overlap= 33.8% reach volume= 142.4 L
  d=0.26 m psi= 90.0 deg overlap= 35.6% reach volume= 141.3 L
  d=0.26 m psi= 85.0 deg overlap= 35.8% reach volume= 140.7 L
  d=0.26 m psi= 45.0 deg overlap= 37.0% reach volume= 140.7 L
  d=0.24 m psi= 45.0 deg overlap= 42.5% reach volume= 139.4 L
  d=0.22 m psi= 80.0 deg overlap= 44.7% reach volume= 136.9 L
  d=0.20 m psi= 75.0 deg overlap= 47.2% reach volume= 134.5 L
  d=0.18 m psi= 45.0 deg overlap= 50.4% reach volume= 131.2 L
  d=0.18 m psi= 60.0 deg overlap= 51.1% reach volume= 130.7 L
  d=0.16 m psi= 75.0 deg overlap= 52.3% reach volume= 128.2 L
  d=0.16 m psi= 30.0 deg overlap= 52.6% reach volume= 128.0 L
  d=0.16 m psi= 55.0 deg overlap= 53.1% reach volume= 127.7 L
  d=0.14 m psi= 90.0 deg overlap= 53.6% reach volume= 124.5 L
  d=0.14 m psi= 45.0 deg overlap= 55.1% reach volume= 124.2 L
  d=0.14 m psi= 65.0 deg overlap= 56.3% reach volume= 123.9 L
  d=0.12 m psi= 45.0 deg overlap= 57.0% reach volume= 120.4 L
  d=0.12 m psi= 55.0 deg overlap= 57.3% reach volume= 120.0 L
  d=0.10 m psi= 45.0 deg overlap= 58.3% reach volume= 115.6 L
  d=0.10 m psi= 25.0 deg overlap= 58.8% reach volume= 115.3 L
front identical at 400000 and 1600000 samples: False (sample-limited, do not report as converged)
```

Reading the numbers:
- The front is **sample-limited**. Membership changes between 400k and 1.6M samples (the script prints `front identical ...: False`), so the front is not a converged result. Do not quote its members as the optimum.
- At 1.6M samples the top overlap on the front is 58.8% (d = 0.10 m, psi = 25 deg). At 400k it is 48.6% at the same mount. Neither is converged.
- The reach-volume axis spans about 108 to 144 L on the front; the volume is also sample-dependent.
- **Box clipping.** Reach volume is counted only inside the world box (x, y in [-0.35, 0.35] m, z in [-0.25, 0.45] m). Measured with 400k samples, seed 0: at d = 0.50 m about 21% of each arm's tool-tip samples fall outside the box, and at d = 0.10 m none do. The large-separation end of the volume axis is therefore undercounted, and the front's volume ordering depends on the box size.

## Pending physical hardware

Not run. No SO-101 or other robot hardware was used. The real-data numbers above come from logged teleop data, not from excitation experiments on hardware. MJCF, JSON and plain YAML exports exist (see the six-joint section). An simulator-specific SysID schema, a CSV/Parquet/MCAP adapter for other logs, and the excitation protocol for a designed experiment are not implemented.

## Unverified

- Bootstrap CIs and basin study on koch (only svla was run).
- Elbow_flex bootstrap intervals far wider than Cramér-Rao: the cause (residual structure, misspecification, or a bug in the CR or bootstrap path) is not established.
- The `sim` arena uses a single synthetic plant with open-loop policies; it does not test closed-loop policies or any real rollout.
- MuJoCo parity is partly circular (same lumped structure as the analytic fit).
- The blind A/B Elo intervals resample matches that share targets, so they are optimistic. Success-rate bootstrap intervals are zero-width at 40/40 and 0/40.
- The mounting Pareto front is sample-limited (see its section). The overlap and reach values are undersampled estimates.
- The excitation phase search improves the min FIM eigenvalue but did not change held-out error in a measurable way.
- Units of both datasets are unconfirmed; the arm comparison uses only dimensionless quantities.
- ponytail-review and ponytail-audit were not run.
- Exports have not been read by any simulator or importer; only MuJoCo loads the MJCF files.
- The gripper is fitted in the six-joint driver but is contact-affected; its values are not a gripper model.
- Not built: bootstrap CIs on held-out error, failure taxonomy, regression diff report.

## Layout

- `src/reality_bridge/sysid/`: plant (with `lumped`), excitation, fit (local, DE, multistart), uncertainty (bootstrap, same_basin), lag, identifiability, report (including the phase search), adapters (LeRobot parquet loader), joints, export, mj_joint (MuJoCo 1-DoF, optional)
- `src/reality_bridge/arena/`: metrics (Wilson, bootstrap success CI, Pearson, Elo, Spearman, MMRV, McNemar), one_dof (synthetic reach policies, success check, run_arena, policy_outcomes), blind (seeded labels, blind collection, unblinding analysis)
- `src/reality_bridge/workspace/`: reach (placeholder arm FK, sampling, occupancy), mounting (bimanual overlap, rig_objectives, grid search), camera, handeye (Park-Martin), manipulability (finite-difference Jacobian, Yoshikawa), pareto (non-dominated ranks)
- `scripts/smoke.py`: end-to-end sysid and metrics run; writes `assets/sysid_heldout_overlay.png` and `assets/sysid_before_after.png`
- `scripts/real_sysid.py --dataset svla|koch`: lumped per-joint fit on LeRobot logs, held-out RMSE, FIM
- `scripts/basin_ci.py`: DE vs local basin study on synthetic and svla, bootstrap vs Cramér-Rao
- `scripts/sim_arena.py`: synthetic MuJoCo parity, policy arena with Pearson, and the blind A/B section (needs `sim` extra)
- `scripts/fit_all_joints.py`: six-joint lumped fit, summary table, exports to `build/exports/`, `assets/sim_vs_real_heldout.png`
- `scripts/workspace_demo.py`: reach, bimanual mounting, camera placement, hand-eye error, mounting Pareto front; writes `assets/workspace_*.png`
- `tests/`: sysid, optimizers, lag, mujoco joint, metrics, blind A/B, workspace (mounting, Pareto, manipulability), adapters, joint driver and exporter tests
