# RealityBridge

System identification with identifiability diagnostics, plus a policy evaluation arena with Wilson CIs, rank-agreement metrics and Elo; Phase A is a numpy/scipy joint-plant slice running on CPU, with no hardware results.

```mermaid
flowchart LR
  subgraph implemented [Implemented, tested]
    plant[sysid.plant] --> fit[sysid.fit]
    exc[sysid.excitation] --> fit
    fit --> idf[sysid.identifiability]
    fit --> rep[sysid.report]
    met[arena.metrics]
  end
  subgraph planned [Planned]
    de[global differential evolution]
    exp[exporters: MJCF, JSON, YAML, CSV/Parquet]
    ws[workspace: FK/Jacobian/IK, Pareto, hand-eye]
    mj[MuJoCo task suite and policy arena]
  end
```

## Quickstart

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest -q && .venv/bin/python scripts/smoke.py
```

`pyproject.toml` sets `pythonpath = ["src"]` for pytest. `scripts/smoke.py` prepends `src/` to `sys.path` when it is not already there.

## Feature checklist

Status: **done** = code and a passing test (or smoke assertion) exist; **partial** = code exists without a dedicated test; **planned** = not implemented.

sysid
- [x] Parametric PD joint plant: Coulomb friction, viscous damping, armature, Kp/Kd, torque bias, command delay, friction smoothing width (`sysid/plant.py`; tests: static bias offset, vectorized joints, command delay, lumped-map trajectory equivalence)
- [x] Lumped canonical form `plant.lumped` (inertia=1, armature=0, damping=0; Kp/I, (Kd+damping)/I, bias/I, frictionloss/I) (tests: lumped-map equivalence, scaled-parameter equivalence)
- [x] Persistent-excitation multisine (`sysid/excitation.py`; seeded determinism test)
- [partial] Chirp and step held-out trajectories (`chirp_ref`, `steps`; exercised by smoke, no unit test)
- [x] Local bounded least-squares identification, `scipy.optimize.least_squares` trf, over the lumped parameters (`sysid/fit.py`; noise-free and noisy lumped recovery tests)
- [ ] Global differential-evolution optimizer
- [x] Finite-difference sensitivity Jacobian, FIM eigen-spectrum with condition number and smallest-eigenvalue direction, correlation matrix, Cramér-Rao std over identifiable directions, rank-deficiency flags (`sysid/identifiability.py`; tests: collinear pair flagged, armature degeneracy flagged, well-conditioned set not flagged, CR excludes dropped direction)
- [x] Held-out before/after report on a synthetic pseudo-real plant, noise-only and with model mismatch (`sysid/report.py`; smoke assertions, same-seed determinism test)
- [ ] Bootstrap CIs on held-out error
- [ ] Exporters: MJCF patch, JSON, Isaac-style YAML
- [ ] CSV/Parquet log adapter

workspace
- [ ] Parametric bimanual rigs
- [ ] Vectorized FK/Jacobian and damped least-squares IK
- [ ] Yoshikawa manipulability, overlap volume, capsule self-collision
- [ ] Camera occlusion study
- [ ] Tsai-Lenz AX=XB hand-eye calibration
- [ ] Pareto optimizer over mounting parameters

arena
- [x] Wilson score interval (`arena/metrics.py`; known-value test, 50/100 gives (0.4038, 0.5962); rejects k outside [0, n] and n <= 0 with ValueError)
- [x] Bradley-Terry / Elo fit with percentile bootstrap CI (`elo_ratings`; winner-ranks-first, draws-only symmetry, win-with-draws ordering, seed determinism tests)
- [x] Spearman rank correlation (`spearman`; tests)
- [x] MMRV, SIMPLER-style mean maximum rank violation (`mmrv`; identical-ranking, swapped-pair, sim-tie and real-tie tests)
- [x] Exact McNemar test (`mcnemar_exact`; known-value test and equality with `scipy.stats.binomtest(2, 9).pvalue`)
- [ ] Pearson correlation
- [ ] MuJoCo task suite and domain-shift twins
- [ ] Policy interface and baselines
- [ ] Bootstrap CIs for policy success rates
- [ ] Blind randomized A/B protocol
- [ ] Failure taxonomy
- [ ] Regression diff report

## Verified results

Synthetic pseudo-real plant, not real hardware; pending physical hardware validation. Command: `.venv/bin/python scripts/smoke.py`, seed 0, device cpu. One run measured with `time`: 1.311 s wall. Output copied from that run:

```
== sysid: synthetic pseudo-real plant ==
Synthetic pseudo-real plant (not real hardware); device=cpu; seed=0
free lumped params: Kp, Kd, frictionloss (inertia=1 canonical form)
  Kp           lumped true=37.0370 identified=37.0329
  Kd           lumped true=4.0278 identified=4.0263
  frictionloss lumped true=0.5556 identified=0.5585
held-out step   RMSE before=0.06665 after=0.00199 reduction=97.0%
held-out chirp  RMSE before=0.07290 after=0.00202 reduction=97.2%
mismatch (delay_steps=2, friction_eps=0.02):
  Kp           lumped true=37.0370 identified=36.3843
  Kd           lumped true=4.0278 identified=3.9948
  frictionloss lumped true=0.5556 identified=0.5057
held-out step   RMSE before=0.06059 after=0.00574 reduction=90.5%
held-out chirp  RMSE before=0.06922 after=0.00520 reduction=92.5%
multisine FIM eig=[0.0333 0.489  2.4777] cond=74.41 max|corr|=0.9458
          min-eig direction (Kp, Kd, frictionloss, physical units)=[-0.237 -0.439  0.867]
          CR std: Kp=0.004053, Kd=0.002247, frictionloss=0.00447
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

assertions passed: min held-out RMSE reduction = 97.0% (>= 50%; under mismatch 90.5%); multisine min FIM eigenvalue 0.0333 > ramp 0.000125
```

Pytest: `.venv/bin/python -m pytest -q` gives `33 passed in 3.05s` (includes the real-data shape test, which ran because `data/` is present).

Reading the numbers:
- **Lumped parameters.** Dividing the equation of motion by I = inertia + armature leaves Kp/I, (Kd+damping)/I and frictionloss/I as the only identifiable combinations (`plant.lumped`). The fit identifies these three and reports them against the lumped truths. Recovery in the smoke run: Kp 37.0329 vs 37.0370, Kd 4.0263 vs 4.0278, frictionloss 0.5585 vs 0.5556.
- **Degeneracy is real, not a fit failure.** With Kd fixed, armature, damping and Kp cannot be separated: scaling inertia by s and Kp, damping+Kd and frictionloss by s gives the same trajectory. `test_scaled_parameter_set_gives_identical_trajectory` measured max |difference| 2.36e-16 over a 4 s multisine and asserts `np.allclose(atol=1e-12)`. The FIM flags armature (`test_armature_flagged_as_degenerate`). Separating armature needs measured torque or current, which this model does not include.
- **Identifiability spectrum.** Eigenvalues are of the column-normalized FIM (unit diagonal), with no eigenvalue floor. Multisine: min eigenvalue 0.0333, condition number 74.4. Ramp: min eigenvalue 0.000125, condition number 2.40e+04. The smallest-eigenvalue direction (physical units, unit norm) is Kp-dominated for ramp (0.983 on Kp) and mixed for multisine (-0.237, -0.439, 0.867 on Kp, Kd, frictionloss). The smoke assertion compares minimum eigenvalues (multisine > ramp), not CR std.
- **Cramér-Rao std** is computed only over eigen-directions with eigenvalue above `IDENT_REL_THR = 1e-8` times the largest (`sysid/identifiability.py`). Directions below that are dropped. A parameter with zero sensitivity, or with a component above `NULL_THR = 0.1` (normalized coords) on a dropped direction, reports inf. In this run no direction was dropped, so all CR std values are finite. A parameter is flagged non-identifiable if it has |correlation| > 0.99 with another, or the same 0.1 component on a dropped direction.
- **Noise-floor ceiling.** On the no-mismatch scenario, after-RMSE 0.00199 (step) and 0.00202 (chirp) matches the measurement noise sigma = 0.002 rad, so the no-mismatch reduction is a ceiling: the identified model cannot do better than the noise. Held-out RMSE is measured against noisy synthetic measurements.
- **Model mismatch.** The mismatch scenario generates data with `delay_steps=2` and `friction_eps=0.02`; the identified model has neither. Held-out RMSE reduction is still 90.5% (step) and 92.5% (chirp), with after-RMSE 0.00574 and 0.00520 (about 2.9x and 2.6x the noise floor of 0.002). The lumped estimates are biased: Kp is about 1.8% low, Kd about 0.8% low, frictionloss about 9% low, relative to the lumped truths in the smoke output.
- **Built-in reference latency.** The torque at step k uses `q_ref[k-1]`, so the PD term sees the reference one sample late (documented in `plant.py`). Total command latency is 1 + `delay_steps` samples. Truth and fitted model both have this latency, so it is not a mismatch; only `delay_steps` and `friction_eps` in the mismatch scenario are.
- **Noise robustness.** `test_lumped_recovery_under_noise` (sigma 0.002, seed 1) asserts each lumped parameter within 5% of truth; the measured worst case over seeds 1 to 3 was 1.7% (frictionloss). The noise-free test asserts 1% and the measured error is at the 1e-13 level.

Arena notes:
- `wilson_ci` raises `ValueError` unless n > 0 and 0 <= k <= n.
- `mmrv` counts a sim tie (ds == 0) against a real difference as a violation (ds*dr <= 0). This is the convention requested for this repo; it was not checked against SIMPLER's source, which is not available offline.
- `elo_ratings` uses a Bradley-Terry logistic fit with a ridge term 1e-3 * sum(theta^2) (gradient 2e-3 * theta) in `_bt_fit`. The ridge fixes the scale (ratings are re-centred to mean 0), keeps undefeated or perfect records finite, and shrinks ratings slightly toward 1500. Draws are score 0.5.
- `mcnemar_exact(b, c)` is the two-sided exact binomial test, `min(1, 2 * binom.cdf(min(b, c), b + c, 0.5))`; `mcnemar_exact(7, 2) = 0.1797` equals `scipy.stats.binomtest(2, 9).pvalue`.

## Real data

Source: [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), license apache-2.0. 50 teleoperation episodes, 11939 frames, 30 fps, 6 joints. Columns used: `action` (commanded joint target, leader arm) and `observation.state` (measured follower position). The dataset is gitignored under `data/`.

Download (not re-run in this session; the data was already present):

```
hf download lerobot/svla_so101_pickplace --repo-type dataset --include "data/*" --include "meta/*" --local-dir data/svla_so101_pickplace
```

Run: `.venv/bin/python scripts/real_sysid.py` (CPU, 1.6 s of CPU time in the run below). Loader: `reality_bridge.sysid.adapters.load_lerobot_joint_log`.

Output, copied from that run:

```
start offset measured-minus-commanded at frame 0, all 50 episodes (stored units): shoulder_pan mean=0.23 max|.|=7.28, shoulder_lift mean=0.47 max|.|=0.83, elbow_flex mean=-0.56 max|.|=0.89, wrist_flex mean=-0.10 max|.|=0.58, wrist_roll mean=-0.21 max|.|=2.93
dataset: data/svla_so101_pickplace; dt=0.033333 s (median timestamp step); units: stored dataset units (unconfirmed; treated as degrees only for the rad conversion)
gripper (index 5) excluded: when grasping, the object blocks the follower, so measured != commanded regardless of the plant, and there is no contact or current signal
fit: episodes 0-34 (35); held-out: episodes 35-49 (15)

held-out RMSE (stored dataset units, free-run, 15 episodes), fitted params and bounds check
joint                Kp       Kd      fric |  nominal   fitted    fit+bias state=action  persistence
shoulder_pan    102.233   13.068     0.335 |    3.961    0.388       0.385        7.969        2.012
shoulder_lift    93.756   11.677     0.846 |    3.842    1.017       0.664        5.976        1.504
elbow_flex      117.829   13.295     4.650 |    3.965    1.871       1.229        5.280        1.152
wrist_flex      116.730   13.993     1.054 |    3.198    0.392       0.395        3.620        0.935
wrist_roll      107.340   13.516     0.225 |    2.043    0.256       0.255        3.701        0.932
pooled                                     |    3.481    0.991       0.681        5.548        1.370
bias ablation (fit+bias, bias units rad/s^2 under the pi/180 assumption): shoulder_pan=-0.035, shoulder_lift=1.456, elbow_flex=3.521, wrist_flex=0.171, wrist_roll=-0.052

FIM on training data at fitted params (normalized, unit-free; params Kp, Kd, frictionloss)
shoulder_pan   real       eig=[0.029  0.2922 2.6787] cond=92.2 max|corr|=0.9284
shoulder_pan   multisine  eig=[0.0774 0.3212 2.6014] cond=33.6 max|corr|=0.8215
shoulder_lift  real       eig=[0.0545 0.2945 2.651 ] cond=48.6 max|corr|=0.8694
shoulder_lift  multisine  eig=[0.0849 0.3348 2.5802] cond=30.4 max|corr|=0.8162
elbow_flex     real       eig=[2.9067e-03 2.2958e-02 2.9741e+00] cond=1.02e+03 max|corr|=0.8892
elbow_flex     multisine  eig=[0.1083 0.2287 2.6629] cond=24.6 max|corr|=0.6937
wrist_flex     real       eig=[0.0528 0.2283 2.7189] cond=51.5 max|corr|=0.8424
wrist_flex     multisine  eig=[0.09   0.2841 2.6259] cond=29.2 max|corr|=0.7722
wrist_roll     real       eig=[0.0311 0.2252 2.7437] cond=88.4 max|corr|=0.9037
wrist_roll     multisine  eig=[0.0779 0.308  2.6141] cond=33.5 max|corr|=0.8150

elapsed CPU: 1.6 s
```

Reading the numbers:
- **Fitted vs trivial baselines.** On held-out episodes the fitted free-run plant beats `state=action` on every joint (pooled 0.991 vs 5.548, stored units) and beats the one-step persistence reference pooled (0.991 vs 1.370). It also beats the repo's nominal parameters (pooled 3.481). Against the persistence reference, the fit is better on four joints but not on elbow_flex (1.871 vs 1.152; fit+bias 1.229), so the claim does not hold per joint for elbow_flex. `persistence` uses the measured previous sample, so it is a one-step reference, not a commanded-to-measured model; the comparison with the fitted plant is informative but not like-for-like.
- **Bias helps where gravity acts.** A constant `bias` term lowers pooled error to 0.681, mostly on shoulder_lift and elbow_flex. A constant offset is a crude stand-in for configuration-dependent gravity torque, which is not modelled.
- **Identifiability, split by joint.** Only the three lumped parameters Kp, Kd, frictionloss are fitted. The real-data FIM condition number is 1.6 to 2.7 times the multisine's on four joints (shoulder_pan 92 vs 34, shoulder_lift 49 vs 30, wrist_flex 52 vs 29, wrist_roll 88 vs 34). On elbow_flex it is about 41 times worse (1020 vs 25). Max |correlation| is 0.84 to 0.93 on real data against 0.69 to 0.82 for the multisine. The data are teleop motion, not excitation, so the conditioning is worse than a designed experiment on every joint and much worse on elbow_flex.
- **No fitted value hit a bound.** Bounds were wide (Kp in [0.5, 1000]) on purpose; none were reached.

Caveats:
- **Teleop, not excitation.** The motions are operator-driven pick-and-place, with narrow and correlated frequency content. This is not a designed identification experiment.
- **Position only.** No torque or current is logged, so armature, damping and Kp remain non-separable (see `plant.lumped` and the FIM output below).
- **SO-101 follower controller unmodelled.** The servo's internal position controller and its motion profile are not in the model. Kp, Kd and frictionloss are effective parameters of whatever the follower does, not physical quantities.
- **Units not verified.** The task treats the stored values as degrees. That is an assumption, not a checked fact. In `file-000.parquet` the commanded `shoulder_lift` hits exactly -100 in 12 frames and `elbow_flex` hits exactly 100 in 58 frames, which looks like LeRobot's normalized [-100, 100] range rather than degrees. The printed RMSE, offset and baseline figures are in the stored (native) dataset units: the adapter's pi/180 conversion is undone before the error is printed, so no 180/pi factor applies. The fitted rows are produced under the degree assumption, and the fitted Kp, Kd, frictionloss and bias are in the rad-based model, so their absolute scale depends on it. The friction term uses tanh(v/0.05 rad/s) and `bias` has absolute units, so the PD fit does not rescale simply. The fitted-vs-baseline comparisons are therefore not guaranteed to hold if the unit differs.
- **Robot type.** `meta/info.json` records `robot_type: so100_follower` while the dataset is named SO-101.
- **Gripper excluded** (reason in the output header). Grasping blocks the follower, so measured differs from commanded whatever the plant does.
- **Initial state.** Simulation starts from the commanded position at each episode start. The measured start differs from it by up to 7.28 (shoulder_pan) and 2.93 (wrist_roll), in stored units across the 50 episodes, per the start-offset line in the output above. The free run does not correct for this.
- **Not hardware validation.** These numbers show that a fitted lumped model predicts this logged teleop data better than the trivial baselines above. They do not establish hardware sysid, and the fit is local (single start at `lumped(NOMINAL)`).

## Layout

- `src/reality_bridge/sysid/`: plant (with `lumped`), excitation, fit, identifiability, report, adapters (LeRobot parquet loader)
- `scripts/real_sysid.py`: lumped fit on the SO-101 teleop log, held-out RMSE and FIM (see Real data)
- `src/reality_bridge/arena/metrics.py`
- `tests/`: sysid and metrics tests
- `scripts/smoke.py`: end-to-end run; writes `assets/sysid_heldout_overlay.png` and `assets/sysid_before_after.png`
