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

## Feature checklist

Status: **done** = code and a passing test (or smoke assertion) exist; **partial** = code exists without a dedicated test; **planned** = not implemented.

sysid
- [x] Parametric PD joint plant: Coulomb friction, viscous damping, armature, Kp/Kd, torque bias, command delay (`sysid/plant.py`; tests: static bias offset, vectorized joints, command delay)
- [x] Persistent-excitation multisine (`sysid/excitation.py`; seeded determinism test)
- [partial] Chirp and step held-out trajectories (`chirp_ref`, `steps`; exercised by smoke, no unit test)
- [x] Local bounded least-squares identification, `scipy.optimize.least_squares` trf (`sysid/fit.py`; noise-free recovery test)
- [ ] Global differential-evolution optimizer
- [x] Finite-difference sensitivity Jacobian, Fisher information, correlation matrix, Cramér-Rao std, rank-deficiency flags (`sysid/identifiability.py`; tests: collinear pair flagged, armature degeneracy flagged, well-conditioned set not flagged)
- [x] Held-out before/after report on a synthetic pseudo-real plant (`sysid/report.py`; smoke assertion, same-seed determinism test)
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
- [x] Wilson score interval (`arena/metrics.py`; known-value test, 50/100 gives (0.4038, 0.5962))
- [x] Bradley-Terry / Elo fit with percentile bootstrap CI (`elo_ratings`; winner-ranks-first and seed determinism tests)
- [x] Spearman rank correlation (`spearman`; tests)
- [x] MMRV, SIMPLER-style mean maximum rank violation (`mmrv`; identical-ranking and swapped-pair tests)
- [x] Exact McNemar test (`mcnemar_exact`; known-value test)
- [ ] Pearson correlation
- [ ] MuJoCo task suite and domain-shift twins
- [ ] Policy interface and baselines
- [ ] Bootstrap CIs for policy success rates
- [ ] Blind randomized A/B protocol
- [ ] Failure taxonomy
- [ ] Regression diff report

## Verified results

Synthetic pseudo-real plant, not real hardware; pending physical hardware validation. Command: `.venv/bin/python scripts/smoke.py`, seed 0, device cpu. Wall time 1.22 s (`time` on the same command). Output copied from the run:

```
== sysid: synthetic pseudo-real plant ==
Synthetic pseudo-real plant (not real hardware); device=cpu; seed=0
free params: armature, damping, frictionloss, Kp
  armature     true=0.0800 identified=0.0122
  damping      true=0.3500 identified=0.0753
  frictionloss true=0.6000 identified=0.5653
  Kp           true=40.0000 identified=37.4838
held-out step   RMSE before=0.06665 after=0.00199 reduction=97.0%
held-out chirp  RMSE before=0.07290 after=0.00202 reduction=97.2%
Cramer-Rao std (multisine): armature=39.69, damping=159.9, frictionloss=22.05, Kp=1470
Cramer-Rao std (ramp):      armature=823.4, damping=3316, frictionloss=457.4, Kp=3.05e+04
max |correlation| multisine=1.0000 ramp=1.0000

== arena metrics: toy example ==
wilson_ci(50,100) = (0.4038, 0.5962)
mmrv(sim, real) = 0.1600
spearman(sim, real) = 0.8000
mcnemar_exact(7, 2) = 0.1797
elo pi0 = 1672.9 [1549.6, 2110.6]
elo pi1 = 1464.8 [1180.7, 1597.7]
elo pi2 = 1362.4 [1160.6, 1483.7]

assertions passed: min held-out RMSE reduction = 97.0% (>= 50%); multisine CR std < ramp CR std for all params
```

Reading the numbers:
- Armature, damping and Kp are not individually identified. With Kd fixed, the model has an exact 1-D degeneracy: parameter sets (armature, Kp, damping, frictionloss) that scale by (1+armature) produce identical trajectories (max difference 2.4e-16 in a check). The FIM flags it, and the Cramér-Rao std values are large. Held-out prediction still improves because predictions are invariant along that direction. Separating armature needs measured torque or current, which is not in this model.
- Multisine CR std is lower than naive ramp CR std for all four parameters in this run. Max |correlation| is about 1.0 for both, because of the structural degeneracy above, so that metric does not separate the two excitations.
- The held-out RMSE is measured against noisy synthetic measurements (sigma 0.002 rad), so the after-error includes that noise floor.

Pytest: `.venv/bin/python -m pytest -q` gives `16 passed in 0.96s`.

## Layout

- `src/reality_bridge/sysid/`: plant, excitation, fit, identifiability, report
- `src/reality_bridge/arena/metrics.py`
- `tests/`: sysid and metrics tests
- `scripts/smoke.py`: end-to-end run; writes `assets/sysid_heldout_overlay.png` and `assets/sysid_before_after.png`
