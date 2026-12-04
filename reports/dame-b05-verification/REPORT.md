# B05 · Mathematical, numerical and temporal verification

**PASS for all 15 audit gates.** Read-only replay of 36 archived checkpoints reproduced all stored advantage estimates, IL weights and final probabilities exactly. Independent recalculation matched 2,328 published scalar metrics with maximum absolute error zero. These checks establish correctness of the tested implementation and archived results. They do not establish predictive effectiveness.

## PASS / FAIL matrix

Tolerances are absolute with zero relative tolerance unless an exact check is specified. Full per-checkpoint and per-metric evidence is in [verification.json](verification.json).

| Gate | Result | Acceptance criterion | Observed evidence |
|---|---|---|---|
| Brier identity, sign, regularized objective and convex optimum | PASS | Identity and expansion ≤ 2×10⁻¹⁵; sign, feasible interval and bounds exact | Identity error 1.11×10⁻¹⁶; expansion error 3.63×10⁻¹⁶; zero error for realized convex projection |
| Numerical minimization on [0, 1] | PASS | Weight error ≤ 10⁻⁷; normalized objective error ≤ 10⁻¹³ | 1,024 cases; maximum weight error 5.48×10⁻⁹; objective error 2.78×10⁻¹⁷ |
| Zero and near-zero disagreement | PASS | Exact neutral weight at equality; prescribed weights and exact convex bounds at nonzero extremes | Weights 0.5, 0.75, 0.25 and 1.0 for the documented zero, adjacent-float and subnormal cases |
| Architecture and horizon ordering | PASS | Exact signed differences and contrasts; group mean and variance ≤ 2×10⁻¹⁵; model outputs ≤ 10⁻¹² on synthetic permutations | Exact differences and contrasts; group mean error 1.11×10⁻¹⁶, variance error 1.39×10⁻¹⁷; model permutation test passed |
| Shared objective and limiting cases | PASS | The augmented least-squares and independent/fully shared reference fits agree to 10⁻¹² | Existing synthetic tests passed; the effective degrees-of-freedom trace also agrees |
| Source manifests and archived artifacts | PASS | Exact SHA-256 | Verified two pinned manifests, 21 public outputs, 38 private files, implementation/report/protocol hashes and B02/A04 input provenance |
| Session chronology and availability | PASS | Exact archived session lists and counts; strict simulated release before cutoff | Both outer folds and all six inner blocks passed; smallest margin 15 h 58 min |
| Train-only preprocessing and outcome isolation | PASS | Exact history counts and unchanged selection/predictions under same-fold label flips; scaler moments ≤ 10⁻¹² | 30 saved outer scalers had zero moment error; synthetic inner scalers and March/April perturbation tests passed |
| B03/B04 panel alignment | PASS | Exact keys, labels, order, specialist probabilities, and shared archived rows; exact convex bounds | 688,320 B03 and 573,600 B04 rows checked; 19,120 distinct evaluation anchors per horizon |
| B03/B04 recorded selections | PASS | Exact candidate counts and selected/fitted settings; pooled score error ≤ 10⁻¹⁵ | 1,104 B03 and 528 B04 score rows; maximum pooled error 5.55×10⁻¹⁷ |
| B03 inference replay | PASS | Advantage ≤ 10⁻¹², weights ≤ 10⁻¹⁰, probabilities ≤ 10⁻¹²; strict-clipping flags exact | 30 checkpoints, 286,800 replayed estimates/weights/probabilities; all errors zero |
| B04 inference replay | PASS | Same inference tolerances; feasible endpoints and outside flags exact | Six shared checkpoints, 172,080 replayed estimates/weights/probabilities; all errors zero |
| B03/B04 metric recalculation | PASS | Per-fold, per-horizon, pooled and macro score errors ≤ 10⁻¹⁴ | 1,248 B03 and 1,080 B04 scalar metrics checked; all errors zero |

The numerical solver independently minimized the regularized weight objective on the convex interval, also evaluating both boundaries. Positive delta identifies lower IL Brier loss. The feasible interval is given by the two Brier deltas for binary outcomes. The near-zero probes include a positive subnormal distance whose square underflows to zero; the stored weight logic remained finite and respected the convex interval. No discrepancy requiring a code or result change was found.

## Temporal evidence

February supplied the initial meta-learning history of 7,858 anchors in 17 sessions. March contributed 10,091 evaluation anchors in 22 sessions. April contributed 9,029 in 20 sessions. Their evaluation anchors and sessions did not overlap. March outcomes are eligible for April training after the simulated release, but were excluded from March fitting and selection. The last assumed releases before the outer evaluations were February 27 at 21:02 UTC and March 31 at 21:02 UTC. The corresponding first evaluation decisions were March 2 and April 1 at 13:00 UTC. Inner cutoffs and all counts are recorded in the verification artifact.

The April and March label-perturbation tests ran on synthetic arrays and checked the predictions and selections of the corresponding month. The real-data audit checked the fitted outer scaler moments directly against the preceding eligible history and verified the archived inner scores, recorded minima and resulting settings. Inner checkpoints were not reconstructed or fitted from the real data. The simulated cutoff test does not establish historical B0 label availability, which remains **NOT_EVALUATED**.

## Scientific limitations retained

- Pooled delta R² relative to the historical mean is **−0.0371 for DAME-L** and **−0.0187 for structured DAME-S**. Sharing reduced the error relative to DAME-L but did not beat the historical constant on this target.
- Strict weight clipping reached **61.00%** and **44.43%** on the pooled horizon macros. Estimated advantages fell outside their binary-outcome feasible intervals in **20.23%** and **17.85%** of the matched rows by the same aggregation. The former is a property of the weighting rule applied to the estimates; the latter measures the estimates before weighting.
- All six primary DAME-L horizon fits selected the upper alpha bound. Both structured DAME-S joint fits selected the upper bound for both penalties. Capacity and penalty-equivalence controls remain unestablished.
- The frozen groups disagreed on **4.97%–6.37%** of OOF classifications and had residual correlations of **0.9948–0.9966**. Their limited diversity and the small exploratory Brier differences warrant retaining the negative results. This audit makes no prospective performance claim.

## Reproduce

Run from the repository root with the project environment active. The command uses the existing private archives, runs the targeted tests on synthetic data and writes only the verification artifact.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
python -m ensemble_learning.dame_verification \
  --b02-root results/dame-b02-structured-disagreement \
  --b02-manifest reports/dame-b02-structured-disagreement/manifest.json \
  --a04-oof results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --b03-root results/dame-b03-linear --b03-report reports/dame-b03-linear \
  --b04-root results/dame-b04-shared --b04-report reports/dame-b04-shared \
  --output /tmp/dame-b05-verification.json
```

The synthetic verification ran 17 tests. The full local suite passed 165 tests and Ruff passed. May and June were not accessed. The archived models and experimental results were preserved. No real-data model was fitted or tuned.
