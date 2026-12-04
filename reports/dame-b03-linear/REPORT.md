# B03 · DAME-L conditional advantage

On **19,120 held-out March–April anchors per horizon**, DAME-L reduced macro Brier from **0.170746 to 0.170569** versus uniform IL/MTL. The historical constant-advantage estimator reached **0.170574**, within 0.000005 of DAME-L. DAME-L's macro delta R² was **−0.0371** relative to that constant predictor, with negative R² in all six outer fold × horizon cells. The small aggregation gain over uniform coexists with poorer conditional advantage estimation under squared error.

## Chronological evaluation

The comparison uses B02 seed_mean and the pinned B02/A04 hashes. The selected B02 input files verify the exact feature schemas, anchor order, group probabilities and targets. CatBoost and LightGBM come from the A04 classical OOF array, aligned to the same anchors. No specialist was fitted.

The fitted response is `delta = (y − p_MTL)² − (y − p_IL)²`. The gate uses `w = clip(0.5 + A_hat / [2(d² + lambda)], 0, 1)` and `p = w p_IL + (1 − w) p_MTL`. Here `d = p_IL − p_MTL`. At exact zero disagreement, `w = 0.5`. On the realized outcome, changing the IL weight from 0.5 to w changes Brier loss by `d²(w − 0.5)² − delta(w − 0.5)`. Replacing delta by its estimate and adding the penalty `lambda(w − 0.5)²` yields the specified clipped weight.

| Outer evaluation | Train anchors / sessions | Eval anchors / sessions | Inner train → validation sessions |
|---|---:|---:|---|
| March | 7,858 / 17 | 10,091 / 22 | 8→3, 11→3, 14→3 |
| April | 17,949 / 39 | 9,029 / 20 | 19→7, 26→7, 33→6 |

Before fitting, [the protocol](PROTOCOL.md) fixed the warm-up, complete-session splits, candidate grids and tie rules. All four Ridge variants use the same split and candidate budgets. Each inner scaler and Ridge is fitted only on its training rows. Inner pooled delta MSE selects alpha; pooled Brier selects lambda for the chosen alpha. The same lambda grid is applied to the historical-mean delta estimator. The chosen settings are refitted on the outer history. The manifest records exact sessions and simulated label availability cutoffs; all split and pooled scores are in [hyperparameter_selection.csv](hyperparameter_selection.csv). For sign accuracy, zero is a distinct sign and only matches zero.

## Results

Unweighted horizon macro-averages. March–April is pooled within each horizon before that macro-average.

| Method | March Brier | April Brier | Pooled Brier | Pooled MCC |
|---|---:|---:|---:|---:|
| IL group | 0.167156 | 0.175357 | 0.171029 | 0.489545 |
| MTL group | 0.167183 | 0.175044 | 0.170895 | 0.491604 |
| Uniform IL/MTL | 0.166945 | 0.174993 | 0.170746 | 0.492403 |
| Best fixed, historical | 0.166954 | 0.174915 | 0.170713 | 0.491811 |
| Static convex, historical | 0.166993 | 0.174891 | 0.170723 | 0.491162 |
| CatBoost | 0.161878 | 0.169048 | 0.165264 | 0.498531 |
| LightGBM | 0.162049 | 0.168677 | 0.165179 | 0.490254 |
| Constant historical delta | 0.166836 | 0.174752 | 0.170574 | 0.492810 |
| Ridge LOCAL_RAW | 0.166683 | 0.175102 | 0.170658 | 0.491117 |
| Ridge FULL_RAW | 0.166652 | 0.174965 | 0.170578 | 0.492605 |
| Ridge FULL_STRUCTURED | 0.166897 | 0.174842 | 0.170649 | 0.491774 |
| DAME-L FULL_RAW_STRUCTURED | 0.166751 | 0.174836 | 0.170569 | 0.492287 |

For pooled DAME-L, macro log loss was 0.515489, accuracy 0.746095, macro-F1 0.746006, ROC-AUC 0.831467 and average precision 0.831037. Macro delta MSE was 0.000748, MAE 0.018595 and sign accuracy 50.98%. The full [comparison](comparison.csv) reports these metrics for all applicable methods by fold and horizon. It preserves the April 10m Brier deterioration versus uniform (0.000445) and the slightly lower pooled MCC versus uniform (−0.000116). DAME-L beat the constant on Brier in March and trailed it in April. Both archived boosting baselines had lower pooled Brier.

| Outer fold | Horizon | Selected alpha | Selected lambda | Strict clip rate | Delta R² vs constant |
|---|---|---:|---:|---:|---:|
| March | 5m | 1000 | 0 | 94.77% | −0.0299 |
| March | 10m | 1000 | 0.1 | 0.00% | −0.0802 |
| March | 15m | 1000 | 0.001 | 82.82% | −0.0282 |
| April | 5m | 1000 | 0 | 95.99% | −0.0020 |
| April | 10m | 1000 | 0.0001 | 88.46% | −0.0605 |
| April | 15m | 1000 | 0.01 | 4.62% | −0.0278 |

The primary standardized matrix had rank 45 in both outer histories. Effective degrees of freedom were 27.91 in March and 34.98 in April, including the unpenalized intercept. The [fit table](fits.csv) reports all variants' ranks, effective degrees of freedom, settings and local CPU timings. Across the six primary fits, tuning took about 2.4 s, refitting 0.23 s and inference 0.02 s. Archived classifier fit and inference times were not remeasured. The [weight table](weights.csv) reports quantiles, exact boundary rates and strict clipping rates. Several horizons saturated frequently even with alpha at the top of the frozen grid. No capacity or penalty equivalence is claimed across representations.

## Reproduce

From the checkout with the project environment active:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
python -m ensemble_learning.dame_linear_report \
  --b02-root results/dame-b02-structured-disagreement \
  --b02-manifest reports/dame-b02-structured-disagreement/manifest.json \
  --a04-oof results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --private-output results/dame-b03-linear-reproduction \
  --report-output /tmp/dame-b03-report
```

The repeat run matched the Parquet prediction and all fitted checkpoint hashes. The completed run’s Parquet predictions and fitted meta-models are under `results/dame-b03-linear/`, outside Git. The [manifest](manifest.json) records hashes, fold boundaries, grids and settings. Figures: performance [PNG](performance.png) · [PDF](performance.pdf), and weight distributions [PNG](weight_distribution.png) · [PDF](weight_distribution.pdf). See also [machine-readable metrics](metrics.json) and the [Portuguese summary](RESUMO.md).

May, June and legacy probabilities were not accessed. These exploratory results are conditional on simulated post-session labels. Historical B0 availability remains `NOT_EVALUATED`.
