# B04 · DAME-S shared conditional advantage

On **19,120 matched March–April OOF anchors per horizon**, DAME-S FULL_RAW_STRUCTURED reduced the macro delta MSE by **0.0000138** relative to DAME-L (about 1.8%). It still had **0.0000119 higher MSE** than the historical constant delta and negative out-of-sample delta R². Its macro Brier was **0.170561** versus **0.170569** for DAME-L and **0.170574** for constant delta. This small pooled Brier difference combined a deterioration in March with an improvement in April.

## Design and validation

B04 reuses B03's exact February→March and February–March→April outer and inner session boundaries. The 10,091 March and 9,029 April anchors per horizon share the same ordered keys and labels across the ten methods. The loader checked B02 and A04 input hashes, regenerated the feature views from the raw probabilities, verified group probabilities and targets, and checked the B03 archive and report hashes. The scores of the seven archived methods reproduced the published B03 values. Only seed_mean was used. The specialists were not retrained.

For standardized features `z`, the fit estimates `A_hat[h] = b[h] + z·beta_shared + z·u[h]`. It minimizes joint squared error plus `alpha_shared ||beta_shared||² + alpha_specific Σ_h ||u[h]||²`. Centering outcomes per horizon eliminates the unpenalized intercepts during the solve. A centered SVD separates the horizon mean and contrast components: with H horizons, the mean coefficient has effective penalty `alpha_mean = (1/alpha_specific + H/alpha_shared)^(-1)`, and contrasts use `alpha_specific`. The shared block receives fraction `H alpha_mean / alpha_shared` of the mean coefficient. This yields the independent limit as the shared penalty tends to infinity and the fully shared limit as the specific penalty tends to infinity. Each scaler and decomposition use eligible training anchors only.

The [frozen protocol](PROTOCOL.md) specified nine penalty pairs per partial-pooling representation and three for the fully shared control, using the same three inner blocks. Selection starts with pooled delta MSE, followed by five lambda candidates per horizon using inner Brier. These budgets and effective degrees of freedom are reported as observed. They do not establish equivalent capacity or penalties to B03. B04 uses B03's analytical weighting without changes, including weight 0.5 at exact zero disagreement.

## Matched results

The table shows observation-weighted metrics per horizon averaged equally across horizons. The pooled column first combines March and April anchors within each horizon.

| Method | March Brier | April Brier | Pooled Brier | Pooled MCC | Pooled delta MSE | Pooled delta R² |
|---|---:|---:|---:|---:|---:|---:|
| IL | 0.167156 | 0.175357 | 0.171029 | 0.489545 | — | — |
| MTL | 0.167183 | 0.175044 | 0.170895 | 0.491604 | — | — |
| Uniform IL/MTL | 0.166945 | 0.174993 | 0.170746 | 0.492403 | — | — |
| Historical constant delta | 0.166836 | 0.174752 | 0.170574 | 0.492810 | 0.000722 | 0.0000 |
| DAME-L | 0.166751 | 0.174836 | 0.170569 | 0.492287 | 0.000748 | −0.0371 |
| Fully shared Ridge | 0.166890 | 0.174864 | 0.170656 | 0.492564 | 0.000729 | −0.0099 |
| DAME-S FULL_RAW | 0.166677 | 0.175006 | 0.170610 | 0.491863 | 0.000748 | −0.0389 |
| DAME-S FULL_RAW_STRUCTURED | 0.166830 | 0.174731 | 0.170561 | 0.492448 | 0.000734 | −0.0187 |
| CatBoost | 0.161878 | 0.169048 | 0.165264 | 0.498531 | — | — |
| LightGBM | 0.162049 | 0.168677 | 0.165179 | 0.490254 | — | — |

The structured model improved delta MSE versus DAME-L in all six fold–horizon cells. It had higher March Brier by 0.000079 and lower April Brier by 0.000104. The fully shared model had lower pooled delta MSE than either partial-pooling variant but higher Brier than DAME-L. The raw partial-pooling control also had higher pooled Brier than DAME-L. The structured model's pooled MCC rose 0.000161 versus DAME-L and fell 0.000362 versus constant delta. CatBoost and LightGBM retained lower Brier. [Exact paired differences](paired_differences.csv) · [All fold, horizon and macro metrics](comparison.csv)

## Regularization, weights and costs

The structured model selected shared/specific penalties **1000/10000** in both outer folds, the top of both frozen grids. The training feature rank was 45 of 72 and joint effective degrees of freedom were **60.99** (March) and **80.47** (April), including all three intercepts. Per-horizon equivalent degrees of freedom were **20.33** and **26.82**. Shared coefficient norms were **0.01150** and **0.01005**, with specific norms spanning **0.00205–0.00388** across months and horizons on the scaled feature coordinates. [Selected fits](fits.csv) · [Coefficient and rank summaries](fit_summary.csv) · [All inner scores](hyperparameter_selection.csv)

| Horizon | Lambda March / April | Strictly clipped, DAME-S / DAME-L | Advantage outside feasible interval, DAME-S / DAME-L |
|---|---|---|---|
| 5m | 0 / 0.0001 | 92.80% / 95.35% | 15.40% / 18.01% |
| 10m | 0.1 / 0.01 | 1.91% / 41.77% | 20.47% / 21.31% |
| 15m | 0.1 / 0.001 | 38.57% / 45.89% | 17.67% / 21.38% |
| Macro | — | 44.43% / 61.00% | 17.85% / 20.23% |

The interval uses the two possible deltas for binary labels 0 and 1 at the same group probabilities. Values outside it are counted before applying the weighting rule. Clipping and boundary saturation are tracked separately; their rates coincide in the displayed rows. A reduction in clipping cannot be attributed to pooling alone because lambda is selected separately for each method and horizon. [Full weight diagnostics](weight_diagnostics.csv)

In this CPU run, the two structured DAME-S folds took about 0.19 s for tuning, 0.06 s for refitting and 0.01 s for inference. The joint-fit and joint-prediction costs are reported once per fold, alongside horizon-specific aggregation times. Archived costs come from B03. DAME-S reuses each split's SVD across candidates; timing differences also reflect implementation and run conditions. [Costs](costs.csv)

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
python -m ensemble_learning.dame_shared_report \
  --b02-root results/dame-b02-structured-disagreement \
  --b02-manifest reports/dame-b02-structured-disagreement/manifest.json \
  --a04-oof results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --b03-root results/dame-b03-linear --b03-report reports/dame-b03-linear \
  --private-output results/dame-b04-shared-reproduction \
  --report-output /tmp/dame-b04-report
```

Private predictions and six checkpoints are in `results/dame-b04-shared/`, outside Git. Repeat execution produced the same prediction and checkpoint hashes and identical selection and metric tables. [Manifest](manifest.json) · [Metrics](metrics.json) · [Resumo](RESUMO.md) · Performance [PDF](performance.pdf) / [PNG](performance.png) · Weight diagnostics [PDF](weight_diagnostics.pdf) / [PNG](weight_diagnostics.png).

May, June and legacy probabilities were not accessed. Historical B0 availability remains `NOT_EVALUATED`. These results are exploratory and conditional on the simulated post-session release.
