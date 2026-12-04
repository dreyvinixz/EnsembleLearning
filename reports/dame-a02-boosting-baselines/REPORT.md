# A02.2–A02.3 · CatBoost and LightGBM

The two classifiers extend the nine-model classical WIN F0 suite on the four existing expanding session folds. Each 5m, 10m and 15m model has its own median imputer and is fitted on eligible training anchors. The settings were frozen before fitting, with seed 42 and no hyperparameter search or early stopping. May was used for evaluation only. See [fixed protocol](PROTOCOL.md) and [run manifests and resolved configurations](manifest.json).

The first CatBoost run stopped at inference because CatBoost 1.2.8 lacks the estimator tags required by this scikit-learn version. A compatibility subclass supplied the tags and fitted-state check. CatBoost was rerun with the frozen configuration and the completed LightGBM run was retained. The manifest records the separate code commits.

## Results

| Model | Period | Horizon | MCC | Accuracy | Macro-F1 | ROC-AUC | AP | Brier | Log loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | Feb–Apr OOF | 5m | 0.5327 | 0.7662 | 0.7659 | 0.8607 | 0.8674 | 0.1530 | 0.4616 |
| CatBoost | Feb–Apr OOF | 10m | 0.4825 | 0.7412 | 0.7412 | 0.8256 | 0.8282 | 0.1711 | 0.5103 |
| CatBoost | Feb–Apr OOF | 15m | 0.4718 | 0.7359 | 0.7359 | 0.8159 | 0.8213 | 0.1758 | 0.5243 |
| CatBoost | Feb–Apr OOF | macro | 0.4957 | 0.7478 | 0.7476 | 0.8341 | 0.8390 | 0.1666 | 0.4987 |
| CatBoost | May validation | 5m | 0.5233 | 0.7619 | 0.7616 | 0.8607 | 0.8578 | 0.1519 | 0.4571 |
| CatBoost | May validation | 10m | 0.4907 | 0.7457 | 0.7450 | 0.8326 | 0.8262 | 0.1672 | 0.4998 |
| CatBoost | May validation | 15m | 0.4700 | 0.7360 | 0.7350 | 0.8133 | 0.7915 | 0.1765 | 0.5256 |
| CatBoost | May validation | macro | 0.4947 | 0.7479 | 0.7472 | 0.8356 | 0.8252 | 0.1652 | 0.4941 |
| LightGBM | Feb–Apr OOF | 5m | 0.5201 | 0.7600 | 0.7598 | 0.8601 | 0.8673 | 0.1521 | 0.4552 |
| LightGBM | Feb–Apr OOF | 10m | 0.4726 | 0.7362 | 0.7362 | 0.8240 | 0.8285 | 0.1711 | 0.5069 |
| LightGBM | Feb–Apr OOF | 15m | 0.4650 | 0.7324 | 0.7324 | 0.8151 | 0.8209 | 0.1758 | 0.5223 |
| LightGBM | Feb–Apr OOF | macro | 0.4859 | 0.7429 | 0.7428 | 0.8331 | 0.8389 | 0.1663 | 0.4948 |
| LightGBM | May validation | 5m | 0.5234 | 0.7617 | 0.7616 | 0.8621 | 0.8599 | 0.1508 | 0.4515 |
| LightGBM | May validation | 10m | 0.4907 | 0.7457 | 0.7451 | 0.8342 | 0.8290 | 0.1659 | 0.4935 |
| LightGBM | May validation | 15m | 0.4631 | 0.7322 | 0.7314 | 0.8135 | 0.7922 | 0.1763 | 0.5232 |
| LightGBM | May validation | macro | 0.4924 | 0.7465 | 0.7460 | 0.8366 | 0.8270 | 0.1643 | 0.4894 |

## Classical comparison

Period macro-average metrics appear in the order MCC / Brier / Log loss. Efficiency totals combine the 12 fitted models per method.

| Model | Feb–Apr OOF | May validation | Fit (s) | Inference (s) | Checkpoints (KiB) |
|---|---|---|---:|---:|---:|
| Majority | 0.0000 / 0.4960 / 7.9947 | 0.0000 / 0.5226 / 8.4239 | 0.015 | 0.0037 | 14.7 |
| GaussianNB | 0.4468 / 0.2233 / 1.0483 | 0.4435 / 0.2146 / 0.8599 | 0.293 | 0.0304 | 31.5 |
| Logistic Regression | 0.4511 / 0.1908 / 0.5949 | 0.4911 / 0.1732 / 0.5227 | 4.291 | 0.0319 | 36.9 |
| Decision Tree | 0.4735 / 0.1711 / 0.5123 | 0.4880 / 0.1679 / 0.5016 | 2.323 | 0.0262 | 86.2 |
| Random Forest | 0.4748 / 0.1685 / 0.5004 | 0.4825 / 0.1661 / 0.4909 | 61.273 | 0.8240 | 399186.7 |
| HistGradientBoosting | 0.4750 / 0.1691 / 0.5018 | 0.4891 / 0.1652 / 0.4905 | 1.424 | 0.0591 | 2276.2 |
| XGBoost | 0.4625 / 0.1744 / 0.5179 | 0.4799 / 0.1684 / 0.4990 | 1.956 | 0.0638 | 1234.5 |
| CatBoost | 0.4957 / 0.1666 / 0.4987 | 0.4947 / 0.1652 / 0.4941 | 5.488 | 0.0430 | 516.2 |
| LightGBM | 0.4859 / 0.1663 / 0.4948 | 0.4924 / 0.1643 / 0.4894 | 3.176 | 0.2344 | 2093.7 |

Both new models had higher observed OOF macro MCC than the seven prior baselines. Their OOF macro Brier and log loss were also lower. May differences are descriptive and can vary by horizon or metric.

All 105,297 prediction keys and labels matched the approved snapshot population for each new and prior model. This verifies exact alignment between the two new runs, the seven prior classical runs and all 16 corrected neural runs. Saved reference prediction hashes were checked against the Decision Tree audit. The February–April OOF period contains 26,978 observations per horizon. May contains 8,121. The macro rows are unweighted means across horizons. Scoring uses the existing probability clipping and 0.5 decision threshold. Parquet stores the original probabilities. See [alignment evidence](alignment.json), [all metrics](metrics.json) and [consolidated data](comparison.csv).

The fit and inference figures are sums of recorded model calls, including preprocessing within those calls. They exclude source loading, feature preparation, scoring and checkpoint writing. Checkpoint sizes are summed serialized pipeline bytes. The period-specific macro costs are means of the three horizon totals. These are observed costs across separate runs with different software versions, threading behavior and system load. Both new training configurations request one CPU thread. CatBoost inference uses its native default thread setting. See [efficiency data](efficiency.csv).

Historical B0 release and the aggregate leakage gate remain NOT_EVALUATED. The study uses simulated post-session label availability. June was not accessed. The comparisons are descriptive, and May does not establish a definitive winner.

## Reproduce

With the repository environment active, install the pinned model dependencies and plotting extra:

```bash
python -m pip install -e '.[dev,plots]'
snapshot=/home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv
for model in catboost lightgbm; do
  ensemble-walk-forward --csv "$snapshot" --model "$model" --seed 42 \
    --results "results/dame-a02-boosting-baselines/$model"
done
```

The runner creates new experiment IDs. Substitute them for the corresponding directories below to regenerate the summaries:

```bash
archive=/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results
python -m scripts.report_dame_a02_boosting --snapshot "$snapshot" \
  --classical-root "$archive/monthly-v1" \
  --corrected-neural-root "$archive/monthly-v1-normalizer-corrected-v3" \
  --reference-alignment reports/dame-a02-decision-tree/alignment.json \
  --gaussian-nb results/dame-a01-naive-bayes/EXP_FB87829C21 \
  --decision-tree results/dame-a02-decision-tree/EXP_D7E4CCB4F4 \
  --catboost results/dame-a02-boosting-baselines/catboost/EXP_2B67F9B3A0 \
  --lightgbm results/dame-a02-boosting-baselines/lightgbm/EXP_B3DA6190E4 \
  --output reports/dame-a02-boosting-baselines
```

The two experiment directories contain Git-ignored `predictions.parquet` files, 12 checkpoints per model, coverage, and fold and session metrics. The MCC comparison is available in [PDF](mcc_comparison.pdf) and [PNG](mcc_comparison.png).
