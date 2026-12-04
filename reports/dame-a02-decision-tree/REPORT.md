# TASK A02.1 — Decision Tree baseline

This run uses the corrected monthly WIN F0 snapshot and the original four expanding session folds. It starts from A01 commit `504e76d`, which contains the GaussianNB integration and report. The existing monthly baseline protocol prescribes fixed configurations. Before running, we set seed 42, `max_depth=5` and `min_samples_leaf=50`. Each horizon has its own model and median imputer fitted on eligible training anchors. May serves as external development validation. See [protocol](PROTOCOL.md) and [resolved model settings](config.yaml).

| Evaluation | Horizon | MCC | Accuracy | Macro-F1 | ROC-AUC | AP | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Feb–Apr OOF | 5m | 0.5100 | 0.7547 | 0.7543 | 0.8504 | 0.8468 | 0.1564 | 0.4709 |
| Feb–Apr OOF | 10m | 0.4553 | 0.7271 | 0.7270 | 0.8180 | 0.8082 | 0.1741 | 0.5191 |
| Feb–Apr OOF | 15m | 0.4553 | 0.7264 | 0.7262 | 0.7997 | 0.7908 | 0.1830 | 0.5467 |
| May validation | 5m | 0.5143 | 0.7553 | 0.7553 | 0.8513 | 0.8341 | 0.1553 | 0.4654 |
| May validation | 10m | 0.4831 | 0.7410 | 0.7410 | 0.8256 | 0.8034 | 0.1689 | 0.5038 |
| May validation | 15m | 0.4665 | 0.7337 | 0.7330 | 0.8060 | 0.7575 | 0.1794 | 0.5356 |

Each horizon has 26,978 OOF and 8,121 May observations. The metric implementation clips probabilities as in A01, and the Parquet stores the original probabilities. Total model fit time was 2.323 s and total inference time was 0.026 s over 12 calls each. These CPU timings include preprocessing within the model call and exclude dataset preparation, metric calculation and artifact writing. The 12 fitted trees all reached depth 5.

| Evaluation fold | Leaves, 5m | Leaves, 10m | Leaves, 15m |
|---|---:|---:|---:|
| February | 30 | 30 | 26 |
| March | 30 | 31 | 28 |
| April | 32 | 31 | 30 |
| May | 32 | 32 | 30 |

MCC by baseline, in horizon order 5m / 10m / 15m.

| Model | Feb–Apr OOF | May validation |
|---|---|---|
| Decision Tree | 0.5100 / 0.4553 / 0.4553 | 0.5143 / 0.4831 / 0.4665 |
| Majority | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| Logistic Regression | 0.5069 / 0.4326 / 0.4137 | 0.5224 / 0.4914 / 0.4596 |
| Random Forest | 0.5161 / 0.4598 / 0.4485 | 0.5096 / 0.4791 / 0.4587 |
| HistGradientBoosting | 0.5162 / 0.4567 / 0.4520 | 0.5276 / 0.4853 / 0.4545 |
| XGBoost | 0.5068 / 0.4418 / 0.4390 | 0.5059 / 0.4840 / 0.4497 |
| GaussianNB | 0.4813 / 0.4476 / 0.4116 | 0.4674 / 0.4343 / 0.4287 |

The tree had the highest MCC among these seven methods at 15m in both periods. It exceeded GaussianNB and Majority in all six cells. HistGradientBoosting led at 5m in both periods, Random Forest led at OOF 10m, and Logistic Regression led at May 10m.

All 105,297 keys and labels matched each of the six classical and all 16 corrected neural references. The reference file hashes match the A01 audit. Existing model predictions were reused. See [comparison metrics](comparison.csv) and [alignment evidence](alignment.json).

Run from the checkout with the package environment active:

```bash
PYTHONPATH=src python -c 'from ensemble_learning.cli import walk_forward_main; walk_forward_main()' \
  --csv /home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv \
  --model decision_tree --seed 42 --results results/dame-a02-decision-tree
```

The runner creates a fresh experiment ID. The completed run is `results/dame-a02-decision-tree/EXP_D7E4CCB4F4/`. Its `predictions.parquet`, fitted checkpoints, coverage and detailed metrics remain local under the repository's Git ignore rules. The tracked [manifest](manifest.json), [metrics](metrics.json) and [fit history](training_history.csv) record the input hash, code commit, configuration, fitted tree sizes and timings.

To reproduce the comparison, substitute the new experiment directory for `--experiment`:

```bash
PYTHONPATH=src python -m scripts.report_dame_a01 \
  --snapshot /home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv \
  --experiment results/dame-a02-decision-tree/EXP_D7E4CCB4F4 \
  --gaussian-nb results/dame-a01-naive-bayes/EXP_FB87829C21 \
  --classical-root /home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1 \
  --corrected-neural-root /home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-normalizer-corrected-v3 \
  --output reports/dame-a02-decision-tree
```

All 120 tests passed with 79 warnings. Ruff passed for source, tests and the comparison script. No June data was accessed. Historical B0 availability and the aggregate leakage gate remain `NOT_EVALUATED`. The run follows the simulated post-session release rule. Comparisons are descriptive and apply to the development period.
