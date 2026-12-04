# TASK A01 — Gaussian Naive Bayes

The January–May F0 snapshot was evaluated using the existing expanding session folds, with a separate GaussianNB per horizon and fold. Median imputation and the model were fitted only on eligible training anchors. The fixed defaults and no-search decision are documented in [PROTOCOL.md](PROTOCOL.md); May was not used for model selection. The experiment used code commit `16fb741` and snapshot SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`.

## Results

| Period | Horizon | MCC | Accuracy | Macro-F1 | ROC-AUC | AP | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Feb–Apr OOF | 5m | 0.4813 | 0.7407 | 0.7406 | 0.8199 | 0.8163 | 0.2064 | 0.9093 |
| Feb–Apr OOF | 10m | 0.4476 | 0.7238 | 0.7238 | 0.7993 | 0.8032 | 0.2214 | 1.0067 |
| Feb–Apr OOF | 15m | 0.4116 | 0.7056 | 0.7047 | 0.7722 | 0.7728 | 0.2422 | 1.2290 |
| May validation | 5m | 0.4674 | 0.7343 | 0.7333 | 0.8099 | 0.7923 | 0.2043 | 0.7977 |
| May validation | 10m | 0.4343 | 0.7175 | 0.7163 | 0.7903 | 0.7708 | 0.2181 | 0.8757 |
| May validation | 15m | 0.4287 | 0.7156 | 0.7144 | 0.7809 | 0.7438 | 0.2214 | 0.9062 |

There are 26,978 OOF and 8,121 May observations per horizon. The existing metric implementation clips probabilities to [1e-7, 1-1e-7] for metric calculations, including ranking metrics; stored probabilities are unmodified. Across all 12 fits, measured fit time sums to 0.2933 seconds and prediction time to 0.0304 seconds; these are CPU model-call timings, exclude data preparation and artifact generation, and are hardware dependent. Fold timings and complete metrics are in `training_history.csv` and `metrics.json`.

## Descriptive comparison

MCC in horizon order 5m / 10m / 15m:

| Model | Feb–Apr OOF | May validation |
|---|---|---|
| GaussianNB | .4813 / .4476 / .4116 | .4674 / .4343 / .4287 |
| Majority | .0000 / .0000 / .0000 | .0000 / .0000 / .0000 |
| Logistic Regression | .5069 / .4326 / .4137 | .5224 / .4914 / .4596 |
| Random Forest | .5161 / .4598 / .4485 | .5096 / .4791 / .4587 |
| HistGradientBoosting | .5162 / .4567 / .4520 | .5276 / .4853 / .4545 |
| XGBoost | .5068 / .4418 / .4390 | .5059 / .4840 / .4497 |

GaussianNB exceeds the majority control in all cells and exceeds LR and XGBoost on OOF 10m, but has lower MCC than all four nontrivial comparators in May. These are descriptive development results; no significance or trading-profitability claim follows. `comparison.csv` contains all requested classification metrics for every baseline. `alignment.json` verifies all 105,297 keys and labels against each of the five classical and all 16 corrected neural predictions. Existing runs and predictions were read only.

## Reproduction and artifacts

From this checkout, using the existing environment and development snapshot:

```bash
PYTHONPATH=src /home/ginfolab/EnsembleLearning/.venv/bin/python -c 'from ensemble_learning.cli import walk_forward_main; walk_forward_main()' --csv /home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv --model gaussian_nb --seed 42 --results results/dame-a01-naive-bayes
```

The runner creates a fresh experiment ID. This run's full artifacts, including `predictions.parquet`, 12 fitted checkpoints, fold/session metrics and coverage, are in `results/dame-a01-naive-bayes/EXP_FB87829C21/` (ignored by Git under repository policy). The tracked manifest, resolved config, metrics, comparison and alignment hashes are alongside this report. `scripts/report_dame_a01.py` reproduces the comparison and requires the existing classical and corrected neural roots shown in the handoff.

Full suite: 119 passed, 79 warnings; Ruff passed for `src`, `tests` and the new report script. Exact prediction keys and labels matched all references. June was not accessed. B0 labels are retrospective and their post-session release is simulated: historical availability and the aggregate leakage gate remain `NOT_EVALUATED`. This experiment does not resolve that audit or evaluate the reserved final test.
