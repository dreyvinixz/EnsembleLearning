# A04 · Aligned predictive tensor

The canonical tensor contains the corrected probabilities of the 16 neural runs. It uses the approved monthly WIN F0 snapshot, four expanding folds, and the joint three-horizon eligibility rule. The authoritative prediction key is `instrument, session_date, decision_time, scale, fold`. Within each partition, `anchors.parquet` maps the first axis to instrument, session, UTC decision timestamp and fold. The labels are stored separately as `y_true.npy`, with the same anchor and horizon axes. See [manifest](manifest.json) for the feature contract, class mapping, fold boundaries, source identities and hashes.

| Artifact | Axes after anchor | February–April OOF | May validation |
|---|---|---|---|
| `P.npy` | architecture, strategy, horizon, seed | 26,978 × 4 × 2 × 3 × 2 | 8,121 × 4 × 2 × 3 × 2 |
| `P_avg.npy` | architecture, strategy, horizon | 26,978 × 4 × 2 × 3 | 8,121 × 4 × 2 × 3 |
| `P_group.npy` | strategy, horizon | 26,978 × 2 × 3 | 8,121 × 2 × 3 |
| `P_classical.npy` | model, horizon | 26,978 × 9 × 3 | 8,121 × 9 × 3 |
| `y_true.npy` | horizon | 26,978 × 3 | 8,121 × 3 |
| `P_legacy_audit.npy` | architecture, strategy, horizon, seed | 26,978 × 4 × 2 × 3 × 2 | 8,121 × 4 × 2 × 3 × 2 |

The neural axis order is MLP, CNN1D, LSTM and GRU; independent learning (IL) and MTL; 5m, 10m and 15m; seeds 42 and 43. Run placement uses the model identities declared by the original manifests. Seeds have equal weight in `P_avg`, then architectures have equal weight within each strategy in `P_group`. The group arrays use only corrected neural probabilities. Classical probabilities and the pre-correction neural archive are stored separately.

## Audit

Every run has 105,297 unique prediction keys. All keys and labels matched the rederived joint population, and all probabilities were finite and in [0, 1]. From the saved arrays and anchor metadata, all 1,684,752 corrected neural, 1,684,752 pre-correction neural and 947,673 classical probabilities reconstructed with exact float64 equality. For a given run and key, use its manifest axis indices, the partition's `anchor_index` and the manifest horizon order to retrieve the source probability.

The archived recovery manifests, original neural manifests and published checkpoint inventory agree on the 128 neural refit checkpoint hashes. The checkpoint identity, target list, feature order and normalizer hashes were verified. Legacy checkpoints lack some embedded fields, so their fold and snapshot associations also use the published inventory and original run manifests. For the 108 classical checkpoints, inference from the saved models reproduced the archived probabilities with maximum absolute error 0.0. The manifest records fresh checkpoint hashes for the classical files. No model was fitted. Historical B0 availability remains `NOT_EVALUATED` and June was not accessed.

## Reproduce

Run from the repository root with the original local artifacts available. The command needs PyTorch for read-only inspection of the neural checkpoints. The numerical checkpoint checks use the versions from the experiment environment.

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src python -m ensemble_learning.predictive_tensor \
  --snapshot /home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv \
  --alignment reports/dame-a02-boosting-baselines/alignment.json \
  --inventory reports/monthly-v1-corrected/execution_inventory.csv \
  --original-neural-root /home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1 \
  --output results/dame-a04-predictive-tensor-reproduction
```

Use a fresh output directory. The private artifacts are under `results/dame-a04-predictive-tensor/`, with separate `oof_feb_apr/` and `may_validation/` directories. The committed manifest records hashes for the 14 private partition files. Two independent builds produced identical hashes for all 14 files and identical manifests. Local validation passed 131 tests and Ruff.
