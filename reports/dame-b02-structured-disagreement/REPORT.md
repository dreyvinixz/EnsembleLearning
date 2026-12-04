# B02 · Structured predictive disagreement

The B01 loader verified the pinned A04 manifest, hashes, axes and aggregate probabilities for **26,978 February–April OOF anchors**. The build uses three variants on exactly the same anchor order: `seed_mean`, `seed_42` and `seed_43`. All features are deterministic functions of the corrected probabilities for the same anchor. They provide different representations of those probabilities and add no predictive information to the full raw inputs.

| Feature set | Columns per target | Order | Numerical rank, all variants |
|---|---:|---|---:|
| LOCAL_RAW | 8 | Target horizon, then architecture, then strategy | 8 |
| FULL_RAW | 24 | Horizon, then architecture, then strategy | 24 |
| LOCAL_STRUCTURED | 12 | Target horizon block defined below | 11 |
| FULL_STRUCTURED | 48 | Three local blocks, then 12 cross-horizon contrasts | 33 |
| FULL_RAW_STRUCTURED | 72 | FULL_RAW followed by FULL_STRUCTURED | 45 |

For every target, the shape is **26,978 × columns**. The three full matrices are identical across target horizons and stored once per variant. Horizon order is 5m, 10m, 15m. Architecture order is MLP, CNN1D, LSTM, GRU. Strategy order is independent (IL), MTL. Raw columns are named `p__{architecture}__{strategy}__{horizon}`.

The 12 columns in each local structured block are:

1. Four `d__{architecture}__{horizon}`, with `d = p_IL − p_MTL`.
2. Four `abs_d__{architecture}__{horizon}`, with `abs(d)`.
3. `d__group__{horizon}` and `abs_d__group__{horizon}`. The group signed difference subtracts the MTL probability from the IL probability after a uniform architecture mean within each strategy. Its absolute value is the absolute group difference.
4. `var__independent__{horizon}` and `var__mtl__{horizon}`, the population variance (`ddof=0`) of the four architecture probabilities within a strategy at the horizon.

Each `j__{architecture}__{h}__minus__{k}` is `J[a,h,k] = d[a,h] − d[a,k]`. Contrasts are ordered by architecture, then (5m,10m), (5m,15m), (10m,15m). The reusable extractor also exposes both orientations through its contrast tensor. Reversing a pair reverses its sign. This orientation convention is fixed in the schema and independent of the data.

## Distribution and redundancy audit

All 27 stored feature matrices had finite values and **zero constant columns**. The [distribution table](feature_distributions.csv) records the range, mean, standard deviation, 5th/50th/95th percentiles and fraction of exact zeros for every column. For the seed mean, the median absolute group disagreement at 5/10/15m was **0.01849 / 0.01835 / 0.01650** in probability units. Its 95th percentiles were **0.08300 / 0.10055 / 0.07369**.

The observed rank follows from the fixed definitions. The signed group difference equals the mean of the four signed architecture differences, giving one dependence per local block. The 12 contrasts are linear combinations of the signed columns, giving 15 total dependencies in FULL_STRUCTURED after including the three group relations. FULL_RAW_STRUCTURED adds 12 more dependencies because each signed architecture difference is already a difference of raw columns. [Rank audit](linear_redundancy.json) uses the uncentered SVD rank with tolerance `max(shape) × machine epsilon × largest singular value`. It leaves every column in place. Absolute values and variances are also deterministic functions, even where they increase linear rank.

## Separate targets and reconstruction

Each variant stores its group probabilities separately as [anchor, strategy, horizon], shape **26,978 × 2 × 3**. The target directory contains shared binary labels and variant-specific `delta = (y − p_MTL)² − (y − p_IL)²` and `d_squared = (p_IL − p_MTL)²`, all [anchor, horizon], shape **26,978 × 3**. The extractor accepts only probabilities. Changing the labels changes the saved labels and Δ, while predictive feature bytes, group probabilities and squared group disagreement stay identical. The Brier identity held with maximum absolute error **1.11 × 10⁻¹⁶**.

The private `anchors.parquet` is byte-identical to the A04 OOF anchor file, and `anchor_index` is the row index for every matrix. Each array was reloaded and compared exactly. Two independent builds agreed on **38 private output hashes** and on the aggregate diagnostics. The [manifest](manifest.json) records source hashes, private artifact paths, exact ordered column names and target-to-matrix mappings.

## Reproduce

Run from the repository root with the project environment active and with a fresh private output path:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
python -m ensemble_learning.structured_disagreement \
  --partition results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --output results/dame-b02-structured-disagreement-reproduction \
  --report-output /tmp/dame-b02-reproduction
```

Private outputs from the completed run are under `results/dame-b02-structured-disagreement/` and ignored by Git. May, June and legacy probabilities were not opened. No scalers, selectors or models were fitted. Historical B0 availability remains `NOT_EVALUATED`.
