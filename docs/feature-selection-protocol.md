# Feature selection and extraction protocol (Task D)

## Snapshot contracts

F0 is identified by SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`; its historical alphabetical feature order is retained for old checkpoints. F1 is identified by SHA-256 `ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294`; its ordered allowlist is read from the pinned `reports/win_f1_v2/manifest.json`. The snapshot hash, manifest hash, schema and requested order must all match. No F0 artifact is rewritten. F2–F5 will be separate contracts derived from the authorized source contract and a fitted transform manifest.

## Train-only fitting

Each selector implements `fit(X_train, y_train)` and freezes its imputer/ranking/parameters; `transform` accepts the same ordered source columns and never refits. Only eligible training anchors enter supervised selectors. Internal validation, OOF, May and June are excluded from fit. For multi-target comparisons, run one selector per target or a declared shared policy using training labels only. An anchor label is never copied to candles in its sequence. The selected columns are subsequently applied at every candle time step; this is an anchor-based selection policy, not evidence that repeated candle-level labels were available.

## Methods and initial parameters

- Mutual Information: `mutual_info_classif`, continuous columns, fixed seed, top-k by descending MI; ties break by canonical source order.
- mRMR: greedy maximum of MI relevance minus mean absolute Pearson redundancy against already selected columns. Relevance is in MI estimator units; redundancy is absolute correlation in [0,1]. Training median imputation precedes both. Ties use canonical order.
- L1 Logistic Regression: median imputation, standard scaling fitted on training only, liblinear, L1, binary coefficient magnitude threshold `1e-8`. Record C, seed, iterations, convergence, coefficients and selected count. Zero coefficients are not backfilled.
- RFE: L2 Logistic Regression (liblinear) importance, configurable integer step, top-k support; ranking and support are recorded. No random RFECV.
- Boruta: Random Forest (`n_estimators=100`, balanced class weights, one worker) against independently shuffled shadow columns, repeated with a fixed seed. Each feature's hit count is compared with Binomial(iterations, 0.5), Bonferroni alpha `0.05/n_features`; report confirmed, rejected, tentative and convergence. No top-k substitution.
- PCA: training median imputation, StandardScaler and full-SVD PCA, `whiten=False`. Record components, individual/cumulative explained variance, loadings, imputer/scaler parameters and source order. Sequence PCA acts on the feature axis independently at each observed candle and copies the mask channel unchanged; absent slots remain zero in transformed channels. It never flattens time.

All thresholds and dimensions are development choices. No method is run on real F1 in Task D.

## Future comparison matrix

| ID | Meaning |
|---|---|
| F0 | Original 21 attributes, historical order |
| F1 | All 51 authorized attributes |
| F2 | One shared conventional selection fitted on pooled three-target training anchors |
| F3 | Independent selection fitted separately for each target |
| F4 | Shared multi-target selection using the mean of per-target normalized relevance ranks; redundancy counted once across the shared set |
| F5 | PCA components fitted to training anchors |

The Task E protocol must preregister the exact F2/F3/F4 estimand, fold-inner search, primary MCC, candidate grids and multiplicity handling. Initial budget is top-k 10/21/30 where applicable, PCA 10/21/30, L1/Boruta cardinality from the fitted procedure; screening models Logistic Regression and XGBoost. Use temporal inner validation. Do not run the complete Cartesian product of methods, dimensions, strategies and neural architectures, and do not choose final configurations in Task D.

Historical B0 availability remains `NOT_EVALUATED`; the simulated 18:02 release is not observed history. Feature selection and classification do not establish trading PnL.
