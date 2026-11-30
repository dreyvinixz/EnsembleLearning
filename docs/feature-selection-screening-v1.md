# Task E1 — frozen internal feature-selection screening protocol

**Status:** frozen before any real-data selector or classifier fit. Any change to
candidate definitions, split rules, metrics, or budgets requires a new protocol
version and a separate result directory.

## Data identity and scope

Use only the hash-verified local snapshots:

| Snapshot | Authorized SHA-256 | Features |
|---|---|---:|
| F0 `data/processed/win_2026_single_contract_sequence_jan_may_v1.csv` | `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff` | 21, historical alphabetical order |
| F1 `data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv` | `ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294` | 51, ordered by the trusted manifest |

F1's trusted manifest is `reports/win_f1_v2/manifest.json`, SHA-256
`c8131f733f3b7201ff4a2421f155127ad606ab755338d19e4eb9b598cbc29cbf`. The
verified CSV bytes are the bytes parsed for the run; a caller-provided frame
must match that parsed snapshot after the existing sequence validator. The
expected source inventory is 51,058 context rows, 44,925 jointly eligible
anchors, and 105,297 external evaluation keys. F0/F1 snapshots, labels and
their manifests are immutable. The external keys are reserved and are not
loaded into candidate evaluation or used for selection.

F0 and F1 are raw-feature baselines. F2–F5 are derived from F1. Only January
through April context enters this screen. The source CSV hash may cover the
whole Jan–May file, but rows dated May are excluded before split construction;
no May labels, features, keys, predictions or metrics are read for adjustment.
June is not accessed. No neural model is trained. Historical B0 availability
remains `NOT_EVALUATED`.

## Representations and estimands

| ID | Definition for this screen |
|---|---|
| F0 | All 21 original attributes, in historical order. |
| F1 | All 51 authorized attributes, in manifest order. |
| F2 | MI ranking fitted to the 10m target's eligible internal-training anchors; each top-k set is shared by the 5m, 10m and 15m classifiers. This replaces the earlier pooled-three-target proposal. |
| F3 | Selector fit separately to each horizon's eligible internal-training anchors and target. Initially includes MI, MI–Pearson mRMR, L1 Logistic Regression, RFE and simplified Boruta. |
| F4 | Shared MI ranking: calculate an MI ranking independently for each horizon, convert ranks to scores from 1 (best) to 0 (worst), average the three scores, then rank descending. Exact ties follow F1's canonical feature order. |
| F5 | PCA fitted without targets on jointly eligible internal-training anchors, from raw F1 attributes. The fitted representation is shared across horizons when its training anchors are identical. |

The controlled F2/F3/F4 comparison uses MI and the same top-k values 10, 21,
and 30. The other supervised selectors are evaluated in F3 only. For F3, MI
and mRMR rankings are fit once per fold and target and reused for k=10/21/30;
their selected columns are nested prefixes of the same deterministic ranking.
RFE is fit separately at each requested cardinality because its elimination
path depends on the requested support size. F2 and F4 MI rankings are each fit
once per fold and reused across cardinalities and classifiers.

The mRMR implementation is the **MI–Pearson variant**. On the median-imputed
internal-training anchors, relevance is continuous-feature `mutual_info_classif`
with `n_neighbors=3`, `discrete_features=False`, divided by the largest MI
value in that fit. If every MI is zero, all normalized relevances are zero.
At each greedy step, score is normalized relevance minus mean absolute Pearson
correlation with already selected features; the first choice is maximum
relevance. Ties use canonical F1 order. Relevance and redundancy therefore
share the [0,1] scale. This is not a correlation-only filter.

Boruta is the existing **simplified shadow-forest/binomial variant**, not an
implementation equivalent to BorutaPy. It uses 100 balanced Random Forest
trees per iteration, independently permuted shadow columns, 30 iterations,
one-sided Binomial(30, 0.5) tests and Bonferroni alpha 0.05/51. Confirmed,
rejected and tentative attributes are reported. Empty confirmed support is a
blocked candidate; no top-k features are substituted.

PCA is fit to raw, median-imputed F1 values. Its own StandardScaler is fit
inside the PCA transform exactly once, followed by full-SVD PCA with
`whiten=False`. Logistic Regression and XGBoost receive the PCA component
matrix directly, without the baseline model pipeline's second imputer or
StandardScaler. Fit one 30-component PCA per fold on the common training
anchors and reuse its component prefixes 10/21/30 and all three horizons.
Sequence transformation is covered only by synthetic parity/mask tests; no
neural experiment is in scope.

## Folds, inner validation and leakage controls

Use four expanding training blocks, without materializing or scoring their
external blocks:

| Fold | Allowed context months | Outer availability fence |
|---|---|---|
| fold01 | January | 2026-02-01 09:00 BRT |
| fold02 | January–February | 2026-03-01 09:00 BRT |
| fold03 | January–March | 2026-04-01 09:00 BRT |
| fold04 | January–April | 2026-05-01 09:00 BRT |

The monthly fence is fixed from the calendar, so constructing fold04 does not
read May rows. Within each allowed block, sort distinct exchange sessions and
reserve the last `ceil(20%)` sessions as internal validation. Apply the
existing simulated B0 availability purge at the monthly fence and again at the
first decision time in internal validation: training labels whose latest
`label_known_at` is greater than or equal to the boundary are masked from
training and checked with `validate_label_availability`.

The final permitted fit partition is the earlier 80% session block after
purging. All imputers, scalers, rankings, selector supports and PCA components
are fit only on eligible training anchors from that partition. Supervised
selection uses the matching target's anchor labels; F2 uses only 10m labels;
F4 uses the three separate training-only rankings; PCA sees features only.
Anchor labels are never copied onto sequence candles. No fit, transform
parameter, candidate choice or metric uses an external block, OOF block, May,
or June. Validation rows are transformed by frozen training objects.

Every representation and candidate must retain the same eligible train and
internal-validation sample keys for a given fold/horizon. Build causal
60-minute windows with at least 48 observed candles and decisions from 10:00
local, using the existing sequence builder; filtering features must not remove
rows. Record sample counts and a deterministic digest of sorted keys, then
assert equality against F0/F1 for every comparable fold/horizon. Keep all
eligible rows and rely on train-only median imputation; do not drop rows because
a feature is missing.

## Candidate budget and fixed classifier references

| Candidate family | Configurations |
|---|---|
| F0/F1 baselines | Raw 21 or 51 attributes |
| MI F2/F3/F4 | k = 10, 21, 30 |
| MI–Pearson mRMR F3 | k = 10, 21, 30 |
| Logistic RFE F3 | k = 10, 21, 30; L2/liblinear; `step=1` |
| L1 Logistic F3 | C = 0.01, 0.1, 1; liblinear; coefficient tolerance 1e-8 |
| Simplified Boruta F3 | 30 iterations, 100 trees; support determined by the procedure |
| PCA F5 | 10, 21, 30 components |

Selector seed and model seed are 42. Classifiers are the existing frozen
`make_classical_model` references: Logistic Regression (median imputation,
StandardScaler, balanced classes, `max_iter=1000`) and XGBoost
(`n_estimators=80`, `max_depth=3`, `n_jobs=1`). Record all resolved estimator
parameters and installed package versions. Do not search classifier
hyperparameters. Reuse each fitted selector for the two classifiers when its
fold/target/configuration match. Do not expand this grid to strategies or
neural architectures.

## Metrics, ranking and candidate records

For every fold, horizon, representation, selector/configuration and classifier,
record in-sample training and internal-validation MCC, accuracy, macro-F1,
Brier score and log loss; generalization gap is training MCC minus validation
MCC. Also record train/validation sample counts, key digests, effective support
or component count, selector fit seconds, classifier fit seconds and convergence
or blocker status. Validation MCC is the primary screening rank. Do not claim
confirmatory or statistical superiority from this internal triage.

Record the full fitted ranking, selected attributes by fold, effective support,
per-feature fold frequency, pairwise fold Jaccard stability, and within-fold
Jaccard similarity between the 5m/10m/15m F3 subsets for equal method/config.
For two empty supports, report Jaccard as undefined rather than implying stable
selection. F2/F4 shared sets are recorded once with their sharing policy. PCA
records per-component and cumulative explained variance, loadings, imputation
medians, scale means/scales, source order and fit-anchor digest. Do not publish
cross-fold aggregate rankings as if they were available in fold01.

Candidate choices are selected separately within each fold/horizon/classifier
by internal-validation MCC, with deterministic tie-breaks by fewer selected
attributes/components and then canonical candidate id. These are fold-local
screening choices only; there is no single final configuration selection in
E1.

## Artifacts and fitted transforms

Publish aggregate artifacts under `reports/feature-selection-screening-v1/`:
`REPORT.md`, `manifest.json`, `metrics_by_candidate.csv`,
`selected_features_by_fold.csv`, `selection_stability.csv`,
`pca_explained_variance.csv`, `candidate_choices_by_fold.json`, and
`runtime.csv`. Create only four essential figures: MCC by configuration,
feature selection frequency, PCA explained variance, and horizon-subset
comparison.

Serialize fitted selectors and PCA objects on the authorized compute server
outside Git. Each object receives a SHA-256 entry and fold/target/config metadata
in a server-side manifest; do not commit fitted binaries, private predictions,
or raw data. The report manifest references that server manifest by location
and digest. If the compute server cannot be reached, preserve completed
aggregates locally and record the serialization/publishing blocker without
claiming server persistence.

## Stop conditions and exclusions

Persist completed candidate results as work proceeds. If fitting is too costly,
a selector has empty support, or a model/selector does not converge, record the
completed work and an explicit candidate blocker; do not silently fill support
or expand the budget. Never execute external OOF predictions, score May, access
June/source databases, train neural models, refit externally, run bootstrap or
Max-T, train ensembles, or implement DAME. Keep historical B0 availability
`NOT_EVALUATED`. Do not begin Task E2 from this protocol.
