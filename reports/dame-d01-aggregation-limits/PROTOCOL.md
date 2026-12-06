# D01 · Adaptive aggregation limits — diagnostic protocol

Status: exploratory, read-only diagnostics of A01–C03, not a new model or
selection exercise. Base: 6689d76b4e65f52440cd4cf8f6e9d74805ea756b. No merge/rebase, no new gate, fitting,
hyperparameter search, or changes to any archived prediction or result.
No May, June, legacy prediction, database or source specialist retraining.
Historical B0 availability stays NOT_EVALUATED; temporal eligibility is
conditional on the inherited simulated 18:02 local release.

## Population and provenance

Use only A04 corrected oof_feb_apr, its pinned manifest and the archived
C01–C03 prediction/fit files. Read B01–B05 reports and audit. Verify SHA-256
of each consumed artifact against its predecessor manifest where available,
and record pinned Git blob identity and SHA-256 for public documents.
Fail closed on missing private files, hashes, axes, session dates or keys.
Do not recursively read A04 partitions. Use exact anchor index, instrument,
session, timestamp, fold, horizon, label and variant alignment. Three
variants: seed_mean, 42, 43 (paired sensitivity, not independent replicates).
February–April (26,978 anchors/horizon, 59 sessions) for diversity and
temporal descriptions; March–April (19,120 anchors/horizon, 42 sessions:
22 March/10,091 anchors, 20 April/9,029 anchors) for performance contrasts.
Retain C02 common-source controls where individual DAME-L/S or C01
predictions do not exist; label as frozen seed_mean reference, never
pretend to be separately fitted. For seed-specific comparisons of C03,
use the archived C02 static series, not the same-seed training static
offset, except for the latter's explicitly labeled weight diagnostics.
No rebuilding a historical static fit or selecting a new expert.

## Mathematical questions

Derive conditional Brier risk, projection of the true conditional
probability onto the expert envelope, retrospective observation and
session oracles, and weight non-identifiability. Distinguish a hindsight
session selector of the lowest session Brier expert from a hindsight
session simplex optimum (the latter is conceptual only; do not fit it).
Use the archived historical best expert C01 where available. Oracles use
realized outcomes; no claim of prospective attainability. Correct the
loss expansion: the squared adjustment has a **plus** sign.

## Descriptive diagnostics (no model selection)

For every A04 variant, horizon and February/March/April fold, plus pooled
February–April and pooled March–April, compute Pearson probability and
signed residual (y-p) correlations, error covariance (population),
pairwise class disagreement at p>=0.5, individual Brier and MCC, centered
predictive singular values, numerical rank (max(n,k)*eps*s_max) and
entropy effective rank of normalized squared singular values. Also report
simplex-tangent centered and uncentered spectra in the fixed 8-by-7
Helmert basis and smallest/largest singular-value ratios. Undefined
correlations and degenerate spectra are null, not zero. Report envelope
width quantiles (0,.05,.25,.5,.75,.95,1), mean and SD. For realized
minimum-loss frequencies, split exact ties equally and report tie rates.
For IL/MTL group means, within architecture and across architecture
pairs, report the same pairwise loss, covariance and disagreement
diagnostics. Stratify pairs by architecture and IL/MTL relationship.
Separate weak-expert dispersion descriptively via the fixed GRU/LSTM
subset versus all eight (not a fitted ensemble or a new candidate).
Report individual losses, winners and width in both sets; do not infer
useful diversity from spread alone or choose subsets by held-out scores.

Session mean Brier per expert and IL/MTL group and all signed pair
differences, observation- and equal-session-weighted summaries; use
fixed canonical tie order for rank and historical winner descriptions,
average ranks for Spearman. Quantiles as above. Pearson and Spearman
lag-1 session advantages (consecutive trading sessions, including month
boundaries for pooled results); within-month and pooled results, lags
1–5 reported together without selection. Report sign persistence with
zeros separate, adjacent session rank correlations, monthly ranking
correlations and top-expert changes, cross-horizon and cross-seed
correlations on matched session keys. Compare February historical loss
rank with March realized rank and February–March historical rank with
April realized rank; report Spearman, top-choice match, and historical
winner's subsequent regret vs realized best fixed expert as retrospective
diagnostics only. Never alter archived predictions or use evaluation
labels to refit. No inference of causality from associations.

## Brier decomposition

For DAME-L, DAME-S and all seven archived C03 gates vs frozen C01 static
probability, compute per anchor d=p_DAME-p_static, cross=2(p_static-y)d
and square=d²; assert loss difference equals cross+square within
2e-15 absolute. Report anchor-weighted means by fold/horizon/variant,
pooled horizons and equal-horizon macro, plus session summaries.
Report sign of cross and magnitude of square, and optionally
Pearson residual/adjustment association (undefined null). DAME-L/S
are frozen common-source references for individual seed cells; do not
invent seed-specific scores. Distinguish different gate intercepts,
reference smoothing and slope effects; no causal attribution.

## C03 archive diagnostics

Read public fit, selection, weight and interval tables and private fits
and predictions after hash verification. Preserve all selected models
and original ICs. Summarize lambda frequency at both ends (including
fold/seed/horizon), effective Gauss–Newton df (local proxy), dimensions,
rank, parameter counts, distance to exact historical static vs distance
to own evaluation-fold mean, weight entropy in nats, inverse Herfindahl,
within/between-session variation and start objective/prediction differences.
Use the C03 threshold mean L1 < 0.05 unchanged. Explain interior
softmax recovery vs boundary limits, 5% uniform smoothing, fixed
intercept penalty 0.0001, and nonconvexity; stationarity is not global
optimality. Compare native and dimension-matched views without claiming
functional or effective-capacity equivalence.

## Inferential sensitivity (pre-specified)

Keep C03 original stratified session max-T intervals (600 estimates)
unchanged. Recompute on the **same** C03 primary 75 planned contrasts,
MCC and Brier, three horizons and equal-horizon macro, jointly (600
estimates). All resampling uses complete sessions, within March and
April independently, paired across methods and horizons. Fixed 5000
replicates, seed 42, one common set of draws per scheme. Schemes:
(1) original IID stratified sessions (block length 1), a replay check;
(2) noncircular moving contiguous session blocks of length 2;
(3) noncircular moving contiguous session blocks of length 5.
For each fold and replicate draw starts uniformly with replacement
from 0..n-L; concatenate ceil(n/L) blocks, truncate to n sessions.
No blocks cross fold boundaries, preserve every anchor for each selected
session occurrence. Compute MCC via summed confusion counts (zero if
denominator zero, as C02), Brier via summed squared losses and counts.
Macro is equal mean of horizons per replicate. Center on observed
contrast, divide by bootstrap SD, use empirical higher 95% quantile
of maximum absolute standardized deviations across the entire family.
Exactly zero SD contrasts get point intervals and flag. Report all
schemes side by side, sign, endpoints, widths, and whether conclusions
change; no favored method selected after results. The block bootstrap
is a sensitivity analysis, not a definitive model of temporal
dependence; edge weighting and truncation can affect estimates.
Check replay against original code and report any numerical or algorithm
differences, do not overwrite original. If private arrays missing,
mark new intervals NOT_EXECUTED, not reconstructed from aggregate ICs.

## Deliverables and audit

THEORY.md, REPORT.md, RESUMO.md, HYPOTHESIS_MATRIX.md, DECISION.md,
diagnostic tables, figures, source/output manifest and hashes. Record
evidence favorable/unfavorable to each B01–C03 hypothesis, limitations
and open questions. Separate archive-derived conclusions from new
diagnostics. Decision is conditional on evidence, not an optimization.
No equivalence claim from nonsignificance. B0 availability, external
benchmarks, temporal diversity and independent validation remain
unresolved. Test exact identity, alignment, blocked partitions, ties,
rank, session-block resampling, reproducibility, preservation. Run
full tests, active Ruff, remote CI; report what is actually verified.
Do not start a subsequent stage.
