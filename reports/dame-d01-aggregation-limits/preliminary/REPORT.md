# D01 · Adaptive aggregation limits — partial consolidation

Protocol frozen at 266ee7006a8961badde3888a72a1c379434837c7. This report distinguishes theory and public
archive evidence from planned new private-data diagnostics.

The seven C03 gates had higher observed macro Brier than C01. FULL_RAW:
0.165482 versus 0.165459, difference +0.000023, original simultaneous
95% IC [-0.000027, +0.000072]. All seven ICs against C01 include zero.
36/42 primary fits were approximately static, and 27/42 chose the
highest slope penalty. C03's dimension-matched structured controls
have inconsistent directions; the combined view at 15m worsened
both Brier and MCC with original simultaneous intervals excluding zero.
These results are from frozen C03; no new inference is claimed.

C03 used 75 contrasts, two metrics and four horizon aggregations (600)
with 5000 stratified session resamples. The archived code uses NumPy's
default linear quantile for max-T; D01 pre-specifies the higher empirical
quantile. Exact replay must use the original code and preserve the
original intervals; the new schemes are separate sensitivity analyses.

See THEORY.md, HYPOTHESIS_MATRIX.md and DECISION.md. The exact
Brier loss expansion has a positive quadratic term. Its cross and
square terms cannot be recovered from aggregate scores.

## Execution status

| Diagnostic | Status |
|---|---|
| Mathematical consolidation | COMPLETE |
| Evidence matrix and provisional decision | COMPLETE |
| Private A04 diversity and error covariance/rank | NOT_EXECUTED |
| Private session temporal stability and historical ranking | NOT_EXECUTED |
| Paired Brier decomposition | NOT_EXECUTED |
| Private checkpoint and prediction verification | NOT_EXECUTED |
| Block bootstrap sensitivity and original replay | NOT_EXECUTED |
| Local full suite and Ruff | NOT_EXECUTED |

Original private A04 and C01–C03 data are unavailable in this environment.
No model was fitted. No new gate, tuning, holdout/legacy access, later
stage or merge. B0 NOT_EVALUATED, May reserved, June blocked. This is not
a completed D01 experiment.
