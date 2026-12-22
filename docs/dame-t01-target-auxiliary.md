# T01 — Target-oriented multi-task transfer

Status: development implementation; no experimental performance claims.

For each target B5, B10 or B15, test whether either or both of the other scales
as auxiliary supervision improve held-out predictions of that same target
relative to independent learning.

| Target | IL | MTL auxiliary A | MTL auxiliary B | MTL both |
|---|---|---|---|---|
| B5 | B5 | B5+B10 | B5+B15 | B5+B10+B15 |
| B10 | B10 | B5+B10 | B10+B15 | B5+B10+B15 |
| B15 | B15 | B5+B15 | B10+B15 | B5+B10+B15 |

Start with GRU and B5. Hold architecture, common 60m/48-candle anchors, causal
feature contract, fold splits, purge, seeds, hidden width, optimizer and epoch
budget fixed. All three labels remain necessary for the common anchor gate,
even when only one is supervised. Train with mean class-weighted CE over active
heads; select the epoch on **unweighted inner-validation CE of the target**
in every arm. Write all active horizon predictions; compare the primary horizon
only. The three allocated MTL heads are retained for compatibility; unused
heads receive no task loss. Report parameter counts and compute.

Use paired Brier differences (MTL minus IL) as primary exploratory outcome,
with MCC, log loss and F1 as supporting measures. Require identical keys and
labels; estimate paired session-block uncertainty and account for nine
contrasts across three targets. The pilot reports descriptive paired contrasts only. Prespecify block lengths,
relevance margin and multiplicity method before any inferential study.
Negative Brier difference favors MTL; nonsignificance is not equivalence.

Protocol clarification (research owner, 2026-12-17): preserve the original four
expanding Walk-Forward folds. February-April OOF is the primary development
comparison; May is separate external development validation, not a pristine
confirmatory holdout and not used for epoch selection. June stays blocked. This
amendment applies to T01, not the previous B01-D01 adaptive-gating protocol or
D02/E00 confirmation gates. Historical B0 availability remains NOT_EVALUATED.

Frozen initial B5 pilot: use the A04 F0-historical Jan-May snapshot, SHA-256
f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff. Four GRU arms
per seed, seeds 42 and 43 in separate runs, maximum 5 epochs, patience 2, hidden
size 32, batch 256, FP32, AdamW learning rate 0.001 and weight decay 0.0001,
refit enabled. These match the historical initial budget, not a convergence
claim. Report OOF and May separately. Expected fold anchor counts per horizon
7,858 / 10,091 / 9,029 / 8,121, total 35,099. All four arms must match keys and
labels. Report descriptive Brier/MCC/log loss/F1 and differences; formal paired
inference, additional budgets/seeds and other horizons remain later work.

Next:
- T02: shared-encoder gradient cosine/norms per active task, by fold/epoch;
  compare uniform loss weights with prespecified adaptive weights only after
  verifying baseline.
- T03: quantify complementary prediction errors and controlled heterogeneity.
- E01 remains separate: synthetic observability, redundancy and conditional
  advantage versus static controls.
- Revisit DAME gating only if prospectively learnable advantage is established,
  with constant gates and exact static simplex controls.

CLI synthetic example:
`ensemble-neural-walk-forward --architecture gru --strategy mtl --target-horizon 5 --auxiliary-horizons 10 --csv FIXTURE.csv --results results/t01`.

Run the frozen pilot (local ignored results, no raw data uploaded):
`PYTHONPATH=src python scripts/run_dame_t01_b5.py --snapshot PATH --output results/dame-t01-b5-seed42 --seed 42`.

## Availability policy amendment (2026-12-21)

For new target-oriented neural experiments use `prior_session`: only labels
from exchange-local dates strictly before the evaluation cutoff's local date,
whose documented information ends strictly before the cutoff, are eligible.
This assumes source finalization and B0 computation have completed before the
next session. No intraday label updates; historical availability remains
NOT_EVALUATED. The simulation no longer uses 18:02 as a release instant.
The frozen T01 runner explicitly retains `snapshot` policy for reproduction.
Historical F0 bytes, targets, features, reports, predictions and the B03–D01
replay code are untouched. New runs must record the policy in their manifest.
No model fitting or holdout access is necessary for T02 consolidation.
