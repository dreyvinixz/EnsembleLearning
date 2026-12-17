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
contrasts across three targets. Prespecify seed set, block lengths, relevance
margin, multiplicity method and exact snapshot hash before real runs.
Negative Brier difference favors MTL; nonsignificance is not equivalence.

June blocked; May observed historically and operationally reserved for this
DAME phase. Existing trainer can generate development May outputs; **do not
launch real-data runs until an OOF-only execution gate has been added and
verified**, or an amended protocol explicitly authorizes May access.
Historical B0 availability remains NOT_EVALUATED.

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
