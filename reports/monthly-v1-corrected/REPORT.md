# Audit of the WIN monthly-v1 normalization correction

**Audit date:** 2026-11-30  
**Branch:** `research/win-monthly-baselines-v1`  
**Starting commit:** `17ddb7103f61baaf6844cbb627d9f038ce8c4ff9`  
**Snapshot:** `win_2026_single_contract_sequence_jan_may_v1.csv`  
**Snapshot SHA-256:** `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`

## Acceptance status

The normalization correction, monthly recovery, metric recalculation, and baseline/neural matrix are evidenced. **Phase 11 is not fully accepted yet.** The overall no-leakage gate remains `NOT_EVALUATED`; historical label release at 18:02 is simulated, not observed. The historical artifacts do not contain consistent diagnostic metrics at every internal-training epoch, so valid learning curves and train-versus-internal-validation figures are not available from recovery alone. A corrected paired max-T comparison and a separate diagnostic training matrix have since been completed. The legacy source discrepancy remains open.

| Phase 11 criterion | Status | Evidence or limitation |
|---|---|---|
| Inference uses the preprocessor fitted to the selected weights | PASS | Refit uses the full purged train normalizer; no-refit uses the inner-fit normalizer. |
| Regression test exercises the original failure mode | PASS | Synthetic inner and full-train normalizers are unequal; refit and no-refit behavior are both asserted. Both historical monthly and legacy source commits contain the old `normalizer=normalizer` inference call. |
| Tests cover both refit modes | PASS | Included in the final Linux pytest run. |
| Checkpoint/preprocessor compatibility | PASS | Ordered features, finite parameters, positive scales and deterministic normalizer hashes are validated. |
| Affected checkpoint inventory | PASS | 32 experiments and 256 refit checkpoints: 128 monthly and 128 legacy; all stored normalizers are present. The legacy runs were inventoried only. |
| Monthly recovery and reproduction | PASS | 16/16 monthly runs recovered in a separate immutable output root; maximum original-probability reproduction error is 0.0, below the prespecified `1e-5` tolerance. |
| Original results preserved | PASS | Recovery and diagnostics were written to new roots; original prediction/checkpoint directories were read only. |
| 105,297 valid predictions per neural run | PASS | Each recovered run has the required three horizons and 105,297 total rows. |
| Exact keys and `y_true` | PASS | One-to-one key and target equality checked against every original run. |
| Five classical plus 16 neural experiments | PASS | Aggregate table has 21 distinct experiments/methods, 222 rows, and separates OOF Feb–Apr from May validation. Classical results are unchanged. |
| Recalculated metrics and correction impact | PASS | 384 run/fold/horizon/state metric rows and 96 paired impact contrasts. |
| Paired session bootstrap and multiplicity correction | PASS | 5,000 whole-session resamples, seed 42; Holm families contain 48 MCC contrasts per evaluation period. |
| Overfitting/generalization diagnostics | AVAILABLE | A separate 16-run diagnostic matrix recorded 913 internal epoch rows and 239 aggregated curve rows; checkpoint-state diagnostics remain distinct. Interpretations are descriptive. |
| Causality/leakage tests | PARTIAL | Real feature-generator truncation and future-perturbation tests pass. Overall leakage remains `NOT_EVALUATED` because historical label availability is not established. |
| Functional MPGA layer | PASS WITH OPEN GATE | 160 required checks are `PASS`; 16 `no_leakage_violation` checks remain `NOT_EVALUATED`. No combined score is used. |
| Aggregated reports and figures | PASS | The separate diagnostic matrix supplies observed internal training/validation curves and corrected max-T output is versioned. |
| Documentation | PASS | README, protocol, implementation, roadmap, handoff, model pre-validation and normalization correction docs are updated. |
| CI and remote branch | PRIOR COMMIT PASS | GitHub Actions run 46447715769 passed for commit `2f7f7a8`; CI for the final commit must be verified after push. |
| June and merge constraints | PASS | Snapshot and all evaluated artifacts are January–May; no June labels/data were read and no merge was performed. |

## Experimental evidence

### Recovery and matrix

The 16 recovered runs use the audited monthly snapshot hash. Every run reproduced its original probabilities with maximum absolute error `0.0`; corrected predictions preserve all original keys and labels. New recovery manifests include checkpoint, normalizer and output hashes. The original experiments remain under `results/monthly-v1/`; corrected outputs remain on the Linux host under `results/monthly-v1-normalizer-corrected-v3/` and are not copied into this repository.

The versioned 21-experiment table contains the five existing classical baselines and 16 neural runs in both pre-correction and corrected states. The neural matrix and the unchanged classical baselines are clearly distinguished.

### Normalization impact

Across 96 run × horizon × period contrasts, signed ΔMCC (corrected minus original) ranges from `-0.007847` to `+0.019430`, with mean `+0.002047`; 61 contrasts are positive and 35 negative. The OOF Feb–Apr mean is `+0.000089` (24 positive, 24 negative); the May mean is `+0.004005` (37 positive, 11 negative). These mixed changes do not establish a general performance improvement.

One contrast survives Holm adjustment: LSTM Independent, seed 42, 15m, May validation, ΔMCC `+0.006184`, bootstrap 95% interval `[+0.002517, +0.009849]`, adjusted p-value `0.028794`. This isolated result is exploratory. The bootstrap interval includes zero for 80 of the 96 contrasts.

Mean absolute probability change is `0.009226` (maximum `0.024614`). The mean fraction of changed threshold classifications is `1.76%` (maximum `4.71%`).

### Generalization diagnostics

For the saved neural refit checkpoints, 182 of 192 train-minus-OOF MCC gaps are positive; the range is `-0.0190` to `+0.2926`. This is descriptive evidence of a train/OOF gap, not a universal overfitting verdict. The 60 classical checkpoint comparisons reproduced their saved OOF probabilities within `1e-12`; their MCC gaps range from `-0.0290` to `+0.5436`, with random forest showing the largest mean gap. No universal cutoff was imposed.

The reliability, corrected MCC, accuracy, fold/seed, generalization-gap, Independent/MTL, and probability-change figures are in [`figures/monthly-v1-corrected/`](../../figures/monthly-v1-corrected/).

## Quality gates

Across the 16 monthly neural runs, these checks passed: snapshot identity, June exclusion, temporal partitions, preprocessing, checkpoint compatibility, unique complete keys, label equality, finite probabilities, feature-list/causality evidence, and manifest completeness. The `no_leakage_violation` check remains `NOT_EVALUATED` because the retrospective B0 availability timestamp represents a simulated 18:02 release and historical release timing was not observed.

The feature-causality test runs the actual `make_snapshot` feature generator on synthetic January data, compares full-series and truncated-series features at three decision times, perturbs only later candles, and rejects a deliberately injected future feature. It does not establish that the simulated B0 label release actually occurred historically.

## Validation environment

On `ginfolab-maquinario`: NVIDIA GeForce RTX 5060 Ti, driver `595.99.02`, PyTorch `2.11.0+cu128`, CUDA `12.8`, CUDA available; `pip check` reported no broken requirements; pytest `9.2.0`; Ruff `0.17.6`.

The final isolated Linux pytest run reported **91 passed** with 54 deprecation warnings. `ruff check src tests`, Ruff on every changed script/test, `compileall`, and `git diff --check` passed. A broad Ruff scan including all historical scripts reports 17 style findings in untouched legacy scripts; the changed files pass.

## Consolidation update — F0 corrected

The separate diagnostic matrix completed 16 runs using the frozen configuration. It produced 913 inner epoch records and 239 aggregate curve rows; the number of contributing folds ranges from one to four, and is recorded per epoch. All 2,268 compared stored metrics matched recalculation. These newly trained diagnostic runs are distinct from the checkpoint recovery and are descriptive; they cannot establish absence of overfitting or underfitting. See `diagnostic-v3/` and `../../figures/monthly-v1-corrected/diagnostic-v3/`.

The corrected 21-method paired session max-T uses 5,000 draws, seed 42, across MCC and accuracy in each period/horizon family. Of 3,780 simultaneous intervals, 2,015 exclude zero; these pairwise exploratory counts do not identify a global winner. See `max-t-v1/`. The complete 21-method table is `mcc_accuracy_21_methods.md` and `.csv`.

The real historical availability of B0 remains `NOT_EVALUATED`: 18:02 is a simulation. The causal feature and chronological integrity checks were performed under the documented assumptions and do not prove historical release times.

**Independent backlog:** the available legacy prediction file contains 174,189 rows whereas the earlier comparison recorded 170,100. Its provenance difference is unresolved; historical results remain unchanged. No result from the new legacy comparison is substituted for the historical comparison.

## Server artifact roots

- Original monthly experiments: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1/`
- Corrected recovery: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-normalizer-corrected-v3/`
- Paired impact and MPGA: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-normalizer-audit-v4/`
- 21-experiment matrix: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-normalizer-matrix-v3/`
- Neural checkpoint diagnostics: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-neural-generalization-v1/`
- Classical checkpoint diagnostics: `/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-classical-generalization-v1/`
