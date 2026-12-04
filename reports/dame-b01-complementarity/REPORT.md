# B01 · IL/MTL predictive complementarity

The corrected A04 OOF panel contains **26,978 joint anchors per horizon in 59 trading sessions** (February 17, March 22, April 20 sessions). Group IL and MTL made visibly different predictions, although their residuals remained highly correlated. The relative Brier advantage was small on average and varied by session, horizon, architecture and seed. The retrospective oracles quantify a hindsight opportunity and do not estimate an attainable gate benefit.

## Complementarity and relative advantage

The table uses observation weights after averaging the two seeds and uniformly averaging the four architectures within each strategy. At 0.5 or above, the predicted class is 1. Pearson residual correlation uses the signed residual `y − p`. The four joint correctness cells are in [complementarity.csv](complementarity.csv), along with MCC, Brier, log loss, ROC-AUC, average precision, disagreement, and the separate seed results for each architecture and the group.

| Horizon | MCC IL / MTL | Brier IL / MTL | Probability r | Residual r | Disagreement | Double fault | Mean absolute probability difference |
|---|---|---|---:|---:|---:|---:|---:|
| 5m | 0.51503 / 0.51296 | 0.165344 / 0.167899 | 0.98691 | 0.99583 | 4.97% | 21.82% | 0.02669 |
| 10m | 0.46393 / 0.46701 | 0.178928 / 0.178230 | 0.98061 | 0.99478 | 6.37% | 23.54% | 0.02930 |
| 15m | 0.45871 / 0.46609 | 0.182335 / 0.182390 | 0.98698 | 0.99664 | 5.24% | 24.38% | 0.02641 |

Let `d = p_IL − p_MTL` and `Δ = (y − p_MTL)² − (y − p_IL)²`. Positive Δ favors IL on Brier loss. The maximum absolute error in the identity `Δ = 2 d [y − (p_IL + p_MTL)/2]` was **1.11 × 10⁻¹⁶**, across architectures, groups, seeds and horizons. Brier and ranking scores use raw probabilities. Log loss clips at 10⁻⁷ and 1 − 10⁻⁷. Equal-session weighting assigns each session the same total weight and splits it equally across its anchors. Observation weighting gives every anchor the same weight. SD is population dispersion under the indicated weighting.

| Horizon | Mean Δ, observation / equal session | SD Δ, observation | Anchor Δ positive / negative / zero | Positive / negative sessions | Session mean Δ range |
|---|---|---:|---|---|---|
| 5m | +0.002555 / +0.002552 | 0.03277 | 59.30% / 40.70% / 0% | 42 / 17 | −0.00246 to +0.01081 |
| 10m | −0.000699 / −0.000661 | 0.03978 | 52.51% / 47.49% / 0% | 27 / 32 | −0.03240 to +0.02442 |
| 15m | +0.000056 / +0.000020 | 0.03207 | 49.10% / 50.90% / 0% | 30 / 29 | −0.01243 to +0.01285 |

At 10m, IL won on more individual anchors, while MTL had lower mean Brier loss. The magnitude of the loss differences matters. The 5m group mean favored IL in each month. At 15m it favored IL in February (+0.002478) and MTL in March (−0.000310) and April (−0.001644), leaving an overall mean close to zero. Session and monthly figures for all scopes and seeds are in [session_advantage.csv](session_advantage.csv) and [month_advantage.csv](month_advantage.csv).

Architecture-level observation-weighted Δ ranged from −0.007840 (CNN1D, 10m) to +0.013682 (MLP, 10m) after seed averaging. The sign changed between seeds in six of 12 architecture × horizon comparisons and at the group 15m horizon (+0.001020 at seed 42, −0.000385 at seed 43). The seed results compare the same anchors, so they are paired sensitivity diagnostics rather than independent replicates.

The Pearson correlation of consecutive session means (58 adjacent trading-session pairs, including month boundaries) was **0.379, −0.028 and 0.200** at 5m, 10m and 15m respectively. Across horizons, the 5m/10m, 5m/15m and 10m/15m correlations were **0.289, −0.033 and −0.023** across matched anchors and **0.346, 0.123 and −0.019** across matched session means. The [dependence table](dependence.csv) reports the same measures for each architecture and seed.

## Retrospective oracles

The best fixed strategy is chosen by Brier score over the entire OOF period for each horizon and weighting scheme. The session oracle chooses the lower-Brier strategy within each realized session. The anchor oracle chooses the lower-loss strategy at each realized anchor. Ties select IL. All three retrospective selectors use realized labels. Uniform aggregation averages the two probability groups without labels.

| Horizon | Best fixed Brier | Uniform Brier | Session oracle Brier | Anchor oracle Brier | Session gain vs fixed / uniform | Anchor gain vs fixed / uniform |
|---|---|---:|---:|---:|---|---|
| 5m | IL 0.165344 | 0.166271 | 0.165088 | 0.155868 | 0.000256 / 0.001183 | 0.009476 / 0.010403 |
| 10m | MTL 0.178230 | 0.178103 | 0.176768 | 0.166187 | 0.001461 / 0.001334 | 0.012042 / 0.011915 |
| 15m | IL 0.182335 | 0.182050 | 0.180663 | 0.171450 | 0.001672 / 0.001387 | 0.010885 / 0.010600 |

These are Brier units with observation weighting. With equal-session weighting, session-oracle gains over the best fixed strategy were 0.000265, 0.001485 and 0.001731. Uniform aggregation beat the best retrospective fixed strategy on Brier at 10m and 15m, and had higher Brier at 5m. [Full oracle results](oracle_comparison.csv) include both weightings.

The diversity is descriptive: the groups pick different classes on some anchors and competence shifts across sessions, but residual correlations above 0.994 indicate substantial shared errors. Dependence and seed sensitivity qualify the horizon and architecture contrasts. The anchor oracle gains are far larger than the session oracle gains and depend on access to each realized outcome. The analysis neither establishes prospectively learnable advantage nor identifies causal negative transfer.

## Reproduce and inspect

From the repository root with the project environment active, including the plotting dependencies:

```bash
PYTHONPATH=src python -m scripts.report_dame_b01 \
  --partition results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --output reports/dame-b01-complementarity
```

The loader verifies only the five requested A04 OOF files, hash and axis contracts, joint dimensions, anchor keys and exact uniform means. It opens neither May nor the legacy or classical arrays. No June data was accessed and no model was fitted. Historical B0 availability remains `NOT_EVALUATED`. All output tables and plots are aggregates. No anchor-level artifact is committed.

- [Metrics](metrics.json) · [Manifest and hashes](manifest.json) · [Resumo em português](RESUMO.md)
- Correlations [PNG](correlation_heatmaps.png) · [PDF](correlation_heatmaps.pdf)
- Session advantage [PNG](session_advantage.png) · [PDF](session_advantage.pdf)
- Advantage distributions [PNG](advantage_distributions.png) · [PDF](advantage_distributions.pdf)
- Disagreement versus advantage [PNG](disagreement_vs_advantage.png) · [PDF](disagreement_vs_advantage.pdf)
- Oracle comparison [PNG](oracle_comparison.png) · [PDF](oracle_comparison.pdf)
