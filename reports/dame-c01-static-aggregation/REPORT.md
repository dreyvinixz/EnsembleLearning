# C01 · Voting and static expert aggregation

On the **19,120 matched March–April anchors per horizon**, static eight-expert voting reached macro Brier **0.165459**, versus **0.170746** for uniform voting and **0.170561** for DAME-S. It was essentially tied on Brier with the expert selected using history alone (**0.165455**). CatBoost and LightGBM had lower Brier than static voting. These are descriptive comparisons on frozen OOF predictions.

## Evaluation and controls

C01 uses the eight seed-averaged corrected A04 experts (MLP, CNN1D, LSTM, GRU × IL, MTL). The B05 audit and both predecessor manifests were hash-verified. February supplies the history for March (10,091 anchors per horizon); February–March supplies the history for April (9,029). All 21 methods matched the ordered instrument, session, timestamp, horizon, fold, anchor index and B0 label. Archived classification metrics recalculated with zero maximum error. See [protocol](PROTOCOL.md) and [manifest](manifest.json).

Expert votes use p ≥ 0.5. Hard voting assigns a 4–4 tie to class 0. Its published Brier, log loss, AUC and average precision use the **uncalibrated fraction of positive votes**, while MCC, accuracy and macro-F1 use the majority class. There were 1,929 ties across 57,360 anchor–horizon decisions (3.36%). The score and class are distinct fields in the private output. Uniform soft voting reproduced uniform IL/MTL aggregation exactly (maximum absolute error 0).

## Matched results

The table shows observation-weighted horizon metrics averaged equally across horizons. The pooled column combines March and April anchors before computing each horizon score.

| Method | March Brier | April Brier | Pooled Brier | Pooled MCC |
|---|---:|---:|---:|---:|
| IL group | 0.167156 | 0.175357 | 0.171029 | 0.489545 |
| MTL group | 0.167183 | 0.175044 | 0.170895 | 0.491604 |
| Uniform IL/MTL | 0.166945 | 0.174993 | 0.170746 | 0.492403 |
| Static two-group | 0.166993 | 0.174891 | 0.170723 | 0.491161 |
| Constant historical delta | 0.166836 | 0.174752 | 0.170574 | 0.492810 |
| DAME-L | 0.166751 | 0.174836 | 0.170569 | 0.492287 |
| DAME-S | 0.166830 | 0.174731 | 0.170561 | 0.492448 |
| CatBoost | 0.161878 | 0.169048 | 0.165264 | 0.498531 |
| LightGBM | 0.162049 | 0.168677 | 0.165179 | 0.490254 |
| MLP IL | 0.175989 | 0.179161 | 0.177487 | 0.458921 |
| MLP MTL | 0.175536 | 0.179888 | 0.177591 | 0.462819 |
| CNN1D IL | 0.233782 | 0.230343 | 0.232158 | 0.225023 |
| CNN1D MTL | 0.235399 | 0.231101 | 0.233369 | 0.214684 |
| LSTM IL | 0.163894 | 0.171055 | 0.167276 | 0.487182 |
| LSTM MTL | 0.163013 | 0.169443 | 0.166049 | 0.489532 |
| GRU IL | 0.161605 | 0.169776 | 0.165464 | 0.492980 |
| GRU MTL | 0.161794 | 0.168782 | 0.165094 | 0.494717 |
| Hard vote | 0.205507 | 0.215975 | 0.210450 | 0.484359 |
| Uniform soft vote | 0.166945 | 0.174993 | 0.170746 | 0.492403 |
| Best historical expert | 0.162270 | 0.169014 | 0.165455 | 0.491116 |
| Static eight-expert | 0.162253 | 0.169042 | 0.165459 | 0.493615 |

Static voting improved pooled Brier by 0.005287 versus uniform and 0.005102 versus DAME-S. Its Brier was roughly 0.000004 higher than the best historical expert, even though it improved on the best single expert in each training fit. Hard vote performed worse than uniform soft vote in both months. GRU MTL had the lowest observed pooled Brier of the individual experts; that observation is not a historical selection rule. [Complete fold, horizon and macro metrics](comparison.csv) include accuracy, macro-F1, log loss, ROC-AUC and average precision.

## Weights and feasibility

All six SLSQP fits converged with status 0 in 21–27 iterations. The largest simplex sum error was 4.44×10⁻¹⁶, the largest direct Brier objective difference 1.67×10⁻¹⁶ and the largest Frank–Wolfe gap 4.09×10⁻⁹. Each passed its frozen tolerance. The gap bounds the possible improvement over the returned simplex solution to first-order numerical precision, and the historical loss was below uniform and each vertex. The effective number of experts, 1/Σw², ranged from **1.34 to 2.93** with only two or three weights above 10⁻⁸. Both CNN1D experts received effectively zero weight in every fit. The best expert selected from the history was LSTM IL for 5m and LSTM MTL for 10m and 15m in both months. [Weights and historical losses](expert_weights.csv) · [Solver certificate diagnostics](solver_diagnostics.csv)

The timing table reports only the cost of selecting or fitting aggregation weights and applying the aggregation to stored probabilities. The six static fits took about 0.02 s in total on this run. Generating the expert predictions is outside this timing. Joint DAME-S times are counted once in the totals; its horizon weighting components are listed separately, and the macro timing column divides two-fold totals by three. [Aggregation costs](aggregation_costs.csv)

## Retrospective envelope diagnostics

For each realized binary label, projecting it onto the range of attainable convex probabilities minimizes that anchor's realized squared error. The two-group interval is contained in the eight-expert interval. These oracles use realized outcomes and are **non-deployable diagnostics**. The extra room in the wider interval does not imply a learnable or attainable improvement.

| Horizon | Two-group oracle Brier | Eight-expert oracle Brier | Additional hindsight gain |
|---|---:|---:|---:|
| 5m | 0.151976 | 0.083467 | 0.068508 |
| 10m | 0.165365 | 0.093384 | 0.071981 |
| 15m | 0.169051 | 0.099398 | 0.069653 |
| Macro | 0.162131 | 0.092083 | 0.070047 |

The wider interval reduced realized loss on every matched anchor above the 10⁻¹² reporting threshold. [Oracle results by fold and horizon](oracle_comparison.csv)

## Reproduce

From the checkout with the project environment active:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
python -m ensemble_learning.static_aggregation_report \
  --a04-oof results/dame-a04-predictive-tensor/oof_feb_apr \
  --a04-manifest reports/dame-a04-predictive-tensor/manifest.json \
  --b03-root results/dame-b03-linear --b03-report reports/dame-b03-linear \
  --b04-root results/dame-b04-shared --b04-report reports/dame-b04-shared \
  --b05-verification reports/dame-b05-verification/verification.json \
  --private-output results/dame-c01-static-aggregation-reproduction \
  --report-output /tmp/dame-c01-report
```

The completed observation-level prediction file is `results/dame-c01-static-aggregation/predictions.parquet`, outside Git. Repeat runs matched its SHA-256 as well as the analysis and weight tables. [Metrics](metrics.json) · [Resumo](RESUMO.md) · Performance [PNG](performance.png) / [PDF](performance.pdf) · Weights [PNG](expert_weight_distribution.png) / [PDF](expert_weight_distribution.pdf).

May, June and legacy probabilities were not accessed. No expert was retrained. Historical B0 availability remains `NOT_EVALUATED`.
