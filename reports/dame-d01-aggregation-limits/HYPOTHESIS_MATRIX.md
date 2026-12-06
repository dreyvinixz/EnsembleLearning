# D01 · Evidence matrix B01–C03

Exploratory synthesis, not newly registered confirmatory tests.

| Hypothesis / experiment | Favorable evidence | Unfavorable evidence | Limitations | Supported conclusion | Open question |
|---|---|---|---|---|---|
| Complementarity of IL/MTL (B01) | Relative session losses vary; hindsight oracle gain | Residual r=0.9948–0.9966, only 4.97–6.37% class disagreement | Hindsight, two seeds | Shared errors dominate despite descriptive complementarity | Prospectively learnable advantage? |
| Structured disagreement representation (B02) | Exact label-free features; increases linear rank | Deterministic transforms of raw forecasts, no extra information in full view | No fitting in B02 | Valid representation, predictive value unproven | Inductive bias at comparable complexity? |
| Conditional advantage DAME-L (B03) | Brier 0.170569 vs uniform 0.170746 | Delta R² -0.0371; constant 0.170574; clipping | Two folds; unmatched capacity | No demonstrated estimation advantage over constant | Signal in independent regimes? |
| Shared estimation DAME-S (B04) | Delta MSE improves 0.0000138 vs L; less clipping | R² -0.0187; worse delta MSE than constant; month reversal | Different penalties/effective df | Relative target-estimation improvement, not constant superiority | External replication? |
| Mathematical/numerical/temporal validity (B05) | 15 audit gates; 36 checkpoint replays; 2328 exact metrics | Historical B0 release unknown | Simulated release; audited scope | Valid under tested assumptions, not predictive efficacy | Real historical availability? |
| Static eight-expert pooling (C01) | Brier 0.165459 vs uniform 0.170746 | Historical best expert 0.165455; boosting lower Brier | Two folds; hindsight envelope not attainable | Competitive simple control | Stable in broader regimes? |
| Stacking / bagging (C02) | Similar observed MCC, lower Brier than DAME-L/S | Worse Brier than static in all horizons; MCC ICs include zero | Logistic specification; 42 sessions | No consistent gain beyond static, not equivalence | Temporal dependence and external validation? |
| DAME-8 individual adaptation (C03) | Better Brier than uniform, stacking, bagging and L/S | Seven macro Brier point estimates worse than C01; all simultaneous ICs include zero; 36/42 approximately static | Nonconvex, selected regularization, two folds, penalized intercept | No demonstrated improvement over static | Cross term vs quadratic cost? |
| Capacity-matched structured features (C03) | Local matched macro delta Brier -0.000025 | Full matched +0.000044; ICs include zero; combined view worse at 15m in Brier/MCC | Dimension matched, function classes/effective df differ | No consistent structured benefit | Sensitivity to temporal dependence and independent data? |

Source: pinned B01–C03 REPORT.md files, accessible from the C03 base.
No new gate or model selection. No equivalence or novelty claim.
