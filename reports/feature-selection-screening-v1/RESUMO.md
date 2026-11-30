# Task E1 — resumo para apresentação

## O protótipo

Triagem interna de seleção de atributos e PCA, com 4 folds expansivos de janeiro a abril, 576 registros de classificação e 24 escolhas locais por fold/horizonte/modelo. Dois classificadores fixos foram usados: regressão logística e XGBoost.

## O que os resultados mostram

As escolhas locais variaram entre os folds. Nenhum seletor dominou toda a grade:

| Representação escolhida | Escolhas (de 24) |
| --- | ---: |
| F3_rfe | 6 |
| F3_MI | 5 |
| F2_MI_shared10 | 5 |
| F3_mRMR | 4 |
| F5_PCA | 2 |
| F0 | 1 |
| F3_l1 | 1 |

MCC médio de validação interna dos baselines (descrição agregada; sem teste inferencial):

| Baseline | Regressão logística | XGBoost |
| --- | ---: | ---: |
| F0 (21 atributos) | 0.484 | 0.446 |
| F1 (51 atributos) | 0.477 | 0.437 |

## Limite importante observado

Os 12 ajustes Boruta terminaram o orçamento de 30 iterações com atributos tentativos. As métricas estão preservadas somente para o suporte confirmado; atributos tentativos não foram incluídos, e Boruta foi removido das escolhas locais.

## Como apresentar

Este é um protótipo de triagem em validação interna, não evidência confirmatória nem promessa de ganho. A disponibilidade histórica dos rótulos B0 permanece `NOT_EVALUATED`; não houve avaliação OOF externa, teste em maio/junho, PnL, treinamento neural ou implementação DAME.

Para configurações, intervalos por fold, estabilidade, PCA, tempos e rastreabilidade, consulte `REPORT.md`.
