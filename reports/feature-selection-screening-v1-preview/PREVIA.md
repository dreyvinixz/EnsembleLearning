# Task E1 — prévia parcial da triagem interna

Gerada em 2026-11-30T18:06:17.128642+00:00; SHA-256 do checkpoint: `fe75b76f1a39933ae95d866ef10a9fc44350e762e631f84c300d7b641823cca1`.

**Prévia incompleta:** a execução continua e o conjunto de candidatos avaliados varia por fold e horizonte. Valores selecionados entre candidatos incompletos podem mudar.

Os dados abaixo são métricas de validação interna cronológica. Não demonstram melhoria confirmatória, desempenho externo ou PnL. Disponibilidade histórica B0: `NOT_EVALUATED`.

Registros concluídos no checkpoint: **240**.

## Cobertura atual

| Fold | Horizonte | Método | Registros de classificadores |
| --- | ---: | --- | ---: |
| fold01 | 5 min | boruta | 2 |
| fold01 | 5 min | l1 | 6 |
| fold01 | 5 min | mrmr | 6 |
| fold01 | 5 min | mutual_information | 18 |
| fold01 | 5 min | none | 4 |
| fold01 | 5 min | pca | 6 |
| fold01 | 5 min | rfe | 6 |
| fold01 | 10 min | boruta | 2 |
| fold01 | 10 min | l1 | 6 |
| fold01 | 10 min | mrmr | 6 |
| fold01 | 10 min | mutual_information | 18 |
| fold01 | 10 min | none | 4 |
| fold01 | 10 min | pca | 6 |
| fold01 | 10 min | rfe | 6 |
| fold01 | 15 min | boruta | 2 |
| fold01 | 15 min | l1 | 6 |
| fold01 | 15 min | mrmr | 6 |
| fold01 | 15 min | mutual_information | 18 |
| fold01 | 15 min | none | 4 |
| fold01 | 15 min | pca | 6 |
| fold01 | 15 min | rfe | 6 |
| fold02 | 5 min | l1 | 6 |
| fold02 | 5 min | mrmr | 6 |
| fold02 | 5 min | mutual_information | 12 |
| fold02 | 5 min | none | 4 |
| fold02 | 5 min | pca | 6 |
| fold02 | 5 min | rfe | 6 |
| fold02 | 10 min | mrmr | 6 |
| fold02 | 10 min | mutual_information | 12 |
| fold02 | 10 min | none | 4 |
| fold02 | 10 min | pca | 6 |
| fold02 | 15 min | mrmr | 6 |
| fold02 | 15 min | mutual_information | 12 |
| fold02 | 15 min | none | 4 |
| fold02 | 15 min | pca | 6 |

## Maior MCC disponível no checkpoint

Esta tabela usa apenas os candidatos já concluídos; não é o ranking final da triagem.

| Fold | Horizonte | Classificador | Representação | Configuração | MCC interno |
| --- | ---: | --- | --- | --- | ---: |
| fold01 | 5 min | logreg | F3_mRMR | `{"k":10,"selector_target_minutes":5}` | 0.5415 |
| fold01 | 5 min | xgboost | F2_MI_shared10 | `{"k":10,"selector_target_minutes":10}` | 0.5219 |
| fold01 | 10 min | logreg | F2_MI_shared10 | `{"k":30,"selector_target_minutes":10}` | 0.5137 |
| fold01 | 10 min | xgboost | F2_MI_shared10 | `{"k":10,"selector_target_minutes":10}` | 0.5020 |
| fold01 | 15 min | logreg | F3_mRMR | `{"k":10,"selector_target_minutes":15}` | 0.5141 |
| fold01 | 15 min | xgboost | F3_MI | `{"k":10,"selector_target_minutes":15}` | 0.4722 |
| fold02 | 5 min | logreg | F0 | `{}` | 0.5158 |
| fold02 | 5 min | xgboost | F3_MI | `{"k":10,"selector_target_minutes":5}` | 0.5124 |
| fold02 | 10 min | logreg | F0 | `{}` | 0.4641 |
| fold02 | 10 min | xgboost | F3_mRMR | `{"k":10,"selector_target_minutes":10}` | 0.4664 |
| fold02 | 15 min | logreg | F3_MI | `{"k":21,"selector_target_minutes":15}` | 0.4417 |
| fold02 | 15 min | xgboost | F2_MI_shared10 | `{"k":10,"selector_target_minutes":10}` | 0.4327 |

A rodada final deverá incluir os quatro folds, todos os métodos ou seus bloqueios, e a auditoria dos artefatos e transformadores.
