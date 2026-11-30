# Task E1 — triagem interna de seleção de atributos

Triagem exploratória de desenvolvimento com 4 blocos expansivos (fold01, fold02, fold03, fold04) de janeiro a abril e validação interna cronológica.
Não foram usados blocos OOF externos, maio, junho, bancos de origem, treinamento neural ou avaliação de PnL.
A disponibilidade histórica dos rótulos B0 permanece `NOT_EVALUATED`. Os resultados não são confirmatórios.

Resultados de classificadores: 576; registros de candidatos bloqueados: 0; seletores com bloqueio de convergência: 12 (24 linhas de classificador); escolhas por fold: 24.

## Escolhas de candidatos por fold

Ordenação por MCC de validação interna; empates favorecem menor dimensão e depois o identificador do candidato.

| Fold | Horizonte (min) | Classificador | Representação | Método | Configuração | MCC de validação |
| --- | ---: | --- | --- | --- | --- | ---: |
| fold01 | 5 | logreg | F3_mRMR | mrmr | `{"k":10,"selector_target_minutes":5}` | 0.5415 |
| fold01 | 5 | xgboost | F2_MI_shared10 | mutual_information | `{"k":10,"selector_target_minutes":10}` | 0.5219 |
| fold01 | 10 | logreg | F2_MI_shared10 | mutual_information | `{"k":30,"selector_target_minutes":10}` | 0.5137 |
| fold01 | 10 | xgboost | F2_MI_shared10 | mutual_information | `{"k":10,"selector_target_minutes":10}` | 0.5020 |
| fold01 | 15 | logreg | F3_mRMR | mrmr | `{"k":10,"selector_target_minutes":15}` | 0.5141 |
| fold01 | 15 | xgboost | F3_MI | mutual_information | `{"k":10,"selector_target_minutes":15}` | 0.4722 |
| fold02 | 5 | logreg | F0 | none | `{}` | 0.5158 |
| fold02 | 5 | xgboost | F3_MI | mutual_information | `{"k":10,"selector_target_minutes":5}` | 0.5124 |
| fold02 | 10 | logreg | F3_rfe | rfe | `{"C":1.0,"k":10}` | 0.4650 |
| fold02 | 10 | xgboost | F3_mRMR | mrmr | `{"k":10,"selector_target_minutes":10}` | 0.4664 |
| fold02 | 15 | logreg | F3_MI | mutual_information | `{"k":21,"selector_target_minutes":15}` | 0.4417 |
| fold02 | 15 | xgboost | F3_rfe | rfe | `{"C":1.0,"k":30}` | 0.4510 |
| fold03 | 5 | logreg | F3_MI | mutual_information | `{"k":10,"selector_target_minutes":5}` | 0.5572 |
| fold03 | 5 | xgboost | F3_rfe | rfe | `{"C":1.0,"k":10}` | 0.5406 |
| fold03 | 10 | logreg | F5_PCA | pca | `{"n_components":30}` | 0.4898 |
| fold03 | 10 | xgboost | F3_l1 | l1 | `{"C":0.01,"max_iter":1000,"tol":1e-08}` | 0.4926 |
| fold03 | 15 | logreg | F5_PCA | pca | `{"n_components":10}` | 0.4891 |
| fold03 | 15 | xgboost | F2_MI_shared10 | mutual_information | `{"k":10,"selector_target_minutes":10}` | 0.4837 |
| fold04 | 5 | logreg | F3_rfe | rfe | `{"C":1.0,"k":21}` | 0.5143 |
| fold04 | 5 | xgboost | F3_mRMR | mrmr | `{"k":30,"selector_target_minutes":5}` | 0.5165 |
| fold04 | 10 | logreg | F3_rfe | rfe | `{"C":1.0,"k":10}` | 0.4655 |
| fold04 | 10 | xgboost | F3_rfe | rfe | `{"C":1.0,"k":10}` | 0.4619 |
| fold04 | 15 | logreg | F2_MI_shared10 | mutual_information | `{"k":10,"selector_target_minutes":10}` | 0.4683 |
| fold04 | 15 | xgboost | F3_MI | mutual_information | `{"k":30,"selector_target_minutes":15}` | 0.4650 |

## Seletores com decisão incompleta

Boruta atingiu o limite fixo de 30 iterações com atributos ainda tentativos. As métricas abaixo foram calculadas usando somente os atributos confirmados; os tentativos não foram promovidos nem incluídos. Estes candidatos não participam das escolhas por MCC.
- fold01, 5m: 21 confirmados, 10 tentativos.
- fold01, 10m: 33 confirmados, 10 tentativos.
- fold01, 15m: 39 confirmados, 5 tentativos.
- fold02, 5m: 23 confirmados, 8 tentativos.
- fold02, 10m: 28 confirmados, 11 tentativos.
- fold02, 15m: 35 confirmados, 8 tentativos.
- fold03, 5m: 22 confirmados, 9 tentativos.
- fold03, 10m: 25 confirmados, 9 tentativos.
- fold03, 15m: 29 confirmados, 9 tentativos.
- fold04, 5m: 21 confirmados, 11 tentativos.
- fold04, 10m: 28 confirmados, 7 tentativos.
- fold04, 15m: 29 confirmados, 7 tentativos.

## Contagem e rastreabilidade

Contagens e hashes das chaves por candidato estão em `metrics_by_candidate.csv` e `split_digests.json`.
O manifesto registra os hashes das fontes F0/F1 e a proveniência dos folds.

## Limites de interpretação

A escolha é exploratória e não estabelece generalização ou rentabilidade em operações.
F2 compartilha o ranking MI do alvo de 10 minutos; F3 é específico por alvo; F4 usa a média dos rankings normalizados; F5 usa PCA sem alvo.
Os tempos de seletores compartilhados aparecem em cada candidato que os reutiliza e não devem ser somados. Em F4, o tempo zero não inclui os três ajustes MI reutilizados, cujos tempos constam em F3; o tempo da média dos rankings não foi medido separadamente.
O estado de convergência registrado para RFE cobre seu estimador final; as iterações intermediárias não foram registradas individualmente.
Em F5, os classificadores recebem componentes já padronizados pelo PCA, sem segundo StandardScaler.
Quando disponível, `boruta_features_by_fold.csv` registra atributos confirmados, rejeitados e tentativos.
Os hashes das fontes e dos objetos ajustados estão em `manifest.json`.
