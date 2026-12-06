# Decisão científica e editorial

## Recomendação para o artigo

Reformular a contribuição principal como um **estudo dos limites da
agregação adaptativa com especialistas temporalmente redundantes**. Manter
DAME-L, DAME-S e DAME-8 como métodos exploratórios comparados com controles
fortes. A contribuição defensável combina avaliação temporal pareada,
distinção formal entre oráculos e risco condicional, e evidência de que
um envelope retrospectivo largo pode coexistir com ganhos OOF incertos.

O oráculo por âncora atinge Brier macro 0,092083. A escolha retrospectiva
de um especialista por pregão atinge 0,162747. O simplex histórico alcança
0,165459, próximo ao melhor especialista escolhido pelo histórico (0,165455).
O melhor DAME-8 alcança 0,165482, com intervalos simultâneos incluindo zero
para todos os comprimentos de bloco D01. A decomposição mostra que alterações
de probabilidade podem custar mais que a compensação associada aos resíduos
realizados. Esses contrastes pertencem à população de desenvolvimento.

A evidência atual é insuficiente para uma submissão baseada na
superioridade de um algoritmo DAME. Para um artigo sobre limites e avaliação,
o material atual sustenta um estudo em domínio único. A validade mais geral
depende de reprodução independente e contexto de benchmarks. A incerteza
nos intervalos mantém abertas melhorias ou deteriorações pequenas.

## Pendências de evidência

| Área | Evidência existente | Pendência | Critério para sustentar uma afirmação futura |
|---|---|---|---|
| Disponibilidade histórica B0 | Cronologia sob liberação simulada às 18h02 | Identificar algoritmo e versões históricas de B0, intervalos completos e timestamps observados de liberação e revisão | Auditar o contrato de dados e a disponibilidade nos cortes de treino e inferência. Preservar NOT_EVALUATED até haver evidência. |
| Diversidade temporal | 59 pregões descritivos e 42 pregões em dois folds de avaliação | Mais períodos independentes, regimes, ativos ou mercados | Congelar contrastes, janela de treino e unidade de inferência antes de avaliar estabilidade e heterogeneidade. |
| Benchmarks externos | Controles internos congelados A01–C03, incluindo boosting, simplex e stacking | Comparação com métodos externos pertinentes após revisão de licenças, entradas e orçamento | Aplicar a mesma disponibilidade informacional, população, métricas e critérios pré-especificados. |
| Validação independente | Maio reservado e junho bloqueado | Autorização separada e protocolo congelado para validação independente | Fixar família de comparações, efeito de interesse, regra de decisão e critérios de acesso antes de consultar resultados externos. |
| Alegação de equivalência | ICs exploratórios de superioridade e diferenças pequenas | Margem científica, estimando e amostra adequados se a pergunta for equivalência | Definir antes da avaliação um desenho de equivalência e sua regra de decisão. |

Esta decisão encerra a D01. [Matriz de evidências](HYPOTHESIS_MATRIX.md)
