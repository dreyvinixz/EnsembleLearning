# C02 · Stacking temporal e block bagging

## População e proveniência

A execução usou a partição corrigida A04 `oof_feb_apr` e o painel congelado da
C01 no commit-base `ab00613e0e0ad9f20dcdca20429a38a419897cd5`. Os arquivos
de entrada foram conferidos por SHA-256. Para cada método e variante, a
comparação exigiu igualdade exata de índice de âncora, ativo, pregão, instante,
fold, horizonte e rótulo com a população da C01. As oito séries neurais médias
também coincidiram exatamente, probabilidade a probabilidade, com a C01. Os
arquivos de código e resultados anteriores são idênticos aos da base, à
exceção da adição deste registro ao handoff do repositório.

| Fold | Treino OOF por horizonte | Pregões de treino | Avaliação OOF por horizonte | Pregões avaliados |
|---|---:|---:|---:|---:|
| 02 · março | 7.858 | 17 | 10.091 | 22 |
| 03 · abril | 17.949 | 39 | 9.029 | 20 |
| Março–abril | — | — | 19.120 | 42 |

Fevereiro fornece histórico inicial. Os dois ajustes externos e os três
blocos internos por ajuste reutilizam as agendas C01/B03. Sob a hipótese
de liberação B0 às 18h02 locais após o pregão, a menor margem entre liberação
dos rótulos de treino e início da avaliação foi de 15h58. Os metamodelos
recebem somente as oito probabilidades do horizonte corrente. Maio fica
reservado como validação externa e junho permanece bloqueado. A execução
abriu apenas previsões de desenvolvimento. O status histórico B0 permanece
`NOT_EVALUATED`.

## Ajustes e estabilidade

A regressão logística usa intercepto, penalização L2 e as probabilidades
brutas. Cada ajuste externo testa cinco valores de C nos três blocos
internos e minimiza o Brier médio simples. A regressão logística clássica
da comparação é a série congelada A04 e tem entradas originais distintas.
O block bagging usa o C escolhido pelo stacking da mesma célula e faz
100 ajustes por fold, horizonte e variante, com sorteio de pregões inteiros
com reposição. Cada ocorrência de um pregão inclui todas as suas âncoras em
ordem original. A média das 100 probabilidades é a previsão final.

Foram 270 ajustes internos, 18 ajustes externos de stacking e 1.800
réplicas. O histórico de ajustes registra sementes, C, pregões de treino e
avaliação, amostras efetivas, interceptos, coeficientes e iterações. Para o
bagging também registra a sequência de pregões sorteados e a dispersão
das previsões por âncora. O C escolhido ficou em 0,01 em 17 das 18 células,
incluindo as seis células principais. A exceção foi seed 43, abril, 5m
(C = 0,10). Na matriz principal, o coeficiente do CNN1D MTL a 5m variou de
+0,068 em março a −0,009 em abril. Na seed 43 em abril a 5m, ele foi −0,431.
Interpretações de coeficientes devem usar a escala de log-odds condicional.
A associação individual é sensível à seed e à colinearidade entre especialistas.

Na matriz principal, a média do desvio-padrão por âncora entre réplicas
variou de 0,00782 (abril, 5m) a 0,02209 (março, 15m). Os MCCs macro
agrupados das seeds individuais 42 e 43 foram 0,49486 e 0,49577 para
stacking e 0,49443 e 0,49561 para bagging. Para a média das seeds, o MCC
macro do stacking foi 0,50519 em março e 0,48084 em abril. As diferenças
entre meses coincidem com mudanças de população e período.

## Comparação principal

A tabela usa março e abril agrupados por horizonte e peso igual entre os
três horizontes no macro. A métrica classificatória principal é MCC. Brier
é a referência probabilística adotada pela C01. PR-AUC é Average Precision
e F1 é macro por classe. O ECE usa dez intervalos de mesma largura.

| Método | MCC | Accuracy | F1 macro | ROC-AUC | PR-AUC | Brier | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 0.49853 | 0.74915 | 0.74910 | 0.83639 | 0.83748 | 0.16526 | 0.49475 | 0.02351 |
| GRU MTL | 0.49472 | 0.74730 | 0.74714 | 0.83719 | 0.83871 | 0.16509 | 0.49222 | 0.02517 |
| Static C01 | 0.49361 | 0.74677 | 0.74665 | 0.83590 | 0.83702 | 0.16546 | 0.49376 | 0.02165 |
| Stacking | 0.49356 | 0.74677 | 0.74673 | 0.83503 | 0.83600 | 0.16748 | 0.50503 | 0.03781 |
| Block Bagging | 0.49320 | 0.74660 | 0.74656 | 0.83499 | 0.83593 | 0.16749 | 0.50503 | 0.03786 |
| GRU IL | 0.49298 | 0.74639 | 0.74636 | 0.83636 | 0.83789 | 0.16546 | 0.49356 | 0.02460 |
| DAME-S | 0.49245 | 0.74615 | 0.74604 | 0.83151 | 0.83106 | 0.17056 | 0.51541 | 0.04618 |
| Uniform Soft Voting | 0.49240 | 0.74611 | 0.74598 | 0.83133 | 0.83079 | 0.17075 | 0.51594 | 0.04698 |
| DAME-L | 0.49229 | 0.74609 | 0.74601 | 0.83147 | 0.83104 | 0.17057 | 0.51549 | 0.04578 |
| Logistic Regression | 0.49041 | 0.74517 | 0.74514 | 0.82607 | 0.82319 | 0.17027 | 0.51308 | 0.01521 |
| LightGBM | 0.49025 | 0.74489 | 0.74484 | 0.83526 | 0.83757 | 0.16518 | 0.49137 | 0.02019 |
| LSTM MTL | 0.48953 | 0.74470 | 0.74458 | 0.83528 | 0.83696 | 0.16605 | 0.49457 | 0.02645 |
| LSTM IL | 0.48718 | 0.74338 | 0.74332 | 0.83320 | 0.83539 | 0.16728 | 0.49773 | 0.03003 |
| Hard Voting | 0.48436 | 0.74188 | 0.74150 | 0.78011 | 0.73385 | 0.21045 | 2.06532 | 0.14290 |
| Decision Tree | 0.47883 | 0.73804 | 0.73770 | 0.82633 | 0.81419 | 0.16910 | 0.50573 | 0.02138 |
| MLP MTL | 0.46282 | 0.73098 | 0.73044 | 0.81233 | 0.80919 | 0.17759 | 0.53043 | 0.02863 |
| MLP IL | 0.45892 | 0.72945 | 0.72924 | 0.81155 | 0.80799 | 0.17749 | 0.52956 | 0.02179 |
| Gaussian Naive Bayes | 0.45745 | 0.72870 | 0.72866 | 0.80478 | 0.80162 | 0.21546 | 0.96881 | 0.17274 |
| CNN1D IL | 0.22502 | 0.61217 | 0.61191 | 0.65687 | 0.64417 | 0.23216 | 0.65669 | 0.02884 |
| CNN1D MTL | 0.21468 | 0.60704 | 0.60643 | 0.65065 | 0.63857 | 0.23337 | 0.65921 | 0.02559 |

### MCC por horizonte

| Método | 5m | 10m | 15m |
|---|---:|---:|---:|
| CatBoost | 0.53422 | 0.48472 | 0.47665 |
| GRU MTL | 0.53149 | 0.48221 | 0.47045 |
| Static C01 | 0.53403 | 0.47760 | 0.46921 |
| Stacking | 0.53205 | 0.47899 | 0.46964 |
| Block Bagging | 0.53095 | 0.47867 | 0.46996 |
| GRU IL | 0.53127 | 0.47776 | 0.46991 |
| DAME-S | 0.52952 | 0.47555 | 0.47227 |
| Uniform Soft Voting | 0.52873 | 0.47658 | 0.47190 |
| DAME-L | 0.52869 | 0.47557 | 0.47260 |
| Logistic Regression | 0.52398 | 0.47637 | 0.47088 |
| LightGBM | 0.52634 | 0.47502 | 0.46940 |
| LSTM MTL | 0.52667 | 0.47668 | 0.46525 |
| LSTM IL | 0.53142 | 0.47097 | 0.45916 |
| Hard Voting | 0.52395 | 0.46933 | 0.45980 |
| Decision Tree | 0.52353 | 0.45358 | 0.45940 |
| MLP MTL | 0.49450 | 0.45506 | 0.43890 |
| MLP IL | 0.49961 | 0.44843 | 0.42872 |
| Gaussian Naive Bayes | 0.47906 | 0.45418 | 0.43910 |
| CNN1D IL | 0.19147 | 0.22536 | 0.25824 |
| CNN1D MTL | 0.16764 | 0.22178 | 0.25464 |

A tabela completa discrimina folds, horizontes e variantes. As linhas
`seed_mean` compõem a análise principal. As variantes 42 e 43 recalculam
especialistas, hard/soft voting, stacking e bagging. Os controles restantes
têm uma única fonte congelada e aparecem como referência comum nas variantes.
O Hard Voting preserva classe 0 no empate 4–4. A fração de votos preserva
o seu papel de escore para métricas de ranking e diagnósticos probabilísticos.
[Resultados completos](comparison.csv) · [Desempenho](performance.png) ·
[Calibração](calibration.png) · [Dados de calibração](reliability.csv)

## Inferência e resultados negativos

O bootstrap pareado usa 5.000 reamostragens conjuntas dos 42 pregões. Os ICs
max-T de 95% são simultâneos por horizonte para 190 pares de métodos ×
duas métricas (MCC e accuracy). O cálculo usa as classes registradas,
incluindo empates do Hard Voting. A cobertura simultânea se limita a cada
horizonte e à família classificatória. [Contrastes completos](paired_max_t.csv)

| Horizonte | MCC bagging − stacking | IC simultâneo 95% |
|---|---:|---:|
| 5m | −0,00110 | [−0,00348; 0,00128] |
| 10m | −0,00032 | [−0,00168; 0,00104] |
| 15m | +0,00032 | [−0,00159; 0,00223] |

- Stacking e bagging se aproximaram do controle estático em MCC macro e
  tiveram Brier, Log Loss e ECE maiores nos três horizontes. Os ICs de MCC
  contra o controle estático incluíram zero em todos os horizontes.
- CatBoost obteve o maior MCC observado nos três horizontes, com diferenças
  pareadas contra stacking e bagging compatíveis com zero. LightGBM teve
  o menor Brier a 5m e GRU MTL o menor Brier a 10m, 15m e no macro.
- Os novos agregadores tiveram Brier observado menor que DAME-L e DAME-S
  em cada horizonte. O MCC superou os dois DAME a 5m e 10m e ficou abaixo
  a 15m. Todos os ICs simultâneos desses contrastes de MCC incluíram zero.
- A avaliação é exploratória, com dois folds e 42 pregões. O bootstrap
  preserva dependência intrassessão e supõe pregões reamostráveis no período
  agrupado. A persistência entre pregões e a estabilidade fora de março–abril
  seguem em aberto. Não há evidência externa de maio nesta etapa. A execução
  tampouco estabelece a disponibilidade histórica de B0 ou desempenho financeiro.

## Reprodução e auditoria

A partir da raiz do repositório, com o ambiente `.[dev,plots]` instalado,
aponte as duas primeiras opções para os diretórios dos artefatos locais
originais A04 e C01. Use destinos de saída novos.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/run_dame_c02.py \
    --a04-root "$A04_RESULTS" \
    --c01-root "$C01_RESULTS" \
    --reports reports \
    --private-output results/dame-c02-reproduction \
    --report-output results/dame-c02-reproduction-report
```

O protocolo foi congelado antes do primeiro ajuste. O manifesto registra
a identidade local desse commit e os hashes do protocolo e configuração.
Duas execuções reproduziram exatamente os hashes das previsões, ajustes,
tabelas, figuras e manifesto. O Parquet contém 3.441.600 linhas de previsões
e preserva probabilidade e classe de cada âncora. Ele e `fits.json` ficam
em `results/dame-c02-stacking-bagging/` local e ignorado pelo Git.
Os artefatos públicos incluem
[manifesto](manifest.json), [configuração](config.json),
[protocolo](PROTOCOL.md), [coeficientes externos](stacking_coefficients.csv)
e [dispersão das réplicas](replica_variability.csv).

A suíte local completa aprovou 180 testes, incluindo os oito novos.
O Ruff aprovou o escopo da CI (`src` e `tests`) e o executor C02. A
varredura adicional de todo o repositório encontrou 17 apontamentos nos
scripts históricos, preservados nesta etapa.
