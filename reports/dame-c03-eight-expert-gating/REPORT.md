# C03 · Agregação adaptativa dos oito especialistas

## Desenho

A C03 é uma extensão exploratória motivada pela complementaridade da B01,
pelo ganho potencial retrospectivo da C01 e pelos resultados mistos de
B03–C02. Cada gate usa oito pesos softmax sobre logits lineares identificados
por sete coordenadas ortonormais de Helmert. O Brier de treino penaliza
inclinações e desvios do intercepto em relação a pesos estáticos históricos
suavizados. O caso constante recupera pesos estáticos no interior do simplex,
com os vértices e demais pontos de fronteira atingidos em limite. A série
estática C01 fornecida à comparação é a solução simplex congelada.

Os especialistas e as vistas B02 são reconstruídos do tensor A04 corrigido.
As 27 matrizes congeladas coincidiram exatamente com as reconstruções A04.
A análise principal usa probabilidades médias das seeds 42 e 43. As
sensibilidades usam as duas seeds separadamente e preservam a origem de cada
controle da C02. Nenhum especialista foi retreinado. Os dez controles
reproduziram exatamente as oito métricas arquivadas da C02 nas respectivas
células. [Protocolo](PROTOCOL.md) · [Configuração](config.json) · [Manifesto](manifest.json)

| Avaliação | Histórico OOF | Treino por horizonte | Avaliação por horizonte | Pregões da avaliação |
|---|---|---:|---:|---:|
| Março · fold02 | fevereiro | 7.858 | 10.091 | 22 |
| Abril · fold03 | fevereiro–março | 17.949 | 9.029 | 20 |
| Março–abril | — | — | 19.120 | 42 |

Os três blocos internos de cada fold são os da C01/C02. O menor intervalo
entre a liberação simulada de B0 no histórico e o início da avaliação foi
15h58. O modelo recebe somente as probabilidades dos especialistas no instante
da âncora, incluindo outros horizontes nas vistas full. A disponibilidade
histórica de B0 permanece `NOT_EVALUATED`. Maio continua reservado e junho
bloqueado.

## Capacidade e avaliação

As vistas nativas preservam as dimensões originais B02 na entrada e retêm
todos os eixos preditivos independentes após centralização, escala e SVD do
treino. Os dois controles estruturados adicionais restringem a dimensão a
8 ou 24 e usam o mesmo branqueamento por variância, regularização e orçamento
das respectivas vistas RAW. Isto equipara a dimensão nominal e a geometria
da penalização nas coordenadas de treino. A complexidade efetiva, medida
pela aproximação local de Gauss–Newton, ainda depende da representação,
dos pesos estimados e do lambda. As famílias diferem em quais funções
dos especialistas estão disponíveis, inclusive após a projeção.

A comparação encerra a seleção em cada histórico. MCC usa o limiar
classificatório de 0,5. O Brier preserva a probabilidade original. Os
resultados macro dão o mesmo peso aos três horizontes após agrupar as
âncoras de março–abril dentro de cada horizonte. As tabelas incluem accuracy,
F1 macro, ROC-AUC, average precision, Log Loss e ECE de dez intervalos.
[Resultados completos](comparison.csv) · [Seleção interna](selection.csv) · [Ajustes](fits.csv)

## Resultados

| Método | MCC | Brier | Accuracy | F1 macro | ROC-AUC | PR-AUC | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU MTL | 0.494717 | 0.165094 | 0.747298 | 0.747138 | 0.837192 | 0.838709 | 0.492222 | 0.025172 |
| LightGBM | 0.490254 | 0.165179 | 0.744892 | 0.744842 | 0.835264 | 0.837565 | 0.491373 | 0.020194 |
| CatBoost | 0.498531 | 0.165264 | 0.749146 | 0.749101 | 0.836389 | 0.837476 | 0.494750 | 0.023506 |
| Static C01 | 0.493615 | 0.165459 | 0.746775 | 0.746650 | 0.835902 | 0.837022 | 0.493759 | 0.021647 |
| GRU IL | 0.492980 | 0.165464 | 0.746391 | 0.746360 | 0.836363 | 0.837887 | 0.493559 | 0.024601 |
| FULL_RAW | 0.493820 | 0.165482 | 0.746879 | 0.746755 | 0.835835 | 0.836965 | 0.494054 | 0.021020 |
| LOCAL_STRUCTURED_MATCHED | 0.493622 | 0.165495 | 0.746775 | 0.746657 | 0.835773 | 0.836916 | 0.494117 | 0.021023 |
| LOCAL_RAW | 0.493680 | 0.165520 | 0.746810 | 0.746679 | 0.835760 | 0.836836 | 0.494158 | 0.021054 |
| FULL_STRUCTURED | 0.493718 | 0.165523 | 0.746827 | 0.746704 | 0.835728 | 0.836770 | 0.494203 | 0.020881 |
| FULL_STRUCTURED_MATCHED | 0.493489 | 0.165526 | 0.746722 | 0.746600 | 0.835681 | 0.836761 | 0.494258 | 0.020906 |
| LOCAL_STRUCTURED | 0.493517 | 0.165528 | 0.746722 | 0.746599 | 0.835714 | 0.836632 | 0.494256 | 0.021038 |
| FULL_RAW_STRUCTURED | 0.492830 | 0.165658 | 0.746391 | 0.746268 | 0.835392 | 0.836618 | 0.494642 | 0.020509 |
| Stacking C02 | 0.493562 | 0.167481 | 0.746775 | 0.746733 | 0.835031 | 0.835999 | 0.505026 | 0.037811 |
| Block Bagging C02 | 0.493196 | 0.167488 | 0.746600 | 0.746562 | 0.834991 | 0.835931 | 0.505026 | 0.037859 |
| DAME-S | 0.492448 | 0.170561 | 0.746147 | 0.746041 | 0.831508 | 0.831059 | 0.515414 | 0.046185 |
| DAME-L | 0.492287 | 0.170569 | 0.746095 | 0.746006 | 0.831467 | 0.831037 | 0.515489 | 0.045780 |
| Uniform Soft Voting | 0.492403 | 0.170746 | 0.746112 | 0.745976 | 0.831333 | 0.830792 | 0.515939 | 0.046979 |

O menor Brier macro entre os gates foi 0,165482 em FULL_RAW, ante 0,165459
da agregação estática C01. A diferença foi +0,000023, com IC simultâneo de
95% [−0,000027; +0,000072]. Os sete gates pioraram em Brier macro na estimativa
pontual e todos os intervalos contra a C01 incluíram zero. A 5m, cinco gates
tiveram Brier maior que a C01 com ICs simultâneos inteiramente acima de zero.
O CatBoost liderou o MCC observado e o GRU MTL teve o menor Brier macro.
Os sete gates tiveram Brier macro abaixo do soft voting, stacking,
bagging, DAME-L e DAME-S, com intervalos simultâneos excluindo zero.
O controle estático já alcançava Brier menor que todos esses cinco métodos.

| Contraste de representação no macro | Δ Brier | IC simultâneo de 95% |
|---|---:|---:|
| LOCAL_STRUCTURED − LOCAL_RAW | +0,000008 | [−0,000190; +0,000205] |
| LOCAL_STRUCTURED pareada − LOCAL_RAW | −0,000025 | [−0,000193; +0,000144] |
| FULL_STRUCTURED − FULL_RAW | +0,000041 | [−0,000065; +0,000147] |
| FULL_STRUCTURED pareada − FULL_RAW | +0,000044 | [−0,000077; +0,000165] |
| FULL_RAW_STRUCTURED − FULL_RAW | +0,000176 | [−0,000005; +0,000358] |

As duas comparações estruturadas com dimensão pareada apontaram em
direções diferentes e tiveram intervalos incluindo zero. A vista combinada
elevou Brier a 15m em +0,000527 [0,000003; 0,001051] e reduziu MCC em
−0,003180 [−0,006034; −0,000326] frente a FULL_RAW. A queda também apareceu no
MCC macro, com IC muito próximo de zero no limite superior. A família
max-T usa 5.000 reamostragens dos 42 pregões estratificadas por fold e cobre
simultaneamente 600 estimativas de MCC e Brier. A amostra histórica e a
dependência entre pregões limitam a interpretação fora do período.
[Contrastes e intervalos](paired_intervals.csv)

## Mecanismo, convergência e estabilidade

| Vista | Colunas B02 | Rank | Dimensão retida | Parâmetros livres | Graus de liberdade locais, mínimo–máximo |
|---|---:|---:|---:|---:|---:|
| LOCAL_RAW | 8 | 8 | 8 | 63 | 1,14–6,14 |
| FULL_RAW | 24 | 24 | 24 | 175 | 1,01–25,41 |
| LOCAL_STRUCTURED | 12 | 11 | 11 | 84 | 1,08–10,79 |
| FULL_STRUCTURED | 48 | 33 | 33 | 238 | 1,12–24,14 |
| FULL_RAW_STRUCTURED | 72 | 45 | 45 | 322 | 1,18–28,99 |
| LOCAL_STRUCTURED pareada | 12 | 11 | 8 | 63 | 1,08–8,66 |
| FULL_STRUCTURED pareada | 48 | 33 | 24 | 175 | 1,16–17,84 |

Os 126 ajustes externos completaram o certificado de gradiente nas duas
inicializações. A seleção envolveu 1.512 ajustes internos. O maior lambda
do grid (3) foi escolhido em 27/42 células da média das seeds, 20/42 na
seed 42 e 7/42 na seed 43. Os limites do grid e a regularização influenciam
a conclusão de que a adaptação observada foi pequena. A maior alteração
pontual de probabilidade pela inicialização alternativa foi 0,517 em
FULL_STRUCTURED pareada, seed 43, março, 10m. O objetivo de treino da
alternativa caiu de 0,179155 para 0,177336 naquela célula. Na matriz principal,
a maior diferença de previsão entre inicializações foi 2,10×10⁻⁷. O
diagnóstico confirma que estacionariedade numérica admite mínimos distintos
nas sensibilidades. O ajuste alternativo não substituiu o principal.

Na matriz principal, 36 das 42 células ficaram abaixo do limite definido
de variação L1 média de 0,05 dentro do fold. O número efetivo médio ficou
entre 1,37 e 3,04 especialistas por célula. O desvio-padrão entre médias de
pregão chegou a 0,049 por especialista, e a raiz da variância média
intradiária chegou a 0,109. A associação marginal retrospectiva entre peso e
erro quadrático realizado variou de −0,254 a +0,229. Essa associação usa
rótulos após a previsão e não identifica o efeito do peso no desempenho.

A mediana da distância L1 entre vetores de pesos médios de março e abril
foi 0,370 na análise principal. Entre seeds individuais na mesma célula,
as medianas foram 0,803 em março e 1,045 em abril. Essa diferença coexiste
com resultados próximos em Brier para a média das seeds. O peso pode mudar
com o reajuste mensal ou a seed mesmo quando a variação dentro de um fold
é pequena. [Pesos por especialista](expert_weights.csv) ·
[Pesos por pregão](session_weights.csv) · [Resumo dos pesos](weight_summary.csv)

## Reprodução

A partir da raiz do repositório com `.[dev,plots]` instalado, use os
diretórios locais dos arquivos congelados A04, B02 e C02 e destinos novos.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/run_dame_c03.py \
    --a04-root "$A04_RESULTS" --b02-root "$B02_RESULTS" \
    --c02-root "$C02_RESULTS" --reports reports \
    --private-output results/dame-c03-reproduction \
    --report-output results/dame-c03-reproduction-report
```

Duas execuções independentes reproduziram exatamente os hashes do Parquet
com 1.204.560 previsões e pesos, dos parâmetros dos ajustes, das tabelas e
das figuras. O Parquet e `fits.json` ficam na pasta local ignorada
`results/dame-c03-eight-expert-gating/`. As 189 verificações da suíte local
passaram, incluindo nove novos testes. O Ruff passou em `src`, `tests`
e nos dois scripts novos. Os artefatos experimentais anteriores foram
preservados. [Desempenho](performance.png) · [Calibração](calibration.png) ·
[Comportamento dos pesos](weights.png)
