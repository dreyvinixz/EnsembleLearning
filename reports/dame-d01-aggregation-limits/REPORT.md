# D01 · Limites da agregação adaptativa

## Protocolo e proveniência

A D01 usou a partição A04 corrigida de fevereiro–abril, as previsões
congeladas C02/C03 e os ajustes C03. Nas comparações de desempenho, os
métodos compartilham exatamente **19.120 âncoras por horizonte** (10.091
em março, 9.029 em abril, 42 pregões). Fevereiro entra nos diagnósticos de
diversidade e como histórico elegível. Os dados descritivos dos três meses
totalizam 26.978 âncoras por horizonte em 59 pregões. A matriz principal
usa a média das seeds 42/43, e as sensibilidades apresentam cada seed
neural. DAME-L/S só têm previsões arquivadas para a média das seeds.

Os hashes dos tensores, painéis, ajustes, tabelas e intervalos originais
foram verificados. As chaves e rótulos coincidiram exatamente. Os períodos
de treino, avaliação e purging reproduzem as agendas B03/C02/C03. As
auditorias temporais são condicionais à liberação simulada de B0 às 18h02.
B0 permanece `NOT_EVALUATED`. A execução foi somente leitura para os
artefatos anteriores e usou apenas OOF autorizado. Maio e junho não
foram acessados, e nenhum modelo foi ajustado.
[Protocolo congelado](PROTOCOL.md) · [Manifesto](manifest.json)

## Diversidade, oráculos e identificação

| Horizonte | Brier oráculo por observação | Brier oráculo por pregão | Melhor fixo em retrospecto | Amplitude média |
|---|---:|---:|---:|---:|
| 5m | 0,083467 | 0,151298 | 0,152276 | 0,32238 |
| 10m | 0,093384 | 0,165851 | 0,168737 | 0,29786 |
| 15m | 0,099398 | 0,171091 | 0,173447 | 0,27722 |
| Macro | 0,092083 | 0,162747 | 0,164820 | 0,29916 |

O oráculo por observação usa o y realizado e o oráculo por pregão usa os
rótulos do próprio pregão para selecionar um único especialista. A C01
aprendida no histórico OOF obteve 0,165459 de Brier macro, e o melhor
especialista escolhido pelo histórico alcançou 0,165455. O mínimo retrospectivo
por período completo também usa rótulos futuros em relação à seleção. A
projeção ótima de uma probabilidade condicional conhecida tem outra
definição e usa o risco esperado.
[Derivação matemática](THEORY.md) · [Oráculos e amplitude](oracles.csv)

Em março–abril, os grupos IL e MTL divergiram em 3,58%–3,90% das
classificações, com correlações residuais de 0,9973 a 0,9981. Entre
arquiteturas distintas na mesma estratégia, a discordância chegou a
37,47%. Parte dessa divergência veio de especialistas de Brier alto.
Remover CNN1D IL ou MTL reduziu o Brier macro do uniforme em cerca de
0,00290 ou 0,00293, respectivamente. Ao mesmo tempo, aumentou o Brier
macro do oráculo em 0,00110 ou 0,00132. Isso separa empiricamente
diversidade útil ao oráculo de contribuição para uma combinação fixa.
As disponibilidades relativas das estratégias variam com arquitetura e
horizonte. As correlações descrevem dependência nesta amostra.
[Matrizes e discordância](diversity.csv) · [Contribuições por especialista](expert_contribution.csv)
· [Figura de diversidade](diversity.png)

O primeiro componente concentrou 91,0%–94,5% da energia nas matrizes
centradas de probabilidades. O rank numérico era oito, com rank efetivo
entrópico de 1,33–1,50. No desenho não centrado restrito a pesos de soma
zero, o rank era sete, o efetivo ficou em 1,74–2,04 e as razões entre o
maior e o menor valor singular ficaram entre 21,8 e 26,4. A geometria
permite diferenças substanciais de pesos com pequenas alterações de
probabilidade em algumas direções.
[Espectros](singular_spectra.csv)

## Estabilidade temporal

Na média das seeds, a vantagem de IL (Brier MTL menos Brier IL) a 15m
variou de +0,002478 em fevereiro para −0,000310 em março e −0,001644 em
abril. A autocorrelação diária de lag 1 ao longo dos 59 pregões foi
0,379, −0,028 e 0,200 em 5m, 10m e 15m. As autocorrelações mudaram por
mês. Entre dias consecutivos, o sinal da vantagem foi o mesmo em
65,5%, 44,8% e 46,6% dos pares, respectivamente. As correlações da
vantagem diária entre seeds 42 e 43 foram −0,059, 0,632 e 0,555.
Na média das seeds, as correlações entre horizontes variaram de −0,019
a 0,346. Os resultados mostram heterogeneidade entre pregões, horizontes
e seeds, com capacidade limitada de extrapolar a ordem observada.

Os rankings dos oito especialistas em pregões consecutivos tiveram
Spearman médio 0,858 / 0,722 / 0,714, mas o líder mudou em 69,0%,
77,6% e 81,0% das transições em 5/10/15m. O ranking dos históricos
elegíveis e o do mês seguinte tiveram Spearman entre 0,667 e 0,929
nas seis células principais. O especialista eleito historicamente foi
o primeiro nos dois folds de 5m, e terminou em segundo ou terceiro nas
outras quatro células. A associação histórica é retrospectiva e não
foi usada para trocar a seleção de modelos.
[Vantagem por pregão](session_advantages.csv) · [Distribuições e autocorrelações](temporal_advantages.csv)
· [Rankings por pregão](session_rankings.csv) · [Estabilidade do ranking](rank_stability.csv)
· [Histórico e período seguinte](historical_next.csv) · [Horizontes e seeds](horizon_seed_stability.csv)
· [Trajetória IL/MTL](session_advantage.png)

## Decomposição exata de Brier

A tabela mostra março–abril, macro dos horizontes e média das seeds,
com a agregação estática C01 como referência. Valores positivos elevam
Brier. A expansão soma o quadrado da diferença de probabilidade, corrigindo
o sinal da identidade apresentada no pedido. O maior erro de reconstrução
por âncora foi 2,94×10⁻¹⁶.

| Método | Termo cruzado | Custo quadrático | Δ Brier |
|---|---:|---:|---:|
| DAME-L | +0,000130 | +0,004979 | +0,005110 |
| DAME-S | +0,000110 | +0,004992 | +0,005102 |
| DAME-8 FULL_RAW | +0,000018 | +0,000005 | +0,000023 |
| DAME-8 LOCAL_STRUCTURED pareada | −0,000029 | +0,000064 | +0,000036 |
| DAME-8 FULL_RAW_STRUCTURED | +0,000126 | +0,000073 | +0,000199 |

Cerca de 97,4% e 97,8% da diferença de Brier de L/S se concentra no
custo quadrático. O contraste muda também o conjunto de entradas de
agregação, de dois grupos para oito probabilidades. Ele não isola
o efeito da adaptação. No DAME-8 local estruturado pareado, o termo
cruzado apontou a favor do gate, e o custo quadrático superou essa
compensação. A mesma-seed estática congelada serve de segunda referência
nas sensibilidades. Com esse controle, a diferença de Brier macro dos
gates variou de +0,000057 a +0,000433 na seed 42 e de −0,000080 a
+0,000138 na seed 43, em comparação descritiva. Termos cruzados
realizados não identificam efeito causal.
[Decomposição por fold, horizonte e seed](brier_decomposition.csv) · [Figura da decomposição](brier_decomposition.png)

## Evidências dos ajustes C03

A penalização de inclinação ficou no limite superior em 27/42 células
principais e no inferior em 4/42. Na seed 42, foram 20/42 e 4/42. Na seed
43, 7/42 e 12/42. Em 36/42 células principais, a variação L1 média dos
pesos dentro de um fold ficou abaixo de 0,05. O número efetivo de
especialistas ficou entre 1,37 e 3,04 na matriz principal e houve variação
entre pregões e seeds. A tabela consolida também entropia, distância à
estática e dispersão intra e interpregão.

Os pares de dimensão comum tinham 63 parâmetros livres para LOCAL e
175 para FULL. Em valor absoluto, os graus de liberdade efetivos
diferiram em média 1,02 no par LOCAL e 4,27 no FULL, nas células
pareadas. A dimensão comum não garantiu o mesmo ajuste efetivo.
Para oito ajustes de seeds individuais, a diferença absoluta de
objetivo entre inicializações excedeu 10⁻⁶. A alternativa teve objetivo
menor em cinco, maior em três. A maior mudança de previsão foi 0,517
na seed 43 e 2,10×10⁻⁷ na matriz principal. Estacionariedade numérica
não certifica um mínimo global. As previsões selecionadas permaneceram
congeladas. Mesmo com inclinações nulas, o softmax com intercepto
penalizado e finito difere do simplex exato, que pode atribuir peso
zero e minimiza Brier sem essa penalização.
[Diagnósticos C03 consolidados](c03_diagnostics.csv) · [Caso constante e identificabilidade](THEORY.md)

## Sensibilidade à dependência temporal

Os três procedimentos usam 5.000 reamostragens pareadas, estratificadas por
fold, e max-T sobre a mesma família D01 de 112 estimativas. A tabela mostra
ICs simultâneos de 95% para Δ Brier macro contra C01.

| Método | Δ Brier | Bloco 1 | Bloco 3 | Bloco 5 |
|---|---:|---:|---:|---:|
| DAME-L | +0,005110 | [0,003640; 0,006579] | [0,003917; 0,006302] | [0,004076; 0,006143] |
| DAME-S | +0,005102 | [0,003643; 0,006561] | [0,003876; 0,006328] | [0,004027; 0,006177] |
| DAME-8 FULL_RAW | +0,000023 | [−0,000024; 0,000069] | [−0,000020; 0,000065] | [−0,000016; 0,000061] |
| DAME-8 FULL_RAW_STRUCTURED | +0,000199 | [0,000004; 0,000394] | [0,000029; 0,000369] | [0,000043; 0,000355] |
| DAME-8 LOCAL_RAW | +0,000060 | [−0,000020; 0,000141] | [−0,000002; 0,000123] | [0,000006; 0,000115] |

O melhor gate por Brier observado teve IC incluindo zero nas três
especificações. FULL_RAW_STRUCTURED mostrou piora em Brier macro na
família D01. Na C03 original, o mesmo contraste tinha IC abrangendo
zero, em uma família maior de 600 estimativas. A persistência sob os
três comprimentos D01 é distinta dessa diferença de família. LOCAL_RAW
teve sensibilidade ao comprimento de bloco. Frente a FULL_RAW, a
vista FULL_RAW_STRUCTURED piorou MCC e Brier a 15m em todos os três
procedimentos. A análise não escolhe um bloco com base nesses resultados.
Os dois folds, a circularidade dentro dos meses e os 42 pregões limitam
a identificação de dependência prolongada. ICs que incluem zero
não demonstram equivalência.
[Tabela completa de sensibilidade](temporal_inference.csv) · [Figura de intervalos](temporal_intervals.png)

## Especificação adicional preservada da branch remota

A branch remota continha um protocolo preliminar congelado em paralelo,
mantido byte a byte junto de seus relatórios originais. A análise
adicional executou o replay dos 600 contrastes C03 de forma exata
(erro máximo zero no contraste, no erro-padrão, nos limites e no valor
crítico). Em seguida calculou a família de 600 estimativas com blocos
não circulares de 1, 2 e 5 e quantil superior. Os novos ICs de Brier macro
de FULL_RAW versus C01 foram [−0,000027; 0,000072], [−0,000025; 0,000070]
e [−0,000020; 0,000065]. FULL_RAW_STRUCTURED versus C01 incluiu zero no
bloco 1 e indicou piora nos blocos 2 e 5. Frente a FULL_RAW, a piora
em Brier e MCC a 15m persistiu nos três comprimentos. As duas famílias
de sensibilidade foram apresentadas integralmente.

O subconjunto descritivo fixo GRU/LSTM teve amplitude média macro
de 0,05111, ante 0,29916 para os oito especialistas em março–abril.
O contraste quantifica uma parte da dispersão removida pelo recorte de
arquiteturas. Ele não é um novo candidato, ajuste ou seleção. As tabelas
complementares incluem lags até cinco, regret histórico e decomposição
por pregão.
[Registro e protocolo preliminares](preliminary/README.md) ·
[ICs complementares](preliminary/analysis/preliminary_temporal_inference.csv)

## Reprodução e conclusão

A recomendação é posicionar a evidência como um estudo dos limites de
adaptação sob redundância e complementaridade instável, preservando DAME como
família experimental. As pendências incluem B0 histórico, diversidade temporal,
benchmarks externos e validação independente.
[Matriz de evidências](HYPOTHESIS_MATRIX.md) · [Decisão editorial](DECISION.md)

A partir da raiz do repositório com `.[dev,plots]`, indique os três
diretórios locais de resultados e um destino novo.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/run_dame_d01.py \
    --a04-root "$A04_RESULTS" --c02-root "$C02_RESULTS" --c03-root "$C03_RESULTS" \
    --reports reports --output results/dame-d01-reproduction
```

Duas execuções reproduziram os hashes dos diagnósticos públicos. A
suíte local completa passou com 198 testes, incluindo nove novos,
e o Ruff passou no escopo ativo. Nenhuma previsão individual nova é
publicada no Git.

Para repetir a análise complementar da especificação preliminar preservada:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/run_dame_d01_preliminary_protocol.py \
    --a04-root "$A04_RESULTS" --c02-root "$C02_RESULTS" --c03-root "$C03_RESULTS" \
    --reports reports --primary results/dame-d01-reproduction \
    --output results/dame-d01-preliminary-reproduction
```
