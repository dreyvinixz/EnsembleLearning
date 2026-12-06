# Protocolo confirmatório · minuta para aprovação

**Status: proposto, sem registro executório e sem autorização de abertura.**
O histórico A01–D01 fica congelado. Esta minuta usa um DAME-8 existente
como candidato futuro e um controle constante claramente especificado.
Nenhum ajuste foi executado. O resultado nulo, desfavorável ou inconclusivo
será reportado sob as mesmas regras do favorável.

## População, estimandos e hipóteses

Proposta primária Q5 nos dois estratos pré-nomeados ECB EXR e UCI
Electricity, condicionada à auditoria de exposição, vintages, direitos e
viabilidade. Estes alvos externos não são B0. A população primária é a média
com pesos 1/2 por estrato. Em cada estrato agrupar primeiro por data, com
média de âncoras elegíveis dentro de horizonte, peso igual para seus
horizontes pré-fixados e peso igual para dias elegíveis. A média por dia é
uma escolha para a avaliação proposta, distinta da ponderação por âncora da D01. Manter
o mesmo universo e rótulo por método, com perdas pareadas na mesma
origem, cliente/moeda e horizonte. Elegibilidade deriva de disponibilidade
e regra de maturação, sem usar desempenho ou exclusão específica do modelo.
`Δ_j = E[d_j]` é Brier(adaptativo) menos Brier(controle j), portanto ganho
corresponde a negativo. Reportar ainda o estimando descritivo ponderado
por âncoras para comparabilidade, sem substituir a análise principal.

- **P1, efeito do gate dependente das entradas.** Contraste com o softmax
  constante penalizado, no mesmo roster e sob o mesmo objetivo de Brier.
- **P2, valor perante o agregador histórico.** Contraste com o simplex
  exato estático C01, reestimado somente no desenvolvimento autorizado
  dos novos domínios com suas próprias probabilidades OOF e rótulos elegíveis.
- **Família secundária.** Quatro contrastes externos (P1 e P2 separados
  por domínio) e três contrastes sintéticos (Q1, ganho visível versus
  oculto; Q4, ganho estável versus inversão; Q6, aumento da diferença de
  Brier do adaptativo versus constante com adições fracas versus fortes)
  em pontos de referência fixados abaixo. Q2/Q3 são checagens de mecanismo,
  com intervalos descritivos. Nenhuma alegação clínica, econômica ou de PnL.

## Métodos, capacidade e seleção

Congelar o gate existente DAME-8 FULL_RAW antes de ver dados externos de
avaliação. A escolha foi motivada pelo estudo exploratório e não é
evidência de superioridade. Congelar o roster comum de oito especialistas
por domínio (MLP, CNN1D, LSTM e GRU, independent e MTL, com duas seeds
pré-fixadas 42/43 e média como análise primária) e assinar todos os
parâmetros de entrada e treino antes da abertura. Para tarefas sem três
horizontes, estabelecer roster análogo em análise secundária ou
diagnóstica, sem inseri-lo no alvo primário. A cópia do código de treino
poderá ser adaptada apenas em uma etapa futura autorizada. Configuração
externa deve especificar imputação, arquitetura e orçamento do treinador,
disponibilidade de alvo e validação interna por janela. Outras arquiteturas
ou candidatos identificados após os resultados são exploratórios.

Usar o mesmo roster, a mesma harmonização e o mesmo histórico OOF em P1/P2.
O softmax constante fixa as inclinações exatamente em zero, usa a mesma
base de Helmert e penalização de intercepto da C03 (0,0001) em torno da
referência estática suavizada com 5% de massa uniforme. Reproduzir a
normalização da penalidade conforme código C03. Usar as mesmas
inicializações primária na referência e alternativa uniforme como
diagnóstico do otimizador. O simplex C01 permite zeros exatos e minimiza
Brier sem a penalização do intercepto. Os dois controles respondem a
perguntas distintas. Reportar também uniforme, GRU MTL/IL fixos,
melhor especialista histórico, regressão logística de stacking,
bagging C02 e o benchmark externo escolhido no desenvolvimento.
Na ausência de compatibilidade de licença, informação ou suporte,
reportar indisponibilidade conforme critérios de elegibilidade, sem
troca após exposição.

Nas variantes adaptativas, usar quatro valores de lambda da C03
(0,003/0,03/0,3/3) por três blocos internos cronológicos, mesmas entradas,
sementes e orçamento. O constante tem um único ajuste livre do
intercepto, pois a grade de inclinação degenera. Para RAW versus
STRUCTURED, controlar a dimensão retida por transformações de
treino, com mesmo espectro penalizado, mesmo teto de parâmetros e
mesma contagem de candidatos. Reportar rank, parâmetros livres e
complexidade efetiva local, sem igualá-la a priori. Selecionar pelo
Brier interno, com desempate pré-definido pela penalização maior.
Treinar preditores base, calibradores, transformações e agregadores
somente em histórico anterior, por purging baseado em observação
efetiva do rótulo e intervalo informacional, considerando o maior
horizonte. Congelar pesos e pipelines externos antes do início do
respectivo bloco confirmatório. Uma configuração pré-registrada
atribuirá origem, calendários, safras, hashes e tratamento de falhas.

## Métricas, decisão e multiplicidade

Brier absoluto é primário. Efeito mínimo de interesse `δ = 0,001`
por comparação (escala de 0 a 1), cerca de 0,6% do Brier estático
observado de desenvolvimento (aproximadamente 0,165). É uma proposta
científica deliberada, sem derivar a margem do Δ observado, e requer
aprovação dos orientadores. MCC a limiar 0,5 como métrica classificatória
secundária descritiva, com accuracy, macro-F1, ROC-AUC, average precision,
log loss (clip 10⁻⁷) e ECE de 10 bins. Seeds 42 e 43 são sensitividades,
sem multiplicar o n. Reportar população, perdas e cobertura. Declarações
sobre MCC ou calibração não substituem o desfecho Brier.

Para P1/P2, construir ICs bilaterais Bonferroni de **97,5%** (familiares
95%) pelo bootstrap pré-especificado. Classificar superioridade material
de um contraste se todo o IC estiver abaixo de −δ; deterioração material
se estiver acima de +δ; equivalência prática se todo o IC estiver
estritamente dentro de (−δ,+δ); demais casos inconclusivos. A alegação
conjunta de superioridade ou equivalência exige que **os dois** contrastes
satisfaçam o mesmo critério. Um IC que exclui zero mas cruza uma margem
pode informar direção sem autorizar a alegação material. Para a família
secundária de sete diferenças, usar ICs bilaterais de
`1−0,05/7` por contraste (aprox. 99,29%), mesmos limites de efeito
para diferenças absolutas de Brier. Interpretar como família separada,
sem promover resultado secundário a primário. Outras métricas e
mecanismos têm caráter descritivo.

Em synthetic, propor 400 trajetórias por célula, de 1.000 origens após
warm-up fixo de 200, com 500/200/300 origens para desenvolvimento,
calibração e avaliação. Fixar no registro as sementes, a regra de corte
de horizontes e as três células de referência: a = 0,15, g = 0,10,
persistência 0,50 para Q1 (sinal visível 0,80 versus oculto), persistência
0,90 e sinal 0,80 para Q4 (estável versus invertido), e regime estável,
sinal 0,80 e persistência 0,90 para Q6 (adicionar dois membros fracos
versus dois fortes, com parâmetros de erro assinados). Manter os demais
fatores idênticos dentro do par. Q2/Q3 reportam RMS de discrepância da
probabilidade (referência 0,01) e L1 de pesos (referência 0,10) em
réplicas de treino. Estas são sensibilidades de mecanismo.

## Unidade, poder e tamanho

A unidade inferencial é o dia conjunto de origens no estrato externo e
a trajetória inteira no gerador. Clientes, moedas, âncoras, horizontes,
seeds e sobreposições de janela dentro da data viajam juntos.
Usar IC básico bilateral invertendo os quantis empíricos da diferença
bootstrap menos observada no pareamento. Usar blocos móveis contíguos, sem circularidade, com
10.000 réplicas, seed 2037, bloco primário de 10 dias elegíveis, estratificado
por domínio e janela temporal (sem ultrapassar partições), mantendo
pareamento e pesos. Dentro de cada janela, sortear inícios uniformemente
com reposição, concatenar até o tamanho da janela e truncar o último bloco.
Recalcular as médias e pesos dos estratos em cada réplica. Usar bootstrap pareado de trajetórias em sintéticos.
Registrar sensibilidades de 5 e 20 dias sem escolha por significância.
Para cada janela externa exigir pelo menos 40 dias elegíveis e publicar
diagnóstico de cobertura e dependência. Nenhum teste com blocos artificiais
é apresentado como evidência prospectiva de B0.

O planejamento normal aproximado usa `Var(Δ) ≈ Σ π_d² σ_d²/n_eff,d`,
com pesos π fixos, desvio-padrão pareado de dias e tamanho efetivo que
desconta a inflação serial. Estimar somente parâmetros de perturbação em
piloto de desenvolvimento autorizado ou contar dias e obter estimativa
cega, sem contrastes de desempenho do holdout. Para dois ICs bilaterais
de 97,5%, z = 2,241. Projetar pelo menos 90% de poder por comparação
(limite conservador de 80% para ambas, por união). Se o efeito verdadeiro
de ambos for −0,002, o afastamento da fronteira −0,001 é 0,001, e o alvo
`SE ≤ 0,001/(2,241+1,282) = 0,000284` guia superioridade.
Para equivalência, sob Δ = 0, `SE ≤ 0,001/(2,241+1,645) = 0,000257`
orienta o planejamento bilateral. Números ilustrativos com dispersão
diária igual e alocação balanceada:

| σ pareado por dia | n efetivo combinado para superioridade | n efetivo combinado para equivalência |
|---:|---:|---:|
| 0,003 | 112 | 136 |
| 0,005 | 311 | 378 |
| 0,010 | 1.242 | 1.511 |

Propor **378 dias efetivos combinados como cenário de referência**, cerca
de 189 por estrato se balanceados e σ = 0,005, além de pelo menos três
janelas temporais não sobrepostas por estrato. O n bruto deve
considerar inflação de dependência, heterogeneidade e dias inelegíveis.
O cenário não é um atestado de viabilidade. Antes de abrir, um plano de
poder aprovado deve simular cobertura e poder com a regra de blocos inteira
e congelar n, datas, parâmetros sintéticos e cobertura mínima. Se os recortes
não alcançarem o poder sob condições plausíveis, estender a coleta antes da
abertura ou manter o estudo exploratório. Sem extensão movida por
resultados intermediários. Um resultado impreciso segue inconclusivo.

## Regra de abertura e governança

1. Obter aprovação dos orientadores, aceite do custodiante independente e
   autorização de uso de cada fonte. Inventariar exposição, vintages,
   intervalos informacionais e logs de revisão. Maio continua desenvolvimento
   reservado, junho bloqueado. Um eventual uso de junho requer aprovação
   separada e não substitui a validação externa.
2. Registrar protocolo, hipótese, contraste, margem, datas, roster,
   configs, seeds, refits permitidos, critérios de elegibilidade e falha,
   poder e hash do executor antes de abrir rótulos. Exercitar a auditoria
   apenas em desenvolvimento ou dados sintéticos autorizados.
3. O custodiante sela rótulos e métricas das janelas. O executor emite
   previsões congeladas com timestamps e hashes. Ausência de trilha
   point-in-time, quebra de sigilo ou divergência de chaves suspende a
   classificação confirmatória do bloco. Não substituir um estrato
   inviável por outro depois de observar resultados. Abertura única após
   protocolo e previsões aceitos, sem aprovação implícita por este documento.
4. Liberar todos os contrastes e limitações em um relatório único, com
   trilha de acesso e identificação de desvios. Reformulações pós-abertura
   passam ao estágio exploratório e requerem novo conjunto independente
   para confirmação.

[Auditorias que condicionam a abertura](HOLDOUT_EXPOSURE_AUDIT.md) ·
[Disponibilidade de B0](B0_AVAILABILITY_AUDIT.md) · [Matriz de fontes](EXTERNAL_BENCHMARKS.md)
