# D01 · Protocolo diagnóstico congelado

Base C03 `6689d76b4e65f52440cd4cf8f6e9d74805ea756b`. Esta consolidação é
exploratória e reanalisa resultados já observados. Nenhum gate, especialista,
hiperparâmetro, limiar ou partição pode ser ajustado. Preservar integralmente os
artefatos e intervalos anteriores. Ler somente a partição OOF corrigida A04
de fevereiro a abril e os painéis C02/C03 de março a abril. Verificar os
manifestos, os hashes das entradas e as chaves completas de cada previsão.
A disponibilidade histórica B0 segue `NOT_EVALUATED`. Maio e junho não
participam. As análises de desempenho usam 19.120 âncoras por horizonte,
10.091 em março e 9.029 em abril. Fevereiro é histórico descritivo para
diversidade e sequência temporal.

## Diversidade e trajetória

Para 5/10/15m, folds 01/02/03 e março–abril agrupado, calcular separadamente
média das seeds e seeds 42/43. Entre os oito especialistas, usar correlação
de Pearson das probabilidades e resíduos y−p, covariância amostral de
resíduos e discordância no limiar herdado 0,5. Identificar pares da mesma
arquitetura (IL/MTL), arquiteturas distintas na mesma estratégia, e pares
que mudam ambas. Para IL/MTL de grupo, formar as médias uniformes de
arquiteturas. A decomposição de diversidade dos pares reporta também
a vantagem retrospectiva média da escolha de menor perda contra o melhor
especialista fixo do par.

Publicar espectro da matriz centrada de probabilidades e do desenho restrito
ao subespaço de pesos que somam zero, espectro por variância e rank efetivo
entrópico em energia singular. Para a amplitude do envelope, reportar
média e quantis 5/25/50/75/95. Por especialista, reportar Brier, melhor
perda por âncora dividida entre empates exatos, frequência de vitória
única, custo da remoção de um especialista no oráculo de envelope e mudança
de Brier da média uniforme ao removê-lo. Esses dois últimos diagnósticos
distinguem extensão do envelope retrospectivo e efeito no controle
uniforme. Definir os oráculos por observação e pregão sobre o roster
congelado, com empate determinístico pela ordem canônica. Também registrar
o menor Brier com uma previsão por observação dentro do envelope e a
melhor escolha retrospectiva de um único especialista por período.

Para os 28 pares e o par de grupos, definir vantagem assinada como perda
do segundo menos perda do primeiro. Agregar por pregão por média de
âncoras. Publicar distribuição das diferenças de perda por âncora de cada
período, médias por pregão, lag 1/2/3 de Pearson por mês e sequência completa
(dias úteis observados), persistência de sinal excluindo empates e rankings
de Brier por pregão. Comparar rankings adjacentes por Spearman e mudanças
de líder, examinar a concordância entre horizontes e seeds nas séries
pareadas por pregão e comparar os rankings do histórico elegível com o
mês seguinte (fevereiro→março e fevereiro–março→abril). Estes rankings são
diagnósticos e não selecionam modelos ou reescrevem previsões.

## Diferenças de Brier e C03

A expansão exata é `ΔBrier = 2(p_static − y)(p_adapt − p_static) + (p_adapt − p_static)²`.
O termo quadrático é somado. Um sinal de menos violaria a identidade
já no caso p_static = y. Registrar erro máximo absoluto da reconstrução
por âncora e as duas médias por horizonte, fold e variante, pool e macro.
Usar C01 estática exata nos contrastes principais. DAME-L/S só dispõem de
previsões adaptativas na média das seeds. DAME-8 tem as três variantes.
Como controle de sensibilidade, comparar as seeds individuais dos gates
C03 tanto à C01 congelada quanto à estática simplex da mesma seed já
registrada nos checkpoints C03. Nunca refazer o ajuste. Usar as saídas
primárias, e ler objetivos e diferenças das inicializações apenas para
diagnóstico.

Preservar os ajustes selecionados C03. Consolidar a relação entre dimensão
de entrada, rank, dimensão retida, parâmetros livres, graus de liberdade
efetivos, lambda nas duas extremidades do grid, entropia, número efetivo,
distância estática, dispersão intra/interpregão, gradiente e sensibilidade
de objetivo, pesos e probabilidades às inicializações. Distinguir
softmax constante com intercepto regularizado da solução simplex exata.

## Sensibilidade à dependência entre pregões

Usar a média das seeds e duas famílias de controle: cada um dos nove
métodos DAME (L, S e sete gates C03) menos estático C01 e os cinco contrastes
de representação da C03. Para cada combinação calcular Brier e MCC em
5/10/15m e macro. A família D01 tem 112 estimativas simultâneas. Em separado,
para cada tamanho de bloco fixo 1, 3 e 5, fazer 5.000 reamostragens circulares
de blocos consecutivos de pregões, estratificadas dentro de março e abril.
Sortear inícios com reposição uniformemente, completar o tamanho do fold
e truncar apenas o último bloco. Usar a mesma reamostragem para todos os
métodos e horizontes. Usar semente 42 e intervalos max-T centralizados de
95% dentro de cada procedimento. Reportar todos os tamanhos, sem combinar
intervalos ou escolher o mais favorável. Bloco 1 é a referência de
independência entre pregões para a família D01. A circularidade aproxima a
dependência de curto prazo e introduz uma junção artificial no fim de
cada mês. Os ICs anteriores mantêm seus escopos originais. Nenhum teste de
equivalência é planejado. Dois folds e 42 pregões limitam as conclusões.
