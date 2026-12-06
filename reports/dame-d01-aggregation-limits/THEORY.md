# Risco, oráculos e identificabilidade

## Risco condicional de Brier

Seja `Y ∈ {0,1}` e seja `F` a informação disponível no instante da
decisão. Defina `η = P(Y=1 | F)`. As probabilidades de oito especialistas
`P = (p₁,…,p₈)`, o escore emitido `q` e quaisquer pesos causais são
mensuráveis em `F`. O risco condicional é

```text
E[(q − Y)² | F] = η(1 − η) + (q − η)².
```

A derivação escreve `q − Y = (q − η) + (η − Y)`. O termo cruzado tem
esperança condicional zero, pois `E[Y−η | F]=0`. O primeiro termo na
expressão final é a variância condicional irredutível dada `F`. O segundo é
o erro quadrático entre a probabilidade emitida e a verdadeira probabilidade
condicional, que depende da informação escolhida. Integrar a expressão
sobre `F` dá o risco esperado. Trata-se de uma propriedade do escore Brier,
independentemente de a disponibilidade histórica de B0 ter sido verificada.

## Ótimo convexo

Com `w ≥ 0` e `1ᵀw=1`, qualquer combinação `q = Pᵀw` pertence ao
intervalo fechado `[ℓ,u] = [min pᵢ,max pᵢ]`. Para `ℓ<u`, todo ponto
desse intervalo é obtido interpolando entre um especialista em cada
extremo. Se `ℓ=u`, o intervalo é um ponto. Minimizar o termo quadrático
do risco, para `η` conhecido, dá

```text
q* = clip(η, ℓ, u)
R* = η(1 − η) + (clip(η, ℓ, u) − η)².
```

Quando `η` pertence ao intervalo, o risco mínimo é a incerteza
irredutível. Fora dele, a distância ao quadrado é o custo da restrição
convexa. Para um `q` factível, o excesso de risco sobre `q*` é
`(q−q*)² + 2(q−q*)(q*−η)`. A desigualdade de projeção assegura que o
produto no segundo termo seja não negativo. A solução em probabilidade
é única, inclusive quando há várias representações em pesos.

## Seis referências distintas

| Referência | Informação e restrição |
|---|---|
| Oráculo de observação | Usa o rótulo realizado de cada âncora, minimizando a perda observada. Como Y é binário, a projeção de Y no envelope seleciona o extremo apropriado e coincide com a perda do melhor especialista naquela âncora. |
| Oráculo de pregão | Usa todos os rótulos realizados de um pregão para escolher um único especialista fixo naquele pregão. Minimiza a soma de perdas entre os oito especialistas, preservando o peso por âncora. |
| Ótimo condicional | Projeta a verdadeira probabilidade condicional η, desconhecida na prática, na faixa disponível no instante da decisão. Minimiza risco esperado. |
| Melhor especialista histórico | Escolhe um especialista minimizando Brier no histórico OOF elegível e o aplica ao período seguinte. Empate usa a ordem canônica. |
| Agregação estática | Estima um vetor simplex constante com Brier do histórico elegível para cada fold e horizonte. O vetor muda quando um novo histórico é elegível. |
| Agregação adaptativa | Usa uma regra ajustada no histórico elegível para transformar as probabilidades disponíveis em cada âncora em pesos. A disponibilidade histórica real de B0 continua pendente. |

Em cada observação, o rótulo realizado dá ao oráculo retrospectivo uma
informação que uma regra prospectiva não possui. Em particular,
`E[min_q L(Y,q) | F] ≤ min_q E[L(Y,q) | F]`. Portanto, a diferença
entre o oráculo e as previsões congeladas é uma distância retrospectiva
entre procedimentos com informação distinta. Ela não quantifica um ganho
prospectivamente recuperável. O oráculo por pregão tem uma restrição mais
forte e ainda usa resultados do próprio pregão.

## Identificabilidade dos pesos

Em uma âncora com probabilidades distintas, as condições `1ᵀw=1` e
`Pᵀw=q` são duas restrições lineares independentes. Para valores de q
interiores, o conjunto factível pode conter uma seção do simplex com
dimensão seis. Na fronteira, a dimensão depende da multiplicidade do
extremo. Se todos os pᵢ coincidem, qualquer vetor do simplex produz o
mesmo q.

Num conjunto de treino, para dois vetores estáticos w e v com soma um,
a diferença vetorial de previsões é `M(w−v)`, com M a matriz âncora ×
especialista. Se H é uma base ortonormal de contrastes de soma zero, então
`w−v = Hδ`. A curvatura do Brier na coordenada de contraste é
`2HᵀMᵀMH/n`. Núcleos de `MH` geram equivalência exata. Valores
singulares pequenos permitem mudanças grandes em pesos para mudanças
pequenas em probabilidades, se as perturbações permanecerem no simplex.
A análise inclui o espectro não centrado de `MH` para essa geometria e
o centrado para a variabilidade ao redor das médias das probabilidades.
Rank completo do desenho afasta equivalência linear estática exata no
treino, mas curvatura fraca ainda limita a leitura dos pesos individuais.
A análise é associativa e não identifica a contribuição causal de um
especialista.

A parametrização C03 por sete coordenadas de Helmert remove a invariância
dos logits que diferem por uma constante comum. Isso identifica as
coordenadas dos logits para um vetor de pesos interior, embora representações
redundantes e a projeção de oito pesos em uma probabilidade ainda limitem
a interpretação. A solução simplex C01 pode usar exatamente peso zero.
Um gate softmax de inclinações zero representa qualquer vetor de pesos
estritamente positivos com intercepto finito. Pontos de fronteira
surgem em limite. Além disso, a penalidade do intercepto C03 em direção
à referência estática suavizada muda o problema mesmo com inclinações
nulas. Portanto, o caso constante regularizado e o controle simplex
exato têm objetivos e domínios distintos.

A otimização direta de Brier sobre o simplex constante é convexa. O
objetivo de Brier composto com softmax de logits lineares não é
globalmente convexo em geral. Um gradiente pequeno certifica a
estacionariedade numérica exigida. Diferenças de objetivo de treino
entre inicializações evidenciam a sensibilidade da solução local.

## Decomposição retrospectiva da diferença de perda

Para `d = p_adapt − p_static`,

```text
(p_adapt − y)² − (p_static − y)² = 2(p_static − y)d + d².
```

O sinal de `d²` é positivo. Na média, o termo cruzado é negativo quando
a alteração tende a acompanhar o resíduo realizado `y − p_static`.
Seu valor também depende das escalas de ambos. O custo quadrático é não
negativo e mede a magnitude da alteração na previsão. A decomposição usa a
previsão estática como referência e os resultados observados posteriormente.
Ela não identifica um efeito causal. Condicionalmente a `F`, a esperança
do termo cruzado é `2(p_static − η)d`, que depende da probabilidade
condicional desconhecida.
