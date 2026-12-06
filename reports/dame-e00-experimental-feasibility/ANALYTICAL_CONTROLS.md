# Controles analíticos e especificação do comparador

## Risco, projeção e informação

Para Y binário e informação I que sustenta η = P(Y=1 | I), o risco de
emitir p é `η(1−p)²+(1−η)p² = η(1−η)+(p−η)²`. Se as probabilidades
dos especialistas delimitam [l,u], toda combinação convexa fica nesse
intervalo e cada ponto é atingível pela combinação dos extremos.
O mínimo condicional em probabilidade é `clip(η,l,u)`. O oráculo
retrospectivo projeta o **resultado observado** no intervalo. Ele
responde a uma pergunta diferente, sem medir o ganho prospectivo
alcançável.

Suponha q conhecido, R independente de q e equilibrado em {−1,+1},
`P(Y=1|q,R)=q+gR`, e um sinal simétrico S ∈ {−1,+1} com
`P(S=R|R,q)=α≥1/2`. O canal é condicionalmente independente da
aleatoriedade de Y dado q,R. Suponha também que a informação
corrente sem S não contenha outra evidência sobre R. Então
`E[R|q]=0` e, por Bayes, `E[R|q,S]=(2α−1)S`. A probabilidade
condicional visível é `q+g(2α−1)S`.

Se q e a probabilidade com sinal pertencem ao envelope (raio a pelo
menos `g(2α−1)`), o ganho ideal esperado em Brier é

```text
E[perda(q,Y) − perda(E[Y|q,S],Y)]
  = E[(E[Y|q,S] − E[Y|q])²]
  = g²(2α−1)².
```

A primeira igualdade segue da ortogonalidade da esperança condicional
ou de expandir o quadrado. Com a menor, usando
`k=min{a,g(2α−1)}`, o ganho projetado é
`2g(2α−1)k − k²`, sob o mesmo centro e envelope simétrico.
Em α=0,5 ou g=0 o ganho é zero. Se o regime inverte o canal no teste,
um oráculo informado da inversão troca a orientação. Um preditor que
mantém a antiga orientação pode piorar. A fórmula é uma dedução
elementar, sem reivindicação de originalidade, e não é uma garantia
de que o gate ajustado aprenda o ótimo ou detecte a inversão.

Quando a história permitida for H e o regime persistir com probabilidade
s, `E[Rₜ|Hₜ₋₁]=(2s−1)E[Rₜ₋₁|Hₜ₋₁]`. No teste unitário, q=0,5 e g=0,1:
uma observação anterior Y=1 leva a P(R anterior=+1)=0,6. A
probabilidade corrente é 0,500 com s=0,5 e 0,516 com s=0,9.
Por isso a comparação corrente não se estende automaticamente ao
gate com histórico. O teste usa uma enumeração curta, sem treino.
[Especificação do gerador](SYNTHETIC_GENERATOR_SPEC.md)

## Controle futuro · softmax constante penalizado

Para K=8 na C03, usar a mesma matriz H de Helmert (8×7) e o mesmo
espaço de entrada, pesos da amostra, probabilidades OOF e targets.
Fixar toda inclinação em zero. Com a solução histórica simplex
`w_C01` obtida no mesmo conjunto de desenvolvimento elegível, usar
`q_ref=0,95 w_C01+0,05 u`, onde u é uniforme, e
`b₀=Hᵀ log(q_ref)`. O controle P1 minimiza em b∈R⁷

```text
L(b) = mean[(P·softmax(Hb) − y)²] + (0,0001/2) · ||b−b₀||² .
```

A penalização e o fator 1/2 são os da C03. Usar início em b₀ como
primário e b=0 como diagnóstico, mesmo critério de convergência
aprovado e registrar objetivo e gradiente. O termo de inclinação da
C03 desaparece quando fixada em zero. Cada vetor de peso com intercepto
finito é positivo. O controle pode diferir do simplex C01, que
minimiza Brier em pesos w≥0, soma 1, sem penalidade, e admite zeros
exatos. A função C01 é convexa em w. A composição softmax-penalidade
restringe a parametrização e um pequeno gradiente não garante
optimalidade global. P1 mede a inclusão de inclinações dentro da família
regularizada. P2 compara com a referência simplex que responde a uma
pergunta de desempenho diferente.

Um teste avaliou a função C03 existente em parâmetros arbitrários com
inclinações zero e verificou a expressão acima, sem otimização. Esta
especificação não ajustou o controle em dados reais nem criou um gate.
[Código C03 no commit-base](https://github.com/dreyvinixz/EnsembleLearning/blob/c422f1836fc7c4fd43f85d35835eb6b4421f7f3c/src/ensemble_learning/eight_expert_gate.py)
