# Gerador sintético E00

A implementação em `src/ensemble_learning/synthetic_regimes.py` prepara
uma trajetória isolada verificável por testes unitários. A matriz D02 de
trajetórias, treinamentos e avaliações permanece por executar.

## Variáveis e informação

1. **Centro.** Gerar um AR(1) Gaussiano de variância estacionária 1
   com parâmetro φ (padrão 0,65), estado anterior inicial normal padrão
   independente e inovação com escala √(1−φ²). Transformar
   `qₜ=0,5+0,25 tanh(zₜ)`. O ponto médio dos extremos do alvo revela qₜ.
2. **Regime e rótulo.** `Rₜ ∈ {−1,+1}` inicia equilibrado e segue transição
   simétrica com probabilidade s de permanecer. A probabilidade completa
   é `η_full=qₜ+gRₜ`, com padrão g=0,10. Um uniforme independente
   produz `Yₜ=1[Uₜ<η_full]`. Configurar g em [0;0,25].
3. **Envelope.** Os extremos alvo são `qₜ−a` e `qₜ+a`, padrão a=0,15.
   Seis especialistas internos usam viés fixo configurável por indivíduo
   e componentes de erro compartilhado e idiossincrático. A configuração
   permite até duas adições, sempre exatamente duas quando ativadas para
   que a cardinalidade seja pareada entre perfis de qualidade.
4. **Redundância e qualidade.** Cada desvio de ruído é
   `σ(ρU₀+√(1−ρ²)Uⱼ)` com uniformes centradas de variância 1,
   independentes do regime e do sorteio do rótulo. Quando σ>0, os
   resíduos internos após remover os seus vieses têm correlação ρ²
   entre si. Em ρ=1, especialistas com viés igual são duplicatas exatas.
   σ e vieses controlam o erro individual. Antes de gerar, exigir
   `max|bias|+√6 σ≤a`; assim os interiores permanecem dentro da faixa
   sem clipping. Não há implicação monotônica para a correlação de
   resíduos **contra Y**, que ainda compartilham o erro do próprio desfecho.
5. **Sinal.** Um canal simétrico inverte R com probabilidade 1−α, α
   padrão 0,80. O gate recebe o tensor de probabilidades alvo e dois
   canais auxiliares na mesma âncora, todos 0,5 exceto a célula codificada
   como `0,5+0,1S` se o sinal estiver visível. Os auxiliares são
   representação sintética e não novos alvos. A inversão da relação
   sinal–regime troca o sinal transmitido do início bruto da avaliação
   em diante, sem afetar R, q, Y, probabilidades alvo ou envelope.
6. **Verdade analítica.** A trajetória de auditoria contém os latentes,
   `η_full`, resultado, maturação e `η_current`. Este último é a
   probabilidade condicional baseada somente nas previsões correntes sob
   a distribuição equilibrada, tratando a orientação do canal como
   conhecida no cálculo de referência. Um modelo ajustado antes da
   inversão não recebe essa orientação futura como feature. Para
   regime persistente, `η_current` não representa a posteriori com
   histórico, que depende da informação permitida e das liberações.

## Experimentos pareados e partições

`generate_trajectory(design, schedule, seed=...)` usa cinco fluxos
separados de `SeedSequence` (centro, regime, sinal, erros, desfecho).
As intervenções pareadas conservam semente e agenda. O número de
ruídos por âncora independe da quantidade de adições, então o roster
original mantém as mesmas probabilidades. Tornar o sinal visível
modifica apenas um canal auxiliar e o estimando informacional
`η_current`. Os resultados, tabela de especialistas, envelope e
oráculo realizado são exatamente iguais, como verificado nos testes.

O padrão D02 é warm-up de 200 e partições nominais 500/200/300.
A maturação sintética padrão é uma origem após a decisão. A função
`origins` exclui o final de cada partição quando a disponibilidade
atinge ou ultrapassa o próximo limite. Com atraso 1, as contagens
elegíveis são 499/199/299. São índices ordinais, desvinculados dos
calendários externos. Definir no registro futuro a relação com o
horizonte e o descarte de fronteira. O método `gate_inputs(partition)`
entrega apenas arrays de probabilidades somente-leitura. Os campos de
verdade e disponibilidade ficam no objeto de auditoria, e OOF futuro
deverá construir o treino elegível sem concatená-los como features.

## Oculto independente versus oculto persistente

Quando s=0,5, R corrente é independente do passado inteiro e, com S
oculto, é independente das probabilidades de entrada. O risco ideal
baseado nessas informações é minimizado em qₜ. Quando s>0,5, ocultar S
remove apenas a informação corrente do canal. R passado pode ter sido
parcialmente inferido de rótulos elegíveis ou sinais anteriores.
Por exemplo, a média a priori do regime corrente à luz de uma posteriori
anterior m é `(2s−1)m`. Portanto, é preciso registrar se as avaliações
usam somente features correntes ou histórico autorizado, incluindo
quais desfechos já maturaram. Em revisão futura, só chamar um regime
de não aprendível a partir do passado sob a hipótese de independência
e de ausência de outro canal com informação de R.
[Controles analíticos](ANALYTICAL_CONTROLS.md)
