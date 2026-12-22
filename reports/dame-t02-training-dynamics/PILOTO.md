# T02.2 · Piloto de fidelidade

Foram reproduzidos quatro braços da seed 42 em quatro folds. **112 checkpoints**
têm conteúdo idêntico ao T01, incluindo tensores, otimizador e RNG no estado de retomada.
As previsões, métricas e históricos sem tempos também são idênticos.
Os hashes das partições e das inicializações conferem. O T01 registra a assinatura da população
ordenada e a seed do loader, além do RNG terminal da sondagem. Os logits de cada passo original
e a sequência bruta de lotes do arquivo T01 não estão disponíveis como logs separados.

Foram coletados **2704 lotes fixos** sem passo de otimizador
e **1147 passos reais amostrados**. As verificações por época
cobriram pesos, buffers, gradientes armazenados, estados do otimizador e scaler, RNG CPU/CUDA,
gerador do loader e modo dos módulos. No estado comum com o T02.1, **640**
lotes, **960** linhas de tarefa e **320** linhas de pares
reconciliaram com os hashes e as tolerâncias fixadas antes do piloto.

A análise tem dois contrastes e uma seed. As trajetórias permitem inspecionar mudanças de
cosseno e projeção ao longo das fases, sem estabelecer valor incremental sobre o T02.1
para o conjunto das tarefas. Fevereiro–abril e maio continuam recortes separados de desenvolvimento.
A persistência é a fração de conflitos que permanecem no mesmo lote fixo e par na época seguinte.
Os passos reais medem a alteração AdamW após a atualização original, incluindo momentos
e weight decay. Seus alinhamentos são descrições associativas.

O benchmark foi omitido. A campanha completa não foi iniciada e a cadência aqui é do piloto.

## Leitura exploratória

No ajuste interno da seed 42, nos três folds OOF, B15 ← B5 teve cosseno
médio por fold de 0,121–0,224, com ΔBrier entre −0,006364 e −0,003368.
B10 ← B15 teve cosseno médio de 0,550–0,657. Seu ΔBrier variou de
−0,000491 a +0,012869. O alinhamento permaneceu maior neste segundo
braço ao se resumir as épocas, apesar da diferença de desempenho entre os
folds. Isso confirma a necessidade de distinguir geometria e efeito
preditivo nesta amostra. A comparação de valor incremental com o T02.1
continua em aberto.

O CSV agregado adjacente separa as fases e os recortes. Tempos por braço
do piloto variaram de 49,8 a 59,1 segundos com dois workers e fases probe/final
sequenciais por braço. Esses tempos descrevem a execução, sem estimar
overhead ou comparar configurações de paralelismo.
