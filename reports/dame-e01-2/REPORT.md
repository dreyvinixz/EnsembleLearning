# E01.2 — Quando a informação auxiliar ajuda a agregação

Foram avaliados 12 cenários pareados, 24 seeds e 2.400 decisões por
avaliação. Os controles são média uniforme, melhor especialista escolhido
no desenvolvimento, C01 simplex e P1 softmax constante penalizado.
Os gates RAW e STRUCTURED compartilham a família e a penalização de
intercepto de C03. RAW alvo usa apenas as probabilidades da tarefa-alvo.
Calibração foi pontuada sem ajuste ou seleção. A referência com informação
corrente utiliza a estrutura conhecida do gerador. O oráculo de desfecho
usa y para definir um limite inferior retrospectivo no envelope.

| Cenário | ΔBrier RAW vs C01 | ΔBrier STRUCTURED vs C01 | ΔBrier RAW alvo vs C01 |
| --- | ---: | ---: | ---: |
| Sinal parcialmente visível | −0,002706 | −0,001736 | +0,000606 |
| Sinal perfeitamente visível | −0,009166 | −0,008298 | +0,000606 |
| Canal sem informação | +0,000764 | +0,001580 | +0,000606 |
| Oculto independente | +0,000606 | +0,001512 | +0,000606 |
| Oculto persistente | +0,000536 | +0,001323 | +0,000536 |
| Visível persistente | −0,002488 | −0,001917 | +0,000536 |
| Inversão só na avaliação | +0,008918 | +0,009346 | +0,000606 |
| Redundância de interiores | −0,003348 | −0,003028 | +0,000151 |
| Vieses complementares | −0,002706 | −0,002039 | +0,000618 |
| Viés de um especialista | −0,002755 | −0,001929 | +0,000640 |
| Envelope amplo | −0,002443 | −0,000678 | +0,000844 |
| Envelope estreito | −0,002327 | −0,001800 | +0,000354 |

![Gap pareado entre agregação e C01](delta-brier.png)

Em sinal parcialmente visível, RAW venceu C01 nas 24 seeds e
STRUCTURED em 20. A referência analítica de informação corrente superou
C01 em 0,003860, e RAW ficou 0,001154 acima dela. O excesso de risco
condicional esperado de RAW em relação ao controle foi 0,001210.
P1 e C01 ficaram próximos nesse cenário, com ΔBrier de −0,000010
para P1. A comparação com dois controles estáticos preserva a
interpretação do ganho. Os pesos médios RAW dos dois endpoints foram
cerca de 0,305 e 0,294 em sinal parcial e permaneceram próximos sob
inversão, enquanto o Brier piorou nas 24 seeds. A disponibilidade de
sinal dentro da amostra não garantiu que sua orientação fosse estável.

Aumentar o desvio entre especialistas de 0,0777 para 0,1118 com um
envelope maior piorou o desempenho dos dois gates. Diminuir o rank
efetivo de cerca de 1,15 para 1,04 via redundância dos interiores também
elevou a correlação de erros de 0,956 para 0,987, mas RAW ainda
ganhou com a informação auxiliar disponível. Essas intervenções
revelam que o desacordo ou a diversidade medidos isoladamente são
insuficientes para identificar um sinal de seleção. A diferença
dinâmica desapareceu ou se inverteu quando o sinal corrente foi
ocultado, quando era ruído e quando se inverteu na avaliação.
O cenário oculto persistente limita-se a features correntes.
Rótulos passados, se disponibilizados com atraso, constituiriam
outro conjunto de informação.

Resultados completos em [summary.csv](summary.csv),
[diversity-summary.csv](diversity-summary.csv) e
[weights-summary.csv](weights-summary.csv). Os gaps são descritivos,
as sementes compartilham o desenho e E01.1 manteve o gate fechado.
A diferença de risco em simulações pareadas não permite extrapolar
para dados de mercado ou propor seleção de arquiteturas ou perdas.
O próximo estudo sintético justificável, caso aprovado, deve medir
sinais autorizados por atraso e detecção de inversão, mantendo C01
e P1 como controles.

A execução levou 7,0 s de parede com quatro processos CPU. O manifesto
registra a fonte executada e os hashes dos 24 shards, das tabelas e do
gerador. A primeira verificação sintética identificou que a função de
seleção de especialista devolve índice e vetor de perdas. O runner passou
a extrair só o índice antes do piloto válido e do lançamento completo.
O commit local de fonte antes da execução foi
`1a8c37b08eb54f67a7b8d491b5c6e84400946841`. O conteúdo publicado coincide
com o SHA-256 `cd66037bc2a79933b195911d78518aa0a28072ba4a360a1cb712904b2a73f76b`.

```sh
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
python scripts/run_dame_e01_2.py results/dame-e01-2-reproduction --pilot
timeout 1800 python scripts/run_dame_e01_2.py results/dame-e01-2-reproduction --jobs 4
python scripts/plot_dame_mission02.py aggregation results/dame-e01-2-reproduction /tmp/dame-e01-2-gaps.png
```
