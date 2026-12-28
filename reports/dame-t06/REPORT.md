# T06 · Supervisão, escala e assimetria sintéticas

O gerador AR tem processos específicos, um componente observado
compartilhado e componentes latentes. O modelo recebe o estado observado
na origem. As classes Bernoulli usam médias futuras nos horizontes 2 e 6
na definição da verdade. Treino e avaliação usam trajetórias e RNGs
independentes. O atraso declarado excede o horizonte máximo. Como
a avaliação é uma trajetória independente, nenhuma janela passa entre
partições. Corrupção é exclusiva da supervisão de treino. Força do sinal
observável, intensidade latente e inversão da relação com o fator comum
são parametrizadas independentemente do horizonte.

Os 216 cenários-trajectórias (nove mecanismos × 24 seeds) produziram
648 ajustes e 864 escores por alvo. IL e MTL usaram a mesma inicialização,
100 passos AdamW e o mesmo calendário de minibatches no bottleneck
tanh de quatro unidades. A perda é BCE de cada tarefa, com pesos
uniformes no MTL. As 512 origens de avaliação de cada trajetória são
correlacionadas. A unidade de resumo é a trajetória independente.
Os intervalos t são descritivos, sem multiplicidade entre cenários.

| Cenário | G longo→curto | G curto→longo | A |
| --- | ---: | ---: | ---: |
| Independente | −0,000707 | −0,001123 | −0,000416 |
| Carga comum igual | −0,000329 | −0,000754 | −0,000425 |
| Sinal observado mais forte no curto | −0,000214 | −0,000473 | −0,000258 |
| Sinal observado mais forte no longo | −0,000683 | −0,000789 | −0,000106 |
| Latente maior no curto | −0,000069 | −0,001042 | −0,000973 |
| Latente maior no longo | −0,000296 | −0,000503 | −0,000207 |
| Ruído de treino no curto | −0,000769 | −0,000021 | +0,000748 |
| Ruído de treino no longo | −0,000096 | −0,000907 | −0,000810 |
| Relação conflitante | −0,000403 | −0,000075 | +0,000328 |

![Assimetria por mecanismo](asymmetry.png)

Depois de trocar a supervisão corrompida, a média de A mudou de
+0,000748 para −0,000810 Brier. A diferença emparelhada dos dois
cenários foi +0,001559 (DP 0,002717, 17 de 24 positivas) na ordem
ruído curto menos ruído longo. A janela temporal e as classes limpas
foram preservadas. Isso demonstra que neste gerador a direção pode
mudar com a qualidade de supervisão. Mesmo onde A foi positiva, os
dois G médios foram negativos. Todos os intervalos marginais t para A
incluíram zero. As versões com sinal observável mais forte em uma
direção ou outra não produziram inversão clara nas médias. A carga
comum igual não torna os horizontes intercambiáveis, pois as médias
futuras têm comprimentos diferentes. O cenário de conflito testa a
orientação desse fator, não atribui o resultado ao cosseno instantâneo.

O piloto usou uma seed separada. A campanha durou 25,0 s em CPU.
Os resultados individuais e scores esperados sob a verdade latente
ficaram locais. A comparação é específica a um bottleneck, orçamento
e gerador. Ela não afirma validade externa, benefícios esperados em
B0 ou superioridade universal de uma direção.

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_dame_t06.py results/dame-m03-t06-reproduction --pilot
timeout 900 python scripts/run_dame_t06.py results/dame-m03-t06-reproduction
python scripts/plot_dame_mission03.py t06 results/dame-m03-t06-reproduction /tmp/t06.png
```
