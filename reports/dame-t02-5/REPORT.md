# T02.5 · Diagnósticos parcimoniosos

Seis direções de pares produzem 240 linhas seed/fold com respostas
ΔBrier específicas de cada fold. A validação cronológica exclui
folds futuros e a seed de avaliação. OOF tem 120 linhas dos folds 02–03.
Maio tem 60. Os blocos fixos usam ordem temporal (M0), dificuldade
estimada no fit, estrutura dos rótulos do fit e três diagnósticos
de gradientes do prefixo 0–3. LOSO no mesmo calendário é sensibilidade.

| Bloco | RMSE OOF ridge 0,5 | RMSE maio ridge 0,5 | RMSE OOF EDF igual | RMSE maio EDF igual |
| --- | ---: | ---: | ---: | ---: |
| M0 | 0,002631 | 0,002296 | 0,002631 | 0,002296 |
| Dificuldade | 0,002637 | 0,002282 | 0,002576 | 0,002286 |
| Estrutura dos rótulos | 0,002930 | 0,002264 | 0,002817 | 0,002283 |
| Gradientes | 0,003136 | 0,002514 | 0,002727 | 0,002417 |
| Conjunto | 0,003314 | 0,002421 | 0,002754 | 0,002362 |

![RMSE em validação cronológica](rmse.png)

Reduzir os 162 atributos longitudinais de T02.4 para três diagnósticos
iniciais continuou sem ganho de RMSE. Dificuldade mostrou redução pequena,
sensível ao controle de capacidade. A melhora da estrutura de rótulos
em maio não se repetiu em OOF. Os recortes foram reutilizados para
desenvolvimento e compartilham IL e datas. Isso não identifica mecanismo
causal nem seleciona configuração para confirmação.

Na análise complementar, a penalização foi ajustada para igualar
os graus de liberdade efetivos de M0 (2,719) em cada split usando a
matriz de treino, sem olhar o desfecho. A análise original a penalidade
fixa está separada. As tabelas incluem medidas por assimetria, penalidades
0,1 e 1, LOSO, RMSE, MAE, R², Spearman e sinal.

```sh
PYTHONPATH=src:. python scripts/run_dame_t02_5.py results/dame-m03-t025-reproduction
PYTHONPATH=src:. python scripts/sensitivity_dame_t02_5.py results/dame-m03-t025-edf-reproduction
python scripts/plot_dame_mission03.py t025 results/dame-m03-t025-reproduction /tmp/t025.png
```
