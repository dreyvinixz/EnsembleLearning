# T05 · Caracterização das tarefas B0

As chaves e classes dos 30 arquivos IL arquivados foram verificadas
contra as âncoras causais comuns. Os folds têm 7.858, 10.091, 9.029 e
8.121 âncoras. Fit e treino completo pré-fold são separados das
estatísticas retrospectivas. A política é prior_session. A
disponibilidade histórica B0 é NOT_EVALUATED. O rótulo não é interpretado
como retorno a horizonte fixo.

| Tarefa | Prevalência no fit de fold04 | Entropia (bits) | Transição a 1 min | Segmento mediano | Autocorr. a 15 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| B5 | 0,5171 | 0,9992 | 0,1002 | 7 min | 0,0124 |
| B10 | 0,5103 | 0,9997 | 0,0483 | 13 min | 0,0726 |
| B15 | 0,5133 | 0,9995 | 0,0323 | 17 min | 0,2070 |

![Taxa de transição no fit](transitions.png)

A informação mútua no fit de fold04 para B5/B10, B5/B15 e B10/B15 foi
0,3735, 0,2614 e 0,4900 bit, com kappa 0,6865, 0,5831 e 0,7733.
As tabelas incluem as duas entropias condicionais, contingências,
transições por classe, autocorrelações e durações. Segmentos param
nas lacunas ou trocas de sessão e instrumento e podem estar censurados.
O escore Markov descreve a previsibilidade dos rótulos de treino sob
a observação do rótulo adjacente, indisponível em uso intradiário.

| Período | Tarefa | Brier IL (DP entre seeds) | Skill vs prevalência | CE | MCC |
| --- | --- | ---: | ---: | ---: | ---: |
| OOF | B5 | 0,15897 (0,00202) | 0,36485 | 0,47400 | 0,51245 |
| OOF | B10 | 0,17670 (0,00411) | 0,29399 | 0,52140 | 0,45431 |
| OOF | B15 | 0,18233 (0,00261) | 0,27086 | 0,53866 | 0,44355 |
| Maio | B5 | 0,15149 (0,00081) | 0,39535 | 0,45140 | 0,52286 |
| Maio | B10 | 0,16787 (0,00123) | 0,32874 | 0,49804 | 0,48387 |
| Maio | B15 | 0,18037 (0,00180) | 0,28064 | 0,53234 | 0,45021 |

O BSS usa prevalência das âncoras do treino completo pré-fold.
Brier e CE ponderam igualmente os pregões. BSS = 1 − Brier IL /
Brier da referência, calculado no período e resumido entre seeds.
MCC usa limiar 0,5 no fold e se resume por pesos de número de pregões.
Melhores épocas internas médias em OOF: 7,46, 5,94 e 4,47. A tabela
IL contém também perdas iniciais e melhores e a execução por fold.
Época menor não distingue parada precoce de aprendizado mais rápido.

Maior persistência de B15 coexistiu com menor skill IL. Isso distingue
estrutura dos rótulos de dificuldade sob features causais, sem explicar
causalmente a assimetria. T02.5 usa propriedades do fit de cada fold.

Reprodução com a worktree T01 irmã e a entrada autorizada identificada
pelo hash SHA-256 de T01. A fonte executada foi versionada antes da
ordenação de imports e tinha SHA-256
6b4b68f3c437d18820d633494977dc01d9dd734b1fe9b6d93c86e60e5b0f4082.

```sh
PYTHONPATH=src:. python scripts/run_dame_t05.py "$SNAPSHOT" results/dame-m03-t05-reproduction
python scripts/plot_dame_mission03.py t05 results/dame-m03-t05-reproduction /tmp/t05.png
```
