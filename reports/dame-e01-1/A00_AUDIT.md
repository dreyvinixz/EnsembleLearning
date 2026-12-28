# A00 — Integridade, estimandos e dependências

Na inspeção dos PRs abertos #18, #19, #20 e #21, os heads eram
`619dba1039c8ec077f3b40a4d1541641f9b2865a`,
`264b7b80d71c61d97ab63a4f411d02d8a574f53f`,
`9eab261b6cbe8f6abbf89c98018c8443fd18c809` e
`572de8d18c663a3a90b963ce76ca8c1fbe53c7c4`. T02.1 é `6d3af19`.
O merge-base #19/#20 é `5d8ebf0` e #20/#21 é `c321c94`.
O CI foi aplicado por commits equivalentes, com diffs vazios em
`.github/workflows/ci.yml` e `tests/test_dame_t02_transfer_analysis.py`
entre tips. T03 acrescenta quatro arquivos de protocolo, validação e testes.
E01 acrescenta seu código e protocolo, handoff e relatório da campanha.
As novas branches partem de #21 e de seus descendentes explícitos.
Nenhum dos quatro PRs foi mesclado.

A auditoria verificou roster, hashes de probe/final, política prior_session,
identidades de particionamento e amostragem, payloads locais de T02.1,
T02.3, T03.0 e E01. As previsões finais de todos os 120 braços coincidem
byte a byte com o replay. A auditoria de T02.2 validou 6.000 hashes
e o manifesto preserva as 3.360 comparações exatas de estado.
Todos os hashes de fontes T01 foram localizados. A exceção de fonte
T02.2 foi reproduzida removendo apenas a opção CLI 4 do runner atual.
Os manifestos e as datas das 120 previsões demonstram que a verificação
usou apenas fevereiro–maio. Isso não constitui certificação global dos
acessos históricos da máquina.

## Errata T02.3 — Resposta por fold

No consolidador T01, ΔBrier é primeiro calculado sobre probabilidades
pareadas por âncora, depois agregado por pregão com pesos iguais entre
âncoras daquele pregão. Cada pregão recebe peso igual na média do período.
A reconstrução independente bateu com paired-daily e com as 720 linhas
seed/contraste/período a tolerância 1e-12. As três assimetrias são
diferenças entre direções contrárias no mesmo pregão, antes de agregar.
Os folds têm 17, 22, 20 e 17 pregões. A diferença máxima entre média simples
por fold e a média OOF por pregão foi 0,0012170 por seed/contraste.
A diferença máxima entre pesos OOF por pregão e por âncora foi 0,0003229.

Em `transfer-gradient-by-seed-fold.csv`, o desfecho por período foi
repetido nas linhas dos três folds OOF. As 540 linhas OOF diferem da resposta
específica do seu fold (diferença máxima 0,0191892), enquanto as 180 linhas
de maio coincidem com fold04. A tabela por seed/período conserva o estimando
correto após agregar, e a tabela histórica por fold não deve ser interpretada
como ligação com desempenho do próprio fold. A agregação histórica de
atributos de gradiente dava pesos iguais aos folds. T02.4 usa desfechos
reconstruídos de cada fold. O original está intacto. As colunas originais e
corrigidas estão lado a lado em
`results/dame-mission02-audit-v1/fold-response-audit.csv`.

Reprodução, na raiz da worktree com o ambiente existente:

```sh
PYTHONPATH=src:. python scripts/audit_dame_mission02.py results/dame-mission02-audit-reproduction
```

A fonte executada de T02.1 foi verificada separadamente no arquivo local
`results/t02-checkpoint-executed-runner.py` da worktree T02.1. Seu SHA-256
`31a750bfff970448cc6fa94ac10db37f559be2689b636a059867c1090ff0fe27`
coincide com o manifesto de coleta. Os dois módulos de diagnóstico e
treinamento também coincidem com o manifesto naquela worktree.
