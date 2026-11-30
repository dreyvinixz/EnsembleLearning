# Auditoria de preparação — WIN mensal, 30/11/2026

Base de código `ad82d6d5409f1f011db8fc8c13f268ceb20476fe`, branch local
`audit/win-monthly-rerun`. Auditoria em leitura do CSV, sem banco de origem,
treinamento ou resultados de junho. Os resultados Stage 11/12 anteriores usam
outra população e permanecem históricos. As entradas antigas do handoff e os
relatórios Stage 12 descrevem o protocolo anterior; o roster vigente é o da
emenda mensal. A seção inicial de protocolo declarava erroneamente que os
ensembles não estavam implementados; corrigida. O roadmap dizia que Linux
estava inacessível; corrigido. Disponibilidade histórica de B0, vintage de
dados e elegibilidade de janeiro continuam não verificadas.

## Snapshot e janelas

Arquivo `data/processed/win_2026_single_contract_sequence_jan_may_v1.csv`:
SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`,
igual a `reports/win_single_contract_v1/sequence_snapshot_manifest.json`.
Conferidos 51.058 registros, 21 features `x_`, alvos binários `y_5m`,
`y_10m`, `y_15m` e respectivamente 50.989, 50.866 e 50.763 não nulos.
Janelas 60/48 com os três alvos: 44.925 âncoras, 9.826 / 7.858 / 10.091 /
9.029 / 8.121 de janeiro a maio. O CSV vai de 02/01 a 29/05; cada data local
de decisão e disponibilidade coincide com a sessão. Roster de janeiro a maio
conferido contra WING26, WINJ26, WINJ26, WINM26, WINM26. Nenhum dado de junho
está no CSV. Hash não prova a proveniência original nem disponibilidade real.

O script `scripts/audit_monthly_rerun.py` verifica todas as janelas obtidas
com o mesmo construtor dos runners: cada candle pertence ao mesmo contrato e
sessão e não sucede a âncora. Verifica separação temporal e disponibilidade
nos folds externos e internos quando PyTorch está instalado. Ele lê somente o
CSV e o manifesto; não altera dados. Execute com `PYTHONPATH=src` na raiz e
dependências instaladas. Os testes sintéticos cobrem fronteiras de purga,
inclusive igualdade com o instante de validação.

| Fold | Treino até | Avaliação | Âncoras avaliação | Fim fit interno / início validação interna |
|---|---|---|---:|---|
| 01 | 30/01 | 02–27/02 | 7.858 | 23/01 / 26/01 |
| 02 | 27/02 | 02–31/03 | 10.091 | 12/02 / 13/02 |
| 03 | 31/03 | 01–30/04 | 9.029 | 13/03 / 16/03 |
| 04 | 30/04 | 04–29/05 | 8.121 | 07/04 / 08/04 |

Treinos começam em 02/01. Folds 01–03 são OOF e 04 é validação externa.
Nenhuma linha já conjuntamente rotulada foi removida pela purga externa nestas
fronteiras; a regra usa disponibilidade estritamente anterior à primeira decisão
seguinte. O split interno também purga e preserva sessões inteiras. Esses
resultados são condicionais à hipótese simulada de liberação às 18:02 após a
sessão: o horário histórico de confirmação não foi observado. A auditoria não
valida causalidade ou proveniência efetiva dos rótulos.

## Linux e validação

Host `ginfolab-maquinario`: RTX 5060 Ti 16.311 MiB, driver 595.99.02,
PyTorch 2.11.0+cu128, CUDA disponível e multiplicação 256×256 bem-sucedida.
NumPy 2.5.5, pandas 2.3.3, PyArrow 23.0.1, scikit-learn 1.9.1, XGBoost 3.4.1;
`pip check` sem conflitos; pytest 9.2.0 e Ruff 0.17.6. Extração isolada do
commit em `/tmp/ensemble-monthly-audit-3HEopt1p`, com CSV copiado e hash
conferido novamente: `PYTHONPATH=src .../python -m pytest -q -p no:cacheprovider`
resultou em 76 passed, 2 skipped e 20 avisos de depreciação; `ruff check src
tests` passou. O script de auditoria também passou ali. A cópia principal do
Linux contém alterações e arquivos não rastreados preexistentes e não foi
alterada; o worktree Stage 12.1 também contém arquivos não rastreados.
O diretório temporário contém uma cópia do snapshot e pode ser removido apenas
conforme política de retenção do responsável. A extração não é um checkout Git
e não deve ser usada para gerar manifestos finais com commit de código.

## Comandos preparados, ainda não executados

Antes de executar, criar no Linux um checkout Git isolado do commit auditado e
disponibilizar ali `scripts/audit_monthly_rerun.py` desta branch e o CSV
validado. Não usar a cópia principal suja nem a extração `/tmp` sem `.git`.
Confirme o commit registrado nos manifestos e preserve a referência a esta
branch de documentação. Use a cópia validada em `/tmp` apenas como origem para
copiar o CSV, sem mover o original. O exemplo usa shell Bash, um checkout
indicado por `AUDIT_REPO` e a venv existente; ele para em qualquer erro e cria
uma pasta nova por execução. Revalidar o hash em cada execução é obrigatório.

```bash
set -euo pipefail
cd "$AUDIT_REPO"
test "$(git rev-parse HEAD)" = ad82d6d5409f1f011db8fc8c13f268ceb20476fe
test -z "$(git status --porcelain -- src tests)"
PY=/home/ginfolab/EnsembleLearning/.venv/bin/python
CSV=data/processed/win_2026_single_contract_sequence_jan_may_v1.csv
printf '%s  %s\n' f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff "$CSV" | sha256sum -c -
export PYTHONPATH="$PWD/src"
"$PY" scripts/audit_monthly_rerun.py
RUN_ROOT="results/win-monthly-v1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$RUN_ROOT"

# Baseline efetivamente comparável ao protocolo anterior: LR, seed 42.
"$PY" -c 'from ensemble_learning.cli import walk_forward_main; walk_forward_main()' \
  --csv "$CSV" --model logreg --seed 42 --results "$RUN_ROOT" --experiment-id LR_42

# 4 arquiteturas × 2 estratégias × 2 seeds; IDs únicos gerados pelo runner.
for seed in 42 43; do
  "$PY" -c 'from ensemble_learning.cli import neural_walk_forward_main; neural_walk_forward_main()' \
    --csv "$CSV" --architecture all --strategy all --seed "$seed" \
    --device cuda --precision fp32 --num-workers 0 --epochs 5 --patience 2 \
    --batch-size 256 --hidden-size 32 --learning-rate 0.001 --weight-decay 0.0001 \
    --results "$RUN_ROOT"
done
```

Os parâmetros explícitos reproduzem o orçamento pós-refit anterior; refit após
early stopping é o padrão. Compile e TF32 permanecem desligados. A CLI suporta
random forest, hist gradient boosting e XGBoost, mas sua inclusão não constitui
reexecução demonstrada dos baselines históricos; definir orçamento e comparações
antes de executá-los. Checar manifests, hash, seeds, dispositivo, limites de
purga, igualdade exata de chaves e `y_true`, e cobertura antes de comparar.
O script de comandos acima foi preparado por inspeção da CLI e não foi rodado.
Reexecutar ensembles e qualquer expansão somente após revisar esta auditoria.
