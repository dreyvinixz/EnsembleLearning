# Multiscale Financial Trend Labeling and Disagreement-Aware Ensemble Learning

Repositório de pesquisa para investigar como a qualidade e a discordância dos rótulos de tendência em 5, 10 e 15 minutos se relacionam com a generalização de modelos independentes, multitarefa e ensembles. O título e o nome DAME são provisórios.

**Estado:** pesquisa em desenvolvimento, com protocolo WIN mensal de um contrato por mês e execuções exploratórias no servidor Linux. A matriz mensal de cinco baselines clássicos e 16 redes foi recuperada após correção do normalizador de inferência; ver o [relatório de auditoria](reports/monthly-v1-corrected/REPORT.md). A Fase 11 permanece parcial: a disponibilidade histórica de B0 não foi comprovada e o gate global de leakage está `NOT_EVALUATED`. Maio é validação de desenvolvimento; junho segue reservado e não foi acessado.

## Navegação

- [Plano e etapas](docs/roadmap.md): sequência, critérios de passagem e pendências.
- [Protocolo experimental](docs/protocol.md): hipóteses, comparação, avaliação temporal, métricas e inferência.
- [Pré-validação dos modelos](docs/model-pre-validation.md): evidências aceitas, gates abertos e próximos passos.
- [Correção da normalização neural](docs/neural-normalization-correction.md): falha, recuperação e impacto quantitativo.
- [Dados e rótulos](docs/data-contract.md): proveniência, disponibilidade temporal e referência independente.
- [Métodos](docs/methods.md): controles, ensembles, DAME e ablações.
- [Matriz de experimentos](experiments/experiment-matrix.csv): escopo proposto e status.
- [Artigo](paper/README.md): organização do manuscrito e evidências necessárias.
- [Dados locais](data/README.md) e [resultados](results/README.md): regras de armazenamento.

## Ordem de trabalho

1. Inventariar dados e pesquisas existentes sem copiar ou alterar as fontes; registrar versões e permissões.
2. Verificar definição e disponibilidade temporal dos rótulos e atributos; consolidar a auditoria.
3. Congelar referência, partições, métricas e desenho de avaliação; reproduzir baselines existentes.
4. Investigar discordância e transferência entre tarefas; desenvolver o DAME somente se as evidências justificarem.
5. Executar comparações, ablações e análise estatística; preservar o teste final até o protocolo estar congelado.

## Começar com o primeiro baseline
```bash
python -m pip install -e ".[dev]"
pytest -q
ensemble-b0 --csv data/approved_snapshot.csv --validation-sessions 20 --test-sessions 20 --output results/baseline_v1.json
```

O comando só pode ser executado com um **CSV aprovado no contrato**, contendo timestamps informacionais e rótulos binários explicitamente definidos. Nenhum CSV real foi incluído. O teste final é reservado por padrão; a implementação não substitui o congelamento formal do protocolo.

Veja [guia de execução e esquema do CSV](docs/implementation.md). As arquiteturas GRU independente e MTL estão em código, mas ainda não possuem loop de treino.


## Consolidação F0 corrigido — 2026-11-30

A rodada diagnóstica separada concluiu 16 execuções e produziu curvas internas por época; o max-T pareado corrigido para 21 métodos também foi calculado. Os agregados, figuras e detalhes estão em `reports/monthly-v1-corrected/REPORT.md`. A disponibilidade histórica real de B0 permanece `NOT_EVALUATED`; verificações causais e temporais são condicionais às hipóteses documentadas. A divergência legada de 174.189 versus 170.100 previsões permanece no backlog, sem substituir o histórico. O CI do commit anterior `2f7f7a8` passou; conferir o commit final após publicação.
