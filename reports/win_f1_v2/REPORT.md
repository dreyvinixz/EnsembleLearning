# Task B — snapshot F1, validação inicial

Gerado no commit `11d17758c2bc3eb9fc1d0f09bc6bcbbd5d833695` usando
exclusivamente o F0 e o Parquet de mercado já extraído até maio, cujos hashes
constam em [manifest.json](manifest.json). O CSV F1 permanece fora do Git;
o caminho local é `data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv`,
SHA-256 `ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294`.
O arquivo preliminar F1 v1 e seu relatório foram preservados; ambos os CSVs
têm o mesmo hash, apesar da correção defensiva de ADX aplicada antes de v2.

## Igualdade e cobertura

Na geração, um join um-para-um verificou todas as chaves e todas as colunas
originais F0; o construtor causal confirmou igualdade das âncoras, rótulos e
índices das janelas entre as listas F0 e F1. Após serialização, a releitura
comparou exatamente todas as colunas F0, inclusive as 21 features e os rótulos.
São 51.058 linhas, 44.925 âncoras conjuntas e 105.297 chaves de avaliação
de fevereiro a maio nos três horizontes. A distribuição mensal está no manifesto.

Os valores ausentes por feature estão no manifesto; treino e avaliação de cada
fold estão em [fold_coverage.csv](fold_coverage.csv), contados em linhas de
contexto, sem filtrar âncoras. Nenhuma das 51 features estava inteiramente
ausente no contexto de treinamento de qualquer fold. Ausência parcial permanece
explícita, inclusive durante o warm-up; isso não demonstra que uma futura
estratégia de imputação seja adequada.

## Verificação e limites

No Windows, a suíte registrou 69 testes aprovados e cinco ignorados, com 58
avisos; a primeira tentativa falhou na criação de temporários do sistema e foi
repetida com `--basetemp` novo no projeto. Ruff passou em `src`, `tests` e no
gerador novo. Os testes específicos incluem fórmulas, truncamento, perturbação
futura, isolamento, valores indefinidos, rejeição de junho e preservação F0.
Os testes não substituem revisão independente de todas as fórmulas.

As janelas dos indicadores contam candles observados, enquanto o gate de
sequência usa 60 minutos de relógio. A especificação e o dicionário estão em
`docs/feature-engineering-f1.md`. O código BovDB inspecionado documenta as
unidades operacionais, mas não prova a árvore usada na execução histórica.
A liberação B0 às 18:02 continua simulada e não observada historicamente; este
trabalho não elimina esse gate. Não se acessaram bancos de origem ou junho,
nem se executou treinamento ou seleção de features. O CI remoto do commit
`3818f3b` passou nos jobs pytest/Ruff e neural (GitHub Actions run
`46462009939`); o commit posterior apenas registra este resultado.
