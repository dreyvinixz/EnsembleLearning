# A01 — Execução local e fila v2

A fila v1 foi preservada, incluindo a ausência de horários de T02 antes
da instrumentação dos estados. Os eventos de v2 registram a hora real da
ação atual. As tarefas cujos artefatos já existiam na inicialização usam
validação/importação de evidência, sem contar uma tentativa artificial.

O CLI existente agora valida o roster e dependências da missão v2. A
transição para COMPLETED revalida o manifesto, seu arquivo obrigatório e
os hashes dos artefatos. Uma expansão não pode abrir T03 real ou D02.
A execução local usa uma lista fixa de comandos no código, limites por
tarefa e logs por tentativa. O lock protege a transação inteira, inclusive
durante o subprocesso. As escritas usam substituição atômica e fsync.
A retomada de processo interrompido requer a liberação do lock e registra
o diagnóstico. Até duas novas tentativas são admitidas para interrupções
ou timeout, sem repetir automaticamente uma falha determinística.
Nenhum serviço ou agendador privilegiado foi instalado.

```sh
Q=experiments/dame-autonomous-queue-v2.json
python scripts/dame_research_queue.py "$Q" --verify
python scripts/dame_research_queue.py "$Q" --run E01.1
```

Os estágios de desenvolvimento/calibração de E01.1 precedem a execução
do manifesto congelado de avaliação final. Use a reprodução no relatório
para gerar esses pré-requisitos em um novo diretório. A fila aponta para
os caminhos reais da missão e não é uma configuração genérica. COMPLETE
da execução E01.1 significa que as simulações e a análise terminaram.
A decisão de cobertura está em gate.csv, e a revisão humana continua
separada. O lock não protege contra edição externa direta do JSON e
`--verify` precisa da árvore local de evidências.

A integração direcionada que precedeu a execução verificou 9 testes, incluindo
hash de evidência alterada, gate protegido, cortes cronológicos, pré-processamento
só no treino e variância sintética com rho zero. A fila registrou as importações
de A00, A01 e T02.4 e a execução por subprocesso dos experimentos sintéticos.
