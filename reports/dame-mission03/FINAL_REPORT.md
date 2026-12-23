# Missão 03 · Assimetria de escala temporal em IL/MTL

A investigação destinada ao ICML 2027 está delimitada a aprendizagem
independente e multitarefa, transferência entre configurações temporais,
assimetria, estrutura dos alvos e otimização. Os estudos de agregação
continuam arquivados como trabalho futuro. A hipótese curto→longo foi
motivada pelo T01 explorado, portanto esta missão não constitui teste
confirmatório pré-registrado dos resultados históricos.

| Etapa | Evidência e decisão |
| --- | --- |
| [L01](../dame-l01/LITERATURE_REVIEW.md) | AMTL, Wu et al., TAG, ForkMerge e ETAP já estabelecem precedentes para assimetria, seleção temporal e afinidade. Um estudo TMLR apresenta generalização longa→curta em sistemas dinâmicos. A matriz de novidade delimita a contribuição possível à separação de mecanismos e à replicação com protocolo controlado. |
| [T05](../dame-t05/REPORT.md) | Rótulos mais persistentes em B15 que em B5, com transição a 1 min de 0,032 vs 0,100 no fit de fold04. Brier IL OOF de 0,1590, 0,1767 e 0,1823 para B5, B10 e B15. Persistência e dificuldade em features causais não fornecem a mesma ordenação. |
| [T04](../dame-t04/REPORT.md) | 360 configurações de execução planejadas, 1.440 combinações de fold, e 24 combinações braço/fold verificadas no piloto sintético. LSTM, CNN1D e MLP reproduziram o caminho de continuação com previsões idênticas à execução ininterrupta. Campanha real depende de autorização. |
| [T06](../dame-t06/REPORT.md) | Nove cenários × 24 trajetórias pareadas. A foi +0,000748 com supervisão curta corrompida e −0,000810 com supervisão longa corrompida. Todas as médias direcionais G ficaram negativas e os intervalos descritivos de A incluíram zero. |
| [T02.5](../dame-t02-5/REPORT.md) | Os três diagnósticos de gradientes até a época 3 elevaram RMSE OOF de 0,002631 para 0,003136. Mesmo com capacidade efetiva igualada, ficou em 0,002727. Pequenas melhoras dos blocos de dificuldade ou de estrutura dependem do recorte/ajuste. |
| [E01.3](../dame-e01-3/REPORT.md) | A médio global foi +0,002116 em OOF e +0,001965 em maio. Para efeito de 0,001 em AR(1) 0,60, o poder otimista de variância conhecida é 0,331 com 59 pregões e 0,864 com 240. Aos 240, HAC ainda teve cobertura global 0,887. Gate fechado. |

## Rastreabilidade

Heads verificados de entrada: PR #22 `8167f8127f26ec10fd394935e4c6c8044f7d3429`,
PR #23 `5c3f94af8811dd8ab9d992cd84716d07b4e92f5b` e PR #24
`b2e9862ecc71959cdee7d2669a95262f02603abc`. PR #24 é a base desta pilha.
Os protocolos, manifests de T05 e T04 e as saídas de T02.4 e E01.1
foram preservados. A v3 aplica o mesmo executor local restrito,
gravação atômica, lock e evidências versionadas da v2. As firmas de
evidência de T04 incluem 18 execuções sintéticas, três tipos de
execução por arquitetura/braço (probe, final retomado e ininterrupto).

| Branch | Revisão de publicação |
| --- | --- |
| `research/dame-m03-literature` | [PR #25](https://github.com/dreyvinixz/EnsembleLearning/pull/25) · `e6cedad5e2f6debae94cd8c4008630ac8a18ab6a` |
| `research/dame-m03-task-diagnostics` | [PR #26](https://github.com/dreyvinixz/EnsembleLearning/pull/26) · `b4d1e661bf1d415668c0a87bfb8a218a62ff7312` |
| `research/dame-m03-architecture-pilot` | [PR #27](https://github.com/dreyvinixz/EnsembleLearning/pull/27) · `38246259dbe00e57c5387bdf939496a6bc0a0ccd` |
| `research/dame-m03-synthetic-inference` | T06, E01.3, validação integrada e este relatório. |

A [fila v3](../../experiments/dame-autonomous-queue-v3.json) registra as
seis etapas concluídas. Os manifests, tabelas e figuras estão nos
relatórios por etapa. As saídas individuais, dados, e checkpoints
sintéticos estão locais. A validação local teve 270 testes aprovados e um ignorado. Ruff e
git diff --check passaram. A sensibilidade com capacidade igualada
reproduziu a tabela numérica byte a byte após a limpeza do código.
Os checks remotos são vinculados aos heads dos PRs. A validação
integrada confronta os hashes das fontes, e T04 testa o treinador legado sem
a necessidade de retreinar GRU. Foram usadas CPU e uma thread por ajuste.
Wall time medido: T04 13,3 s, T06 25,0 s, T02.5 1,3 s, E01.3 7,5 s.
O planejamento real separa épocas, passos, parâmetros e MACs estimadas.

```sh
python scripts/dame_research_queue.py experiments/dame-autonomous-queue-v3.json --verify
PYTHONPATH=src:. python scripts/run_dame_t04.py --plan > /tmp/dame-t04-plan.json
```

## Decisão científica

A contribuição candidata é um estudo empírico e de mecanismos da
**dependência da direção em relação à estrutura e à confiabilidade da
tarefa**, sob comparação IL/MTL pareada. A evidência atual não sustenta
uma regra de seleção por cosseno ou uma direção temporal geral. O próximo
passo proposto para decisão do pesquisador é autorizar a matriz T04
integral, com piloto real separado e orçamento pareado, e protocolar
novos períodos independentes para estudar A global antes de decidir
por uma intervenção T03. Manter IL e MTL uniforme como controles,
mais um baseline fiel de escolha temporal/afinidade antes de atribuir
novidade a um mecanismo.

T04 real, T03 real e confirmação MTL seguem REQUIRES_HUMAN_REVIEW.
Junho e recortes externos seguem bloqueados, maio é desenvolvimento e
B0 segue NOT_EVALUATED.
