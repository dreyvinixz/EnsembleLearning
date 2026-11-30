# Correção da normalização neural — WIN mensal v1

**Data da auditoria:** 2026-11-30  
**Branch:** `research/win-monthly-baselines-v1`  
**Snapshot:** `win_2026_single_contract_sequence_jan_may_v1.csv`  
**SHA-256:** `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`

## Falha e correção

O treino refit ajustava os pesos com um normalizador ajustado no bloco completo
permitido, mas a inferência externa transformava as entradas com o normalizador
do treino interno. A inferência podia, portanto, aplicar estatísticas diferentes
das usadas no ajuste dos pesos. A falha é incompatibilidade de
pré-processamento; por si só, não prova vazamento de informação.

O modo refit agora seleciona o normalizador do bloco completo de treino para a
inferência. Sem refit, treino, validação interna e inferência usam o normalizador
interno. O OOF e a partição externa não participam do ajuste de imputação ou
escala. O hash determinístico inclui nomes ordenados das features e parâmetros
numéricos. A validação de checkpoint rejeita ordem incompatível, normalizador
ausente/divergente, valores não finitos e escalas não positivas.

## Testes e checkpoints

Testes sintéticos asseguram que os normalizadores interno e completo sejam
diferentes e verificam comportamento com e sem refit, metadados de checkpoint,
ordem de features, reprodução de probabilidades e preservação de chaves e
alvos. Um teste de geração real de features verifica invariância por truncamento
temporal e perturbação de candles futuros. Nenhum dado de junho foi utilizado.

O inventário encontrou 32 experimentos (16 mensais e 16 legados), com 256
checkpoints refit e normalizadores presentes. Os commits de origem das execuções
mensais e legadas foram verificados e usavam o caminho de inferência incompatível
nos runs com refit. A recuperação nesta etapa cobriu as 16 execuções mensais;
os runs legados foram inventariados, mas não recuperados.

## Recuperação e impacto

As 16 saídas corrigidas foram obtidas apenas por inferência de pesos existentes,
em pasta separada no Linux. Em cada execução mensal há 105.297 previsões. A
reprodução das probabilidades históricas teve erro absoluto máximo 0; chaves e
`y_true` são idênticos. Não houve retreinamento e os artefatos originais não
foram sobrescritos.

Em 96 contrastes run×horizonte×partição, ΔMCC corrigido menos original variou
de −0,007847 a +0,019430, média +0,002047. No OOF fev–abr, a média foi
+0,000089; em maio, +0,004005. Um contraste sobreviveu à correção de Holm
(LSTM Independent, seed 42, 15m, maio; ΔMCC +0,006184, IC bootstrap
[+0,002517, +0,009849], p ajustado 0,028794). Isso não estabelece melhora
geral. O bootstrap pareou sessões, usou 5.000 reamostragens e seed 42.

O inventário de saída, tabelas agregadas e figuras, com hashes, estão em
`reports/monthly-v1-corrected/` e `figures/monthly-v1-corrected/`. Pesos,
predições individuais e bancos de origem não foram adicionados ao repositório.

## Limitações

- A disponibilidade B0 às 18:02 é simulada, não observada historicamente; por
  isso `no_leakage_violation` permanece `NOT_EVALUATED`.
- Diagnósticos de checkpoint train/OOF são descritivos. Os checkpoints antigos
  não preservam estados e métricas diagnósticas de cada época; curvas internas
  treino/validação não podem ser reconstruídas sem uma rodada diagnóstica
  separada.
- Esta auditoria não produziu paired max-T corrigido nem atualizou a comparação
  legado-mensal após a correção.
- A recuperação não equivale a treinamento novo nem a validação final. Não se
  inferem PnL, causalidade econômica ou superioridade geral.

O relatório de aceitação completo está em
`reports/monthly-v1-corrected/REPORT.md`.


## Consolidação F0 corrigido — 2026-11-30

A rodada diagnóstica separada concluiu 16 execuções e produziu curvas internas por época; o max-T pareado corrigido para 21 métodos também foi calculado. Os agregados, figuras e detalhes estão em `reports/monthly-v1-corrected/REPORT.md`. A disponibilidade histórica real de B0 permanece `NOT_EVALUATED`; verificações causais e temporais são condicionais às hipóteses documentadas. A divergência legada de 174.189 versus 170.100 previsões permanece no backlog, sem substituir o histórico. O CI do commit anterior `2f7f7a8` passou; conferir o commit final após publicação.
