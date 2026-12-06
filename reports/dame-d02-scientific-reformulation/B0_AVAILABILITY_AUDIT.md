# Auditoria documental da disponibilidade histórica de B0

**Estado preservado: NOT_EVALUATED.** A D02 consultou documentação, manifestos
e código versionado. A reprodução mencionada abaixo é evidência histórica da
auditoria de 23 de novembro, sem nova leitura de bancos, previsões, rótulos ou
períodos reservados nesta etapa.

| Questão | O que é documentado | O que continua sem evidência |
|---|---|---|
| Algoritmo histórico | O fluxo BovDB auditado executa `build_b4_experimental.py` e `generate_chart_b3_regime.py`, por ativo e sessão, com resampling 5/10/15m, sequências para pivôs, refinamento com fechamentos de um minuto e possível revisão do extremo com barra macro posterior. O rótulo vai até o próximo pivô. Depois do último, permanece nulo. | Identidade exata do executável e das dependências em toda execução histórica, inclusive fora do B4 auditado. |
| Versão e linhagem | B4 local registra `B4-v1`, geração em 26/10/2026 às 13:33:15,994 UTC, origem com hash registrado, e commit BovDB `7c224cd807041ba0384b908a97a2696bae754254`. O horário registrado de geração antecede o horário do commit em cerca de 17 minutos. A auditoria encontrou os dois blobs pertinentes idênticos ao checkout comparado e reproduziu as classes e fronteiras em 105.495 linhas por escala do recorte auditado. | A consistência das saídas e dos blobs restringe a hipótese de divergência do algoritmo. Faltam o identificador da árvore efetivamente executada, ambiente, logs por job e os vintages que existiam em cada decisão. |
| Intervalo informacional | O gerador lê a sessão de 09h00 a 18h00, inclusive, em São Paulo. O candle com abertura às 18h00 só pode fechar às 18h01. A identificação de pivô usa a sequência completa e pode usar informação posterior à âncora. A sessão completa até a finalização da fonte é o limite conservador documentado. | O intervalo mínimo por linha, a completude histórica da fonte e o instante de confirmação inicial. Horizonte e `segment_end_time` descrevem escala e fronteira do rótulo. |
| Geração, publicação e revisões | Há timestamp global de geração do artefato retrospectivo e evidência de igualdade no replay. O código do snapshot atribui 18h02 locais por hipótese operacional. | Logs por sessão de chegada, watermark/finalização, conclusão e publicação, histórico de revisões, versão acessível em cada corte e correções retroativas da fonte ou dos rótulos. |
| Disponibilidade no corte | As verificações B05/D01 compararam fronteiras e rejeitaram treino que alcance o próximo bloco segundo a liberação simulada. A D01 confirma paridade das agendas herdadas em dois folds. | Nenhuma evidência observada por sessão permite reclassificar o gate agregado de ausência de vazamento histórico. |

Fontes versionadas no commit-base.
[Auditoria do gerador](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/auditoria-gerador-b0.md) ·
[Disponibilidade temporal](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/disponibilidade-rotulos.md) ·
[Contrato de dados](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/data-contract.md) ·
[Snapshot com hipótese de liberação](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/scripts/prepare_b0_baseline_snapshot.py) ·
[Auditoria B05](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/reports/dame-b05-verification/REPORT.md) · [Consolidação D01](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/reports/dame-d01-aggregation-limits/REPORT.md)

## Implicações para o artigo e elegibilidade futura

O artigo pode afirmar que os cortes da simulação foram auditados sob uma
hipótese pós-sessão e que a lógica documentada reproduziu o artefato auditado.
O alvo é uma classe retrospectiva de regime em três escalas. A avaliação
atual sustenta comparações OOF condicionadas à reconstrução e à hipótese
de disponibilidade. A disponibilidade efetiva em tempo real, a ausência
histórica de vazamento por revisões e o valor econômico permanecem em aberto.

Uma eventual auditoria autorizada deve obter snapshots point-in-time
imutáveis e registros sincronizados por ativo, sessão e versão: hora do
evento, chegada e revisão dos candles, watermark, código e hash de entrada,
início/fim do job, publicação e revisões dos rótulos. Vincular cada ajuste a
versões realmente acessíveis no seu cutoff. Usar elegibilidade estrita
`released_at < cutoff` e expurgar intervalos sobrepostos. Se a linhagem
continuar incompleta, manter B0 fora da família confirmatória e usar alvos
externos com disponibilização observável. Nenhum desses passos foi executado
na D02. [Protocolo confirmatório proposto](CONFIRMATORY_PROTOCOL_DRAFT.md)
