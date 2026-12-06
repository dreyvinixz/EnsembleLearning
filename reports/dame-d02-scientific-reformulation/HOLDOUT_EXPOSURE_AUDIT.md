# Exposição documental de maio e junho de 2026

Escopo restrito ao histórico Git até a D01, documentação narrativa e metadados
de manifesto. A D02 não abriu arquivos de previsões, tabelas ou figuras de
métricas reservadas e não recalculou resultados. As referências a desempenho
neste inventário registram a existência de avaliação, sem divulgar valores.

| Período e trilha | Dados e previsões no histórico | Métricas já observadas | Influência em decisões |
|---|---|---|---|
| Maio · Stage 11/12, matriz legada | Documentação da matriz pós-refit registra exportação do fold04. Voting, stacking e bagging geraram previsões de maio. | Relatórios registram comparações, figuras e ICs de desenvolvimento para maio. | O ajuste de stacking usou apenas OOF anterior, e as escolhas declaradas nos runners excluíram maio. A documentação usa maio para diagnóstico e interpretação. Não há evidência suficiente para reconstruir todas as decisões humanas ou atribuir um hiperparâmetro à observação. |
| Maio · WIN mensal F0 e correção neural | O snapshot JAN–MAI inclui maio como validação. As previsões de maio foram reaplicadas a checkpoints existentes na auditoria da normalização. A01/A02 preservaram a população mensal. O manifesto A04 registra geração de `may_validation`, com previsões e rótulos materializados. | A consolidação do F0 corrigido descreve comparações, efeitos da correção e contrastes separados de maio. | A correção documentada deriva da discrepância de pré-processamento após refit. As métricas de maio foram usadas para caracterizar o efeito e sustentar o registro exploratório. Isso demonstra exposição na trajetória de desenvolvimento, sem provar que a correção ou o pool foi escolhido com base nelas. |
| Maio · B01–D01 | Os protocolos OOF dessas etapas usam fevereiro–abril e os manifestos registram que não carregaram maio na avaliação DAME. | Resultados DAME aqui avaliados são de desenvolvimento OOF. | O isolamento em B01–D01 não apaga a exposição do projeto na Stage 12 e na matriz mensal. Maio permanece reservado operacionalmente, com estatuto científico de validação de desenvolvimento previamente vista. |
| Junho · população e cobertura | Regra de seleção mensal, roster, figuras de cobertura e ranking retrospectivo de volume do mês inteiro documentam exposição a informações de mercado de junho. O ranking retrospectivo é separado da regra de seleção com dados anteriores. O snapshot de modelagem mensal termina em maio. A cobertura não é uma previsão nem um alvo. | Nenhum registro encontrado de previsão, métrica supervisionada ou uso de rótulos de junho no histórico auditado. | A informação de cobertura já apareceu no desenho e na documentação do universo de contratos. A avaliação supervisionada permanece bloqueada. A evidência é documental e cobre apenas o histórico inspecionado. |

Trilha no histórico: `139f61c` (refit e intervalos), `3c184fc` (ensembles),
`73c83db` (figuras Stage 12), `2517ca0` (protocolo e snapshot mensal),
`4c3b84a` (normalização), `fb9a54c` (consolidação F0), `1b5b0d7`
(tensor A04), `a2c7e50` (C02), `6689d76` (C03), `721b04f` (D01).
[Protocolo geral](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/protocol.md) ·
[Histórico Stage 12](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/AI_HANDOFF.md) ·
[Correção da normalização](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/neural-normalization-correction.md) ·
[Cobertura e seleção mensal](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/relatorio-protocolo-win-mensal-v1.md) ·
[Ranking retrospectivo documentado](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/docs/protocolo-mini-indice.md) ·
[Metadados A04](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/reports/dame-a04-predictive-tensor/manifest.json) ·
[Metadados D01](https://github.com/dreyvinixz/EnsembleLearning/blob/721b04f69b44b47165277de35e491df37d7047e4/reports/dame-d01-aggregation-limits/manifest.json)

## Tratamento futuro

Maio serve como documentação de desenvolvimento, fora do conjunto
confirmatório. Junho permanece reservado e bloqueado, inclusive quando a
documentação não aponta avaliação supervisionada anterior. Para confirmar
generalização, usar um recorte diferente sob custódia independente e
critérios aprovados antes da abertura, com preferência por coleta
prospectiva e logs de disponibilização. Registros históricos públicos
podem permitir uma avaliação com análise cega se o custodiante verificar
linhagem e exposição e mantiver resultados selados. Essas condições não
foram estabelecidas nesta etapa.
[Períodos e populações propostos](EXTERNAL_BENCHMARKS.md) ·
[Condições de abertura](CONFIRMATORY_PROTOCOL_DRAFT.md)
