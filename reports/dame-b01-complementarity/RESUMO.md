# B01 · Complementaridade preditiva entre IL e MTL

A análise usou somente fevereiro–abril OOF da A04, com 26.978 âncoras por horizonte em 59 pregões. Os grupos IL e MTL discordaram em 4,97%, 6,37% e 5,24% das classificações de 5, 10 e 15 minutos. A correlação dos resíduos ficou entre 0,99478 e 0,99664, indicando erros em grande parte compartilhados.

| Horizonte | Δ médio por observação | Δ médio com peso igual por pregão | Pregões favoráveis a IL / MTL |
|---|---:|---:|---:|
| 5 min | +0,002555 | +0,002552 | 42 / 17 |
| 10 min | −0,000699 | −0,000661 | 27 / 32 |
| 15 min | +0,000056 | +0,000020 | 30 / 29 |

Δ positivo indica menor perda de Brier para IL. Em 10 min, IL teve menor perda em 52,51% das âncoras, mas a vantagem média favoreceu MTL. Em 15 min, a pequena vantagem agregada mudou de sinal entre seeds. Seis das 12 combinações arquitetura × horizonte também mudaram de sinal entre seeds. As duas seeds foram comparadas nas mesmas âncoras.

Com peso por observação, o oráculo por pregão reduziu Brier em 0,000256, 0,001461 e 0,001672 frente à melhor estratégia fixa retrospectiva. Frente à média uniforme, as reduções foram 0,001183, 0,001334 e 0,001387. O oráculo por âncora usou o rótulo de cada observação e obteve reduções maiores. Esses diagnósticos descrevem o espaço para ganho em retrospecto, sem estabelecer que um gate consiga aprender essa vantagem prospectivamente. A comparação tampouco identifica transferência negativa causal.

A identidade algébrica teve erro máximo de 1,11 × 10⁻¹⁶. A disponibilidade histórica de B0 permanece `NOT_EVALUATED`. Maio, junho e as previsões legadas ficaram fora da análise. [Relatório completo](REPORT.md) · [Métricas](metrics.json) · [Comparação dos oráculos](oracle_comparison.csv)
