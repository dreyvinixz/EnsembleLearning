# B03 · DAME-L e vantagem condicional

O DAME-L foi avaliado em 19.120 âncoras OOF por horizonte, com treino em fevereiro para prever março e em fevereiro–março para prever abril. Os parâmetros foram selecionados em blocos internos de pregões completos, usando somente o histórico disponível em cada fold.

| Medida macro | Março | Abril | Março–abril |
|---|---:|---:|---:|
| Brier DAME-L | 0,166751 | 0,174836 | 0,170569 |
| Brier uniforme | 0,166945 | 0,174993 | 0,170746 |
| Brier delta constante | 0,166836 | 0,174752 | 0,170574 |
| MCC DAME-L | 0,504130 | 0,479731 | 0,492287 |
| R² do delta vs. constante | −0,0461 | −0,0301 | −0,0371 |

A redução de Brier frente à média uniforme foi pequena, e a diferença acumulada para o estimador de delta constante foi de apenas 0,000005. O R² ficou negativo nos seis pares mês–horizonte. Em abril, a perda de Brier piorou no horizonte de 10 minutos, e os dois baselines de boosting arquivados mantiveram Brier acumulado menor. Os pesos chegaram aos limites com frequência em alguns horizontes. Esses resultados são exploratórios e ainda não isolam efeitos de capacidade ou regularização.

Maio, junho e as previsões legadas ficaram fora da avaliação. A disponibilidade histórica de B0 permanece `NOT_EVALUATED`. [Relatório e reprodução](REPORT.md) · [Comparações](comparison.csv) · [Configurações e scores internos](hyperparameter_selection.csv).
