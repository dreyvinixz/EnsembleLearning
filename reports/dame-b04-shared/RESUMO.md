# B04 · DAME-S com compartilhamento parcial

A comparação reutilizou os splits e as previsões da B03, com 19.120 âncoras OOF por horizonte em março e abril. O DAME-S estruturado reduziu o MSE do delta em **0,0000138** frente ao DAME-L, mas ficou atrás do estimador constante. O modelo totalmente compartilhado obteve MSE menor que as duas variantes parcialmente compartilhadas, com Brier final pior que o DAME-L.

| Métrica macro acumulada | DAME-L | DAME-S estruturado | Delta constante |
|---|---:|---:|---:|
| MSE do delta | 0,000748 | 0,000734 | 0,000722 |
| R² do delta | −0,0371 | −0,0187 | 0,0000 |
| Brier | 0,170569 | 0,170561 | 0,170574 |
| MCC | 0,492287 | 0,492448 | 0,492810 |
| Pesos cortados nos limites | 61,00% | 44,43% | Ver tabela completa |

O ganho acumulado de Brier sobre o DAME-L foi de apenas **0,000008**. O DAME-S estruturado piorou em março e melhorou em abril. Sua vantagem estimada ficou fora do intervalo possível em 17,85% das âncoras, contra 20,23% no DAME-L. O limite da grade foi selecionado para as duas penalidades na variante estruturada. As diferenças são descritivas e os controles ainda não estabelecem equivalência de capacidade ou regularização.

Maio, junho e as previsões legadas ficaram fora da execução. Os especialistas não foram retreinados, e a disponibilidade histórica de B0 permanece `NOT_EVALUATED`. [Relatório e reprodução](REPORT.md) · [Métricas completas](comparison.csv) · [Diagnóstico dos pesos](weight_diagnostics.csv).
