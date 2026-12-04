# C01 · Votação e agregação estática

A comparação avaliou 21 métodos nas mesmas 19.120 âncoras OOF por horizonte. Os pesos dos oito especialistas foram ajustados só no histórico anterior a março e abril. Os seis ajustes convergiram, com erro máximo de soma dos pesos de 4,44 × 10⁻¹⁶. A votação suave reproduziu exatamente a média uniforme IL/MTL.

| Método | Brier macro acumulado | MCC macro acumulado |
|---|---:|---:|
| Voto duro | 0,210450 | 0,484359 |
| Voto suave uniforme | 0,170746 | 0,492403 |
| Melhor especialista histórico | 0,165455 | 0,491116 |
| Oito pesos estáticos | 0,165459 | 0,493615 |
| DAME-L | 0,170569 | 0,492287 |
| DAME-S | 0,170561 | 0,492448 |
| CatBoost | 0,165264 | 0,498531 |
| LightGBM | 0,165179 | 0,490254 |

Os pesos estáticos reduziram o Brier em 0,005287 frente à média uniforme, mas ficaram praticamente empatados com a escolha histórica de um único especialista. CatBoost e LightGBM tiveram Brier menor. No voto duro, empates foram classificados como 0. A fração de votos positivos foi usada nas métricas de score e permaneceu separada da classe majoritária.

O oráculo retrospectivo teve Brier 0,162131 no intervalo entre os dois grupos e 0,092083 no intervalo dos oito especialistas. A diferença de 0,070047 usa o rótulo realizado de cada âncora. Ela descreve uma oportunidade em retrospecto e não permite concluir que um método prospectivo alcance esse ganho.

Maio, junho e previsões legadas ficaram fora da execução. Os especialistas não foram retreinados. A disponibilidade histórica de B0 permanece `NOT_EVALUATED`. [Relatório e reprodução](REPORT.md) · [Métricas completas](comparison.csv) · [Pesos](expert_weights.csv).
