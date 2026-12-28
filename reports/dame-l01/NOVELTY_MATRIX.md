# Matriz de novidade e experimentos discriminantes

| Reivindicação em análise | Precedente que a limita | Experimento necessário |
| --- | --- | --- |
| MTL tem ganhos direcionais que dependem das tarefas | AMTL, Deep-AMTFL, Standley, ForkMerge | Comparar as duas direções pareadas mantendo alvo, IL, amostras, inicialização e orçamento. |
| Auxiliares de escalas próximas ajudam previsões | Wu 2021, TimeMixer, AISTATS 2025 | Roster integral B5/B10/B15, tarefa de destino explícita, rótulo B0 com semântica identificada e novos períodos. |
| Curto→longo melhora mais | TMLR 2025 reporta a direção inversa em outro problema. Evolutionary Forecasting reporta benefícios do curto em outro procedimento. | Congelar os três contrastes, replicar em LSTM/CNN1D/MLP e novos períodos, e incluir inversões sintéticas. |
| Dificuldade/ruído explicam a direção | AMTL e Deep-AMTFL | Alterar dificuldade ou corrupção de supervisão sem alterar as escalas. Testar efeitos interativos e ambiente replicado. |
| Geometria de gradientes prevê ganhos | Fifty, ForkMerge, ETAP | Parear dados e histórico, comparar baseline de mudança de perda versus baixo número de atributos, segurar seeds e tempo. |
| Diagnóstico novo de validade geral | OOF e maio são desenvolvimento. A semântica/geração B0 é específica. | Delimitar escopo, validar em dados independentes e em um segundo domínio autorizado, com custo computacional contabilizado. |

Nenhuma proposta de algoritmo novo é registrada. Distinções potencialmente
publicáveis dependem dessas evidências, não do simples uso de MTL em B0.
