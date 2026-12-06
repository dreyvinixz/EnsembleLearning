# C02 · Resumo executivo

Em março e abril de 2026, o **stacking temporal** obteve MCC macro de
**0,49356**, praticamente igual ao da agregação estática C01 (**0,49361**).
O **block bagging** ficou em **0,49320**. A média de 100 réplicas por ajuste
não mostrou ganho consistente sobre um único stacking. Os intervalos
pareados de MCC para essa diferença incluíram zero nos três horizontes.

O **CatBoost** teve o maior MCC observado em 5, 10 e 15 minutos e no macro
(**0,49853**). O melhor Brier macro observado foi do **GRU MTL** (**0,16509**).
Stacking e bagging tiveram Brier de **0,16748** e **0,16749**, respectivamente,
ante **0,16546** da C01. O ECE também favoreceu a C01 em cada horizonte.
Os novos agregadores superaram DAME-L e DAME-S em Brier observado nos três
horizontes, com diferenças de MCC de direção mista e intervalos simultâneos
incluindo zero perante ambos.

A comparação usou **19.120 âncoras por horizonte**, sendo 10.091 em março e
9.029 em abril, em 42 pregões. Os oito especialistas e as comparações anteriores
foram reutilizados. A avaliação é exploratória. A disponibilidade histórica de
B0 permanece `NOT_EVALUATED`. Maio continua reservado para validação externa
e junho continua bloqueado.

O [relatório técnico](REPORT.md) descreve a seleção temporal, os resultados
negativos, a estabilidade e a reprodução.
