# Orçamento computacional e de armazenamento

## Medido na E00

Simulação de poder artificial com 72 células (seis perfis, quatro
tamanhos, três blocos) e três deslocamentos por célula. O código
reutiliza os draws para deslocamentos e emparelha os dois contrastes.
Execução em AMD Ryzen 7 5700X, com duas threads OpenBLAS, 512 réplicas
externas e 1.499 draws internos: **9,57 s de parede**, pico de
**482.264 KiB** de memória residente (cerca de 471 MiB), cerca de 44 KiB
de artefatos de saída em disco. Medição local única por `time`, sem
promessa de desempenho em outra plataforma. O comando com seed
fixa é documentado em [FEASIBILITY.md](FEASIBILITY.md).

As únicas trajetórias de especialistas realmente geradas foram
fixtures dos testes unitários. A execução E00 não rodou a matriz de
trajetórias D02. Não houve leitura de valores de ECB/UCI, refit ou
benchmark neural de dados externos.

## Estimativas para trabalho futuro autorizado

| Item | Ordem de grandeza | Premissas e implicações |
|---|---|---|
| ECB EXR bruto e point-in-time | Dados numéricos correntes pequenos, ordem de megabytes, sem orçamento verificado para revisões e metadados históricos | Três chaves diárias e ordem de milhares de datas. A API de histórico pode ampliar o total. Reservar espaço adicional para versões e logs, em armazenamento controlado e imutável. |
| UCI Electricity bruto | 249,2 MB compactado e 678,1 MB texto publicados, sem nova medição | 140.256 × 370 ≈ 51,9 milhões de células. Matriz densa float32 só de consumo ≈ 208 MB decimais; float64 ≈ 415 MB, antes de índices, metadados, cópias e parsing. [UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) |
| UCI tensor OOF aritmético | Até 4,98 GB decimais para oito experts, três horizontes, uma média de seed e todas as 51,9 milhões de posições em float32 | Duas seeds brutas ≈ 9,96 GB nesse teto. Posições elegíveis serão menos e faltam metadados, logs e cópias. Evitar materializar o painel completo em memória. Usar blocos colunares e ler somente as chaves autorizadas. |
| UCI contextos de entrada | Materializar 32 lags para um canal nesses 51,9 milhões de pontos custaria cerca de 6,64 GB em float32, antes de overhead e canais adicionais | Gerar janelas sob demanda e medir I/O e RAM numa amostra de desenvolvimento autorizada. Sem transferir dados reservados para logs, artefatos de CI ou cache compartilhado. |
| Simulação estatística a 10.000 draws | Multiplicador aproximado de 6,7 no trabalho dependente do número de draws em relação à E00 | A extrapolação aritmética de parede é ~64 s para a mesma grade, com outras premissas iguais. Dividir matrizes de bootstrap em lotes para não multiplicar o pico de RAM pelo mesmo fator. Benchmark futuro se aprovado. |
| Treino de especialistas e comparação completa | NÃO MEDIDO | Só pode ser orçado com roster, janelas, GPU/CPU e avaliação de custo de dados finalizados. Não estimar duração a partir do piloto de perda artificial. |

Se todos os 3×2×2×2×2 níveis descritos na proposta D02 para
vantagem, persistência, observabilidade, inversão e redundância
fossem cruzados, haveria 48 células. A 400 trajetórias/célula,
são até 19.200 trajetórias, antes do braço de composição. Somente
1.000 origens × 24 probabilidades em float64 por trajetória
somariam cerca de 3,69 GB decimais se materializadas de uma vez.
Essa conta descreve um teto hipotético da proposta original, sem
fixar obrigação de cruzamento nem autorizar execução. A execução
futura deve acumular estatísticas por trajetória e medir custo em
uma célula de desenvolvimento expressamente autorizada.
