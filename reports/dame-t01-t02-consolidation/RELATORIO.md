# Consolidação exploratória T01 e T02 — 21/12/2026

## Escopo e proveniência

Foram analisados apenas artefatos já existentes em `results/dame-t02-b5-gradient-20261217`: GRU com alvo B5, braços IL, B5+B10, B5+B15 e B5+B10+B15, seeds 42 e 43. O snapshot F0 declarado nos manifestos tem SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`. Os manifestos e as previsões dos oito runs passaram na comparação com os hashes dos manifestos dos pilotos. `source-sha256.json` registra também hashes dos resumos e logs de gradiente utilizados. Nenhum treinamento novo, inferência de checkpoints ou acesso ao teste de junho ocorreu nesta consolidação; os manifestos históricos também declaram junho não acessado.

A conferência refez as métricas a partir das probabilidades arquivadas e reproduziu os resumos dos pilotos, pareando exatamente instrumento, sessão, instante, escala, fold e classe verdadeira, sem interseção parcial. Há 7.858, 10.091 e 9.029 previsões nos folds de fevereiro–abril e 8.121 em maio, por braço e seed. Maio é validação de desenvolvimento separada, não holdout confirmatório independente. Sem intervalos de incerteza ou ajuste de multiplicidade, os contrastes seguintes são descritivos; candles e minibatches não são réplicas independentes.

## T01 — transferência para B5

Diferenças de MCC em relação a IL, respectivamente seeds 42 / 43:

| Braço | OOF fevereiro–abril | Maio |
|---|---:|---:|
| B5+B10 | +0,01360 / −0,01154 | +0,00026 / +0,00294 |
| B5+B15 | +0,00795 / +0,00239 | +0,00268 / +0,00445 |
| B5+B10+B15 | +0,00481 / −0,00297 | −0,00028 / +0,00724 |

A direção varia por seed em dois braços no OOF. A diferença de Brier também varia: para B5+B10 no OOF, −0,00470 e +0,00244; menor é melhor. Não há evidência suficiente para afirmar ganho geral, selecionar um vencedor confirmatório ou associar o desempenho a lucro. O arquivo `t01-metrics.csv` inclui Brier, MCC, log loss e macro-F1 por braço, seed e período.

## T02 — gradientes do encoder compartilhado

Os logs contêm 31.741 registros de pares de gradientes por minibatch, fase, fold e época. São diagnósticos de treinamento, não observações independentes nem comparação de regras adaptativas. Todos os cossenos registrados são finitos e válidos. Para B5+B10, o cosseno médio foi 0,271–0,299 e a fração negativa 4,7%–6,9% entre seeds e fases; para B5+B15, 0,187–0,205 e 10,6%–11,3%. No braço triplo, B5/B10 teve média 0,282–0,313, B5/B15 0,197–0,209 e B10/B15 0,394–0,438. Agrupamentos agregados ponderam cada registro de minibatch igualmente; diferenças de duração entre folds/épocas afetam o resumo. A média positiva e ocorrências negativas indicam alinhamento e conflito locais, sem estabelecer causa do desempenho nem justificar pesos adaptativos. Normas medianas, contagens e estratos por fold/época estão nos CSVs T02.

## Disponibilidade e limitações

A política `prior_session` aplicada para novos experimentos neurais orientados a alvo exige data de sessão anterior à data local do corte e fim informacional estritamente anterior ao corte. Supõe finalização da fonte e cálculo B0 antes da sessão seguinte: é hipótese, não publicação historicamente observada. O piloto congelado continua usando `snapshot`, preservando sua reprodução; resultados históricos não foram reclassificados. O status de disponibilidade histórica permanece `NOT_EVALUATED`.

Dados de atributos usam candles completos com início antes de 18h00. Contudo, a auditoria do gerador histórico relata que B0 podia usar também o candle iniciado às 18h00, completo apenas depois de 18h01, e identificou 176 desses candles nas sessões selecionadas. Assim, remover a dependência da liberação simulada às 18h02 **não prova que os rótulos históricos foram construídos exclusivamente com dados disponíveis às 18h00**. Garantir esse limite para os rótulos exigiria uma nova construção e avaliação, incompatível com preservar os rótulos e resultados aqui. A disponibilidade real, revisões da fonte e conclusão do processamento continuam sem comprovação.

## Reprodução e verificações

Na raiz do repositório, com as dependências existentes: `PYTHONPATH=src python scripts/consolidate_dame_t01_t02.py`. O script lê os artefatos arquivados e escreve somente os arquivos derivados nesta pasta. `git apply --check` passou antes da aplicação do patch; três testes sintéticos específicos da política passaram, sem treinamento. `git diff --check` deve ser executado após quaisquer edições. Os resultados são exploratórios, não confirmam novidade DAME e não avaliam PnL.
