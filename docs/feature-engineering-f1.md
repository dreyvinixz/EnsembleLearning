# F1 — especificação prévia dos indicadores

Cada período conta candles **observados** da mesma sessão e contrato, não minutos
de relógio. Cada entrada inclui o candle corrente somente após seu fechamento.
Não se criam candles, nem se preenchem lacunas; o cálculo reinicia por sessão.
Warm-up e divisões indefinidas resultam em NaN, sem excluir âncoras. Indicadores
são candidatos, não evidência de desempenho ou de disponibilidade histórica B0.

O código BovDB inspecionado em `bovdb-pipeline/src/bovdb_pipeline/intraday.py`
define `amount_stock=sum(quantity)`, `business=count(trades)`,
`volume=sum(price*quantity)` e `average=volume/amount_stock`. A proveniência
da árvore executada historicamente continua não comprovada. VWAP acumulado
é `sum(volume)/sum(amount_stock)` dos candles observados, exato para os negócios
representados se aquelas definições se aplicam; não prova cobertura completa.
Zero ou ausência em um denominador gera NaN. Quantidade negativa é inválida.

Convenções: médias exponenciais usam `adjust=False`, inicialização no primeiro
valor e `min_periods` igual ao período; Wilder usa alpha=1/n com a mesma
inicialização e mínimo n observações. Médias móveis exigem janela completa;
desvio padrão populacional (ddof=0). `close/average-1` para distâncias.
RSI é `100*gain/(gain+loss)` com ganhos/perdas Wilder, primeira diferença
indisponível; denominador zero resulta NaN. MACD é EMA12−EMA26, sinal EMA9
da linha, histograma linha−sinal, cada um dividido pelo fechamento corrente.
Bollinger usa `%B=(close-(SMA20-2*std))/(4*std)` e largura `4*std/SMA20`.
TR é máximo entre high−low e distâncias ao fechamento anterior; no primeiro
candle usa high−low. ATR Wilder/close. DM positivo/negativo segue diferenças
entre máximas/mínimas; empates e movimentos negativos resultam em zero.
DI = 100*Wilder(DM)/Wilder(TR), DX = 100*abs(+DI−−DI)/(+DI+−DI), ADX
= Wilder(DX,14). Denominadores zero geram NaN.

OBV usa quantidade física `amount_stock`: fluxo assinado pelo sinal da diferença
do fechamento (primeiro candle zero); variação = soma do fluxo nos últimos 14
candles / soma da quantidade dos mesmos 14; inclinação = coeficiente linear
OLS de OBV acumulado nos últimos 14 candles, dividido pela quantidade média
da janela. Ambos exigem 14 candles. VWAP = close/VWAP acumulado−1. Estocástico
%K = 100*(close−mínima14)/(máxima14−mínima14); %D é SMA3 de %K.
CCI = (preço típico−SMA_n)/(0,015*desvio absoluto médio_n), preço típico =
(high+low+close)/3, n em 14, 20, 30. Zero no denominador é NaN em todos.

As 21 features F0 e todos os metadados/rótulos são copiados da base F0, sem
recálculo. O join é validado por contrato, sessão e fechamento do candle.
Folds e gate 60 minutos/48 candles permanecem iguais; a liberação B0 às 18:02
é simulada, não evidência da disponibilidade histórica.
