# F1 — especificação prévia dos indicadores

Cada período conta candles **observados** da mesma sessão e contrato, não minutos
de relógio. Cada entrada inclui o candle corrente somente após seu fechamento.
Não se criam candles, nem se preenchem lacunas; o cálculo reinicia por sessão.
Warm-up e divisões indefinidas resultam em NaN, sem excluir âncoras. Indicadores
são candidatos, não evidência de desempenho ou de disponibilidade histórica B0.
Entradas de mercado não finitas ou negativas são rejeitadas; lacunas de candles
permanecem ausentes e não são tratadas como linhas com valores nulos.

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

## Dicionário das 51 colunas

As 21 colunas F0 mantêm as fórmulas originais de
`scripts/prepare_b0_baseline_snapshot.py`: `x_return_1bar` e
`x_return_{5,15,30,60}bars` são retornos relativos entre fechamentos;
`x_range_fraction` é (high−low)/close; `x_body_fraction` é
(close−open)/open; `x_close_location` é (close−low)/(high−low);
`x_log_volume`, `x_log_business` e `x_log_amount` são log1p dos campos
correspondentes limitados inferiormente a zero; `x_average_close_gap` é
average/close−1; `x_return_volatility_{5,15,30,60}bars` é desvio amostral
dos retornos de um candle nas janelas indicadas; `x_close_vs_sma_{5,15,30,60}bars`
é close/SMA−1; `x_log_volume_zscore_30bars` é o z-score da janela de 30.
Os mínimos parciais originais estão no gerador F0 e não foram alterados.

As 30 novas colunas, na ordem efetiva, são `x_ema_distance_5`,
`x_wma_distance_5`, `x_ema_distance_15`, `x_wma_distance_15`,
`x_ema_distance_30`, `x_wma_distance_30`, `x_ema_distance_60`,
`x_wma_distance_60`, `x_rsi_7`, `x_rsi_14`, `x_rsi_21`,
`x_macd_line`, `x_macd_signal`, `x_macd_histogram`,
`x_bollinger_percent_b`, `x_bollinger_width`, `x_atr_relative_7`,
`x_atr_relative_14`, `x_atr_relative_21`, `x_adx_14`, `x_plus_di_14`,
`x_minus_di_14`, `x_obv_change_14`, `x_obv_slope_14`, `x_vwap_distance`,
`x_stochastic_k_14`, `x_stochastic_d_3`, `x_cci_14`, `x_cci_20` e `x_cci_30`.
RSI, ADX, DI e estocástico são expressos em escala 0–100 quando definidos;
distâncias, MACD, largura, ATR e OBV são adimensionais, assim como %B e CCI.
O manifesto contém a ordem completa das 51 colunas.
