# TASK B — Feature Engineering F1

## Objetivo

Implementar a expansão de 21 para 51 features candidatas, preservando integralmente o protocolo mensal F0 corrigido.

Repositório: `dreyvinixz/EnsembleLearning`

Commit-base: `fb9a54c37dc613fbc8ba9aa79a3a6efdb436ee42`

Criar uma branch separada a partir desse commit:

`feat/multiscale-feature-engineering-v1`

## 1. Preservação do F0

Não modificar o snapshot F0, seus resultados, checkpoints ou manifestos.

Preservar:

- 51.058 registros de contexto.
- 44.925 âncoras conjuntas.
- 105.297 chaves de avaliação.
- Os três alvos B0.
- Os quatro folds cronológicos.
- O roster mensal de contratos.
- A janela causal de 60 minutos.
- O mínimo de 48 candles observados.
- As 21 features originais e seus valores.

## 2. Implementar 30 features adicionais

| Indicador | Configuração | Saídas |
|---|---|---:|
| EMA | 5, 15, 30, 60 | 4 |
| WMA | 5, 15, 30, 60 | 4 |
| RSI | 7, 14, 21 | 3 |
| MACD | 12, 26, 9 | 3 |
| Bollinger Bands | 20 períodos, 2 desvios | 2 |
| ATR | 7, 14, 21 | 3 |
| ADX | 14 períodos | 3 |
| OBV | Variação e inclinação | 2 |
| VWAP | Acumulado intradiário | 1 |
| Estocástico | %K14 e %D3 | 2 |
| CCI | 14, 20, 30 | 3 |

Utilizar representações relativas quando apropriado:

- EMA e WMA: distância relativa entre fechamento e média.
- MACD: linha, sinal e histograma normalizados pelo preço.
- Bollinger: %B e largura relativa.
- ATR: ATR relativo ao fechamento.
- ADX: ADX, +DI e −DI.
- OBV: propor uma parametrização causal e normalizada para variação e inclinação, documentando sua escolha antes de gerar o snapshot.
- VWAP: distância relativa do fechamento ao VWAP intradiário.

Definir explicitamente fórmulas, nomes, unidades, convenções de inicialização, períodos mínimos e tratamento de denominadores iguais a zero.

Verificar a semântica dos campos `volume`, `amount`, `business` e preço médio do BovDB antes de implementar OBV e VWAP.

Caso não exista informação suficiente para calcular o VWAP exato, identificar explicitamente a aproximação utilizada. Não inventar unidades ou preços negociados.

## 3. Regras temporais

Todos os indicadores devem utilizar exclusivamente candles fechados disponíveis no instante de decisão.

- Não utilizar janelas centralizadas.
- Não utilizar backward fill.
- Não utilizar candles futuros.
- Não atravessar contratos ou sessões.
- Não preencher artificialmente candles ausentes.
- Documentar se cada período representa candles observados ou minutos de relógio.

Tratar o warm-up dos indicadores com valores ausentes explícitos, sem alterar silenciosamente as âncoras de avaliação.

Verificar a cobertura dos novos indicadores em cada fold. Se uma feature estiver inteiramente ausente no treinamento, registrar o problema e bloquear seu uso posterior.

## 4. Gerar snapshot F1 independente

Nome sugerido:

`win_2026_single_contract_sequence_jan_may_f1_v1.csv`

Gerar um manifesto contendo:

- Hash do snapshot original.
- Hash da nova base.
- Hashes das fontes utilizadas.
- Lista ordenada das 51 features.
- Fórmulas e parametrizações.
- Política de warm-up.
- Cobertura e valores ausentes por feature.
- Quantidade de registros e âncoras por mês.
- Commit de geração.
- Ausência de junho.

Utilizar somente fontes de mercado já disponíveis de janeiro a maio.

Não acessar os bancos de origem. Se os dados necessários não estiverem disponíveis nos artefatos locais autorizados, registrar o bloqueio.

## 5. Testes mínimos

Implementar testes para:

- Fórmulas dos novos indicadores em dados sintéticos.
- Isolamento por sessão e contrato.
- Invariância por truncamento temporal.
- Perturbação de candles futuros.
- Preservação dos valores das 21 features originais.
- Igualdade de chaves e rótulos entre F0 e F1.
- Rejeição de junho.
- Tratamento de warm-up, valores ausentes e divisões por zero.

Reutilizar os mecanismos de auditoria de causalidade e integridade já existentes.

## 6. Entrega

Publicar:

- Código de geração dos novos indicadores.
- Testes.
- Manifesto F1.
- Dicionário das 51 features.
- Relatório de cobertura e valores ausentes.
- Relatório de igualdade das populações F0 e F1.
- Resultado do pytest, Ruff e CI.

O snapshot permanece fora do Git.

## Restrições

- Não executar treinamento de modelos.
- Não executar Feature Selection.
- Não executar bootstrap ou Max-T.
- Não expandir a MPGA.
- Não investigar a divergência legada.
- Não executar ensembles.
- Não implementar DAME.
- Não acessar junho.
- Não alterar a main.
- Não realizar merge automático.

A task termina com a implementação e validação inicial do snapshot F1. Não iniciar a próxima etapa automaticamente.