# Auditoria complementar F1 — Task C

**Estado: pronto para planejamento condicionado da próxima etapa; não autorizado
para execução de seleção ainda.** Não foram identificadas violações materiais
de causalidade nos testes executados. A autorização da lista de atributos pelo
runner é insuficiente e exige adaptação antes de executar F1–F4. O gate da
disponibilidade histórica B0 permanece **NOT_EVALUATED**: 18:02 é simulação,
não horário histórico observado. Correlação não mede desempenho nem PnL.

Snapshot auditado: `win_2026_single_contract_sequence_jan_may_f1_v2.csv`,
SHA-256 `ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294`.
Fonte de candles já extraída até maio, SHA-256
`1430e2f0139e1c2f68cc6a5acef957a4acb13f1f8a7dfeff19805a83032a15d2`.
Base de código inicial: commit `8604f7f`; HEAD remoto e ambos os jobs CI foram
verificados antes da auditoria. Junho e bancos de origem não foram acessados.

## Cobertura efetiva

[Cobertura por fold, partição, população e feature](revision2/coverage.csv)
contém contagens e proporções de finitos e ausentes, infinitos, variância
ponderada e indicadores de variância zero ou ausência total. As partições e seus
suportes estão em [partitions.json](revision2/partitions.json): treinamento
interno, validação interna, treinamento completo e OOF (fevereiro–abril) ou
validação de maio. O split interno usa os últimos ceil(20%) dos pregões de cada
treino, como o runner. Teste sintético comparou as duas implementações.

As âncoras clássicas usam o mesmo gate comum das três tarefas. Para redes, cada
candle observado é contado tantas vezes quanto aparece nas janelas elegíveis;
os slots sem candle são contabilizados separadamente e nunca como feature
ausente. O denominador de `missing_fraction` é o número de posições com candle
observado, não o número total de slots. Os valores nulos indicam features
indefinidas, não candles fabricados. Há 1.632 linhas de auditoria (4 folds ×
4 partições × 2 populações × 51 features): **nenhuma inteiramente ausente,
nenhuma com variância zero e nenhum infinito** nessas populações. A maior
proporção ausente foi 2,7361% nas âncoras e 7,2380% nos slots observados;
essa última é `x_return_60bars` no OOF do fold03. São máximos individuais,
não médias gerais.

Para as 30 novas features, `missing_minimum_warmup` conta ausências antes do
primeiro instante possível segundo o mínimo da fórmula e
`missing_after_minimum_warmup` conta o restante. Não houve ausências após esse
limite nas populações medidas; para as 21 features F0 essa classificação não
foi aplicada. O warm-up é por candles observados, enquanto a janela neural é
uma grade de 60 minutos de relógio. Por exemplo, no OOF do fold01 há 8.035
slots sem candle em 471.480 slots; isso é distinto de nulos das features.

## Causalidade em dados reais

[Resultado e hash das fontes](causality_verified_v2.json): 97 sessões, três
âncoras determinísticas por sessão (primeira elegível, mediana e última),
291 testes de truncamento, 291 perturbações futuras de preço, volume e
quantidade, 97 isolamentos por contrato, 97 por sessão e 291 comparações das
máscaras das lacunas com a grade temporal. Os 1.531.740 valores das 30 novas
colunas nas 51.058 linhas foram comparados ao cálculo por sessão, com `rtol`
e `atol` de 1e-10 e nulos equivalentes. Tudo passou. Esses testes não provam
a disponibilidade histórica dos candles nem dos rótulos; os isolamentos
usam cópias perturbadas das sessões reais e não dados adicionais de contratos.

## Redundância somente no treino

As matrizes Pearson e Spearman e seus heatmaps estão em [revision2/](revision2/),
um par por fold. São calculadas nas âncoras elegíveis do treino completo do
respectivo fold, com exclusão pareada de nulos e sem maio. Os pares em
[redundancy_pairs.csv](revision2/redundancy_pairs.csv) têm suporte finito por
par; os limiares são apenas descritivos. Contagens de pares únicos:

| Fold | Pearson > 0,90 | Pearson > 0,95 | Spearman > 0,90 | Spearman > 0,95 |
|---|---:|---:|---:|---:|
| 01 | 61 | 27 | 92 | 30 |
| 02 | 58 | 27 | 89 | 28 |
| 03 | 58 | 27 | 90 | 27 |
| 04 | 58 | 27 | 90 | 27 |

Os limites são sobre correlação absoluta. Como diagnóstico de quase
constância, usa-se aqui a concentração de pelo menos 99%
dos valores finitos no valor modal, em cada treino completo: nenhuma feature
atingiu esse limite. O CSV inclui a concentração de todas as 51; isso não
descarta quase constância sob outra definição.

Dependências conhecidas incluem `x_macd_histogram = x_macd_line -
x_macd_signal` onde os três estão definidos, médias e osciladores de janelas
sobrepostas, e o compartilhamento de preço e quantidade entre volume e amount.
No fold01, Pearson de log amount com log volume é 0,9983 e de body fraction
com retorno de um candle é 0,9980: associações empíricas, não identidades
necessárias. Nenhum atributo foi removido.

## Pré-processamento e pendências para F1–F4

- Os validadores extraem colunas `x_` em **ordem alfabética**; essa ordem
  difere da ordem registrada no manifesto F1. O checkpoint neural confere a
  ordem e o hash do normalizador, e o tamanho neural é 51 + 1 canal de máscara.
  Porém `run_neural_walk_forward` chama `validate_feature_allowlist(columns,
  columns)`: essa comparação é tautológica e não valida a lista autorizada do
  manifesto. Antes de seleção, definir uma única ordem canônica, carregá-la do
  manifesto vinculado ao hash e rejeitar diferenças, inclusões e exclusões.
- O código neural ajusta mediana, média e escala no contexto de treino interno,
  e reajusta no bloco completo para refit; o modelo clássico usa imputer no
  pipeline e scaler para LR. Teste sintético no Linux com o código desta branch
  verificou 51 atributos, parâmetros treinados sem dados de validação, rejeição
  de ordem incompatível e máscara `(60, 52)` com slots ausentes zerados. Isso
  valida componentes e não executou treino de estimador ou modelo.
- As 51 features reais têm suporte finito nas populações interna de treino e
  validação em todos os folds. A extração atual por prefixo não é uma allowlist
  semântica: o conjunto efetivo F1 não contém rótulos ou probabilidades, mas
  futuros runners devem rejeitar explicitamente colunas não autorizadas.
- Auditores F0 como `audit_normalizer_impact.py`, `audit_monthly_rerun.py`,
  `audit_classical_generalization.py`, `audit_neural_checkpoint_generalization.py`
  e `validate_monthly_predictions.py` fixam hash e/ou 21 features. Devem ter
  contratos F1–F4 separados, sem enfraquecer nem alterar a auditoria F0.
  Checkpoints de 21 features não são compatíveis com 51 features.
- Os modelos neurais imputam valores faltantes de features em candles presentes;
  a máscara identifica apenas ausência de candle. Essa diferença deve ser
  considerada na futura especificação. O imputer clássico pode descartar uma
  coluna toda nula conforme a versão; exigir gate por fold e conferir dimensão.

## Validação e limites

Testes direcionados Windows: 12 testes existentes de indicadores/sequências e
1 teste de contagem ponderada passaram. No Linux, 2 testes sintéticos de
pré-processamento e correspondência do split passaram. Ruff passou nos arquivos
novos. As métricas de cobertura e correlação não constituem recomendação de
seleção; não se treinou modelo, não se selecionou atributo e não se geraram
F2–F4. As fontes F0/F1 permaneceram intactas. Veja o CI remoto do commit da
auditoria para o estado final após publicação.
