# T02.4 — Protocolo congelado para valor incremental retrospectivo

Resposta pré-fixada: ΔBrier MTL−IL ponderado por pregão de T01 por
(seed, fold, contraste). Matriz completa 10 × 4 × 9. A unidade de avaliação
é o contraste agregado. Âncoras, lotes e épocas não são réplicas independentes.
Conservar os nove contrastes mesmo com sinais discordantes. Comparar também
as três assimetrias como diferenças entre previsões das duas direções na
mesma seed/fold, sem tratá-las como novas observações.

Dois momentos de informação, com modelos distintos em cada um:

- Precoce: somente fit, inicialização (M1) e épocas 0–3 fixas (M2).
  M0 tem indicadores dos nove contrastes que codificam alvo e auxiliares.
- Retrospectivo: M0 acrescenta cap, épocas e atualizações MTL e diferenças
  vs IL de fit_last e refit_final. M1 usa fit_initial, fit_selected, fit_last
  e refit_final. M2 resume os lotes fixos de fit e refit separadamente.
  Registrar a inclusão de épocas efetivas para controlar diferenças de orçamento.

M1 usa cosseno, conflito, log razão de norma auxiliar/alvo, cancelamento e
projeção relativa de T02.1 por estado. M2 usa médias desses cinco atributos,
mudanças do primeiro ao último epoch (ou 0→3), e persistência das transições
conflitantes no mesmo lote e par, com indicador de persistência definida.
M3 usa os dois blocos. Agregar lotes e auxiliares dentro de época e ponderar
épocas igualmente. Usar somente pares alvo–auxiliar. Dados ausentes de
persistência são explícitos e recebem imputação da mediana do treino,
fallback zero se não houver valores definidos. As demais features devem ser
finitas. Nenhuma seleção de atributos por resultados.

Ridge com intercepto, penalidade 0,1 na perda quadrática média e padronização
por treino. Sensibilidades pré-fixadas 0,01 e 1, análise com remoção de
persistência e dominância no bloco longitudinal, e OOF em leave-one-fold-out
e leave-one-seed-out cruzados sem restrição cronológica (diagnóstico de
generalização, não cenário de uso prospectivo). No desenho principal,
predizer folds 02 e 03 apenas com folds anteriores de outras seeds e fold 04
(maio) com fevereiro–abril de outras seeds. Nenhum fold de teste contribui
com desfechos ao ajuste. Fold01 não tem histórico anterior e não entra no
escore cronológico. Relatório explicativo usa ajuste e escore no mesmo
conjunto fevereiro–abril, com perda e coeficientes descritivos.

Reportar RMSE, MAE, R², diferença de RMSE M2−M0 e M3−M1, habilidade
por seed/fold/contraste e erros das assimetrias. Exigir melhora cronológica
de M3 vs M1 e M2 vs M0 em OOF e maio, na maioria das seeds em cada recorte,
e estabilidade de sinal nas sensibilidades de penalidade para descrever
evidência exploratória de valor incremental geral. Descrever resultados
locais mesmo se o critério geral falhar. Sem p-valores IID, causalidade,
treinamento GRU, HPO, pesquisa de variáveis ou confirmação.

## Revisão da missão antes da primeira execução

A resposta por fold é reconstruída a partir das previsões e verificada
contra paired-daily e os resumos do T01. OOF por período pondera pregões
igualmente. Média simples por fold e pesos por âncora são sensibilidades.
Os resumos históricos de T02.3 com resposta por período repetida nas
linhas de folds serão preservados e explicados na auditoria.

M0 inclui orçamento planejado inicial de 20 épocas (constante e absorvido
pelo intercepto). Extensão observada entra somente no retrospectivo. M2
acrescenta produto escalar, log normas, magnitude de conflito
(max(−produto escalar,0)), dispersão entre épocas e deslocamento AdamW amostrado.
Pares são mantidos em canais alvo–auxiliar 1, alvo–auxiliar 2 e
auxiliar 1–auxiliar 2, com ordem crescente dos horizontes auxiliares.
M1 mantém também os cossenos por canal quando disponíveis e as demais
métricas do checkpoint agregadas por braço. Dados não aplicáveis ou
indefinidos viram NaN mais indicadores quando a coluna varia entre
linhas do treino. Nunca converter norma zero em razão válida.
Usar AdamW com fold original de batches.csv. O perfil adamw-by-epoch.csv
agrupa folds OOF e não serve como feature por fold.
Verificar os prefixos por braço. Havendo braços sem época 3, a análise
precoce se restringe às chaves elegíveis para as quatro famílias e
reporta também época 1, sem extrapolar épocas não observadas.

Adicionar validação cruzada temporal/seed/contraste excluindo do treino
a identidade do contraste testado em todos os folds, e validação
temporal/seed/tarefa excluindo o alvo e seu controle IL. Implementar também
LOSO dentro dos folds OOF (mesmas datas) como diagnóstico separado.
Usar R² com referência média de treino em cada split e Spearman e acerto
de sinal descritivos. Distinguir a cobertura de grupos testados e o
compartilhamento de IL no cenário de contraste novo para alvo conhecido.
