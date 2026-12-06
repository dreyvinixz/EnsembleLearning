# C02 · Stacking temporal e bagging por pregão

A população principal da C01 tem três horizontes, oito especialistas em ordem
canônica A04 com probabilidades médias das seeds 42 e 43, e os folds externos
02 (março) e 03 (abril). Fevereiro é histórico OOF inicial. Reutilizar exatamente
as agendas internas e externas da C01, com disponibilidade simulada de B0 às
18h02 locais após cada pregão e precedência estrita sobre o início da avaliação.
A disponibilidade histórica de B0 segue `NOT_EVALUATED`. Ler somente a partição
OOF fevereiro–abril e o painel C01 congelado. Maio fica reservado para validação
externa posterior e junho fica bloqueado.

Por horizonte e ajuste externo, usar regressão logística binária L2 com
intercepto e as oito probabilidades brutas. Escolher C pela média simples do
Brier nos três blocos internos cronológicos da C01. Selecionar o menor C
em empate exato. Reajustar no histórico OOF elegível completo. A escolha do
Brier interno segue a prática probabilística da família B03–C01. Preservar
MCC como métrica principal de avaliação classificatória do protocolo geral e
Brier como referência probabilística primária da C01. Coeficientes descrevem
log-odds condicionais e podem ter sinal negativo ou magnitudes arbitrárias.

Para o bagging, reutilizar o C selecionado na mesma célula para isolar o efeito
da reamostragem. Sortear com reposição tantos pregões completos quanto o total
elegível de pregões de treino. Preservar toda a sequência de âncoras de cada
ocorrência e ajustar exatamente 100 regressões por ajuste externo. Agregar
pela média aritmética das probabilidades das réplicas. Sementes das réplicas
derivadas de seed base, fold, horizonte e índice da réplica. Usar a seed base
42 na análise principal e as seeds originais 42/43 nas sensibilidades, que
usam as previsões da respectiva seed neural. Falhar a execução se uma réplica
tiver uma só classe ou um ajuste não convergir.

A matriz principal congela Hard Voting, Uniform Soft Voting, Static Aggregation,
DAME-L, DAME-S, CatBoost e LightGBM da C01 e recupera Gaussian NB, Decision Tree
e Logistic Regression do A04. Nas sensibilidades por seed, mostrar os oito
especialistas individuais, os novos ajustes e Hard/Soft Voting recalculados.
Os demais controles são compartilhados e identificados pela origem congelada,
pois seus arquivos contêm uma única série de previsões ou foram ajustados na
média das seeds. Nenhum especialista ou modelo anterior é reajustado.

Avaliar nas chaves e rótulos exatos da C01. Usar limiar 0,5 inclusive no empate,
com a exceção C01 de maioria estrita para Hard Voting. Para Hard Voting usar
a fração de votos para ranking e diagnósticos probabilísticos. Reportar MCC,
accuracy, macro-F1, ROC-AUC, Average Precision (PR-AUC), Brier, Log Loss com
clip da C01 e ECE com dez intervalos de mesma largura do protocolo existente.
Reportar por fold/horizonte, pool de março–abril por horizonte e macro
de peso igual entre horizontes. Reutilizar max-T pareado por pregão para
todos os pares de métodos principais e as métricas MCC e accuracy, por
horizonte, usando a classe efetivamente registrada de cada método. ICs
simultâneos de 95% dentro de cada horizonte, sem cobertura simultânea entre
horizontes. A inferência é exploratória e usa a análise principal.
