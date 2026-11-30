# Configuração prévia: baselines WIN mensal v1

Plano fixado antes de qualquer treino desta rodada. Entrada exclusivamente
Jan–Mai com SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`.
Mesmos quatro folds expansivos, janelas 60/48, três alvos conjuntos e liberação
B0 pós-sessão simulada. Cinco métodos independentes, seed 42, três ajustes por
fold, quatro folds: 60 ajustes. Sem busca, seleção de atributos ou ajuste de
hiperparâmetros; maio é avaliação externa de desenvolvimento e nunca ajuste.

| Método | Configuração previamente fixada |
|---|---|
| Majority | `DummyClassifier(strategy="most_frequent")`, ajustado apenas no treino de cada fold/escala; probabilidades 0 ou 1; empate conforme scikit-learn |
| Logistic Regression | imputação por mediana e padronização ajustadas no treino; `max_iter=1000`, `class_weight=balanced`, `random_state=42`; configuração histórica |
| Random Forest | imputação por mediana no treino; 100 árvores, `min_samples_leaf=3`, `class_weight=balanced_subsample`, `n_jobs=1`, seed 42; demais padrões da versão instalada |
| HistGradientBoosting | imputação por mediana no treino; `max_iter=80`, `max_leaf_nodes=15`, `min_samples_leaf=5`, seed 42; demais padrões da versão instalada |
| XGBoost | imputação por mediana no treino; 80 árvores, `max_depth=3`, `n_jobs=1`, seed 42; demais padrões da versão instalada |

São as configurações implementadas em `make_classical_model`, sem seleção por
desempenho; registrar parâmetros resolvidos e versões nos manifestos. Majority
fornece probabilidades degeneradas, de modo que Log Loss pode ser alto; a
implementação de métricas limita probabilidades apenas para cálculo numérico.
Não aplicar calibração. Avaliar OOF fevereiro–abril e maio separadamente.

Somente após validação de chaves, classes, hash e ausência de junho em todos os
baselines, avançar à matriz neural de oito combinações e seeds 42/43, FP32,
batch 256, cinco épocas, paciência dois e refit integral pós-early stopping.
Falhas de integridade ou pareamento interrompem a fase seguinte. Comparações
estatísticas são exploratórias, pareadas por sessão, e não inferem lucratividade.
