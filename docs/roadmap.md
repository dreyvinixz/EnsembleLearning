# Research implementation roadmap

## Scientific objective

Train supervised models to classify retrospective B0 UPTREND/DOWNTREND labels
at 5, 10 and 15 minutes from causal candles and indicators. B0 labels are
targets and later evaluation references; they are never model inputs. This
classification objective does not by itself predict exact future returns or
establish trading profitability. See `data-contract.md`, `protocol.md`,
`disponibilidade-rotulos.md` and `auditoria-gerador-b0.md` for data and timing
constraints.

## Delivery stages

| Stage | Scope | State |
|---|---|---|
| #10 | Expanding walk-forward, classical baseline, shared metrics, immutable tracking and individual predictions | Implemented; exploratory Logistic Regression run on Linux; June untouched |
| #11 | MLP/CNN/LSTM/GRU, independent per-scale and shared three-head MTL, causal sequences, early stopping, checkpoints | Integrated in PR #11; exact population/y_true pairing, full purged-block refit, CI green, and 16 post-refit GPU runs audited |
| #12 | Audit existing runs, paired statistics, Voting, seed ensemble, temporal block bagging and OOF stacking | Merged to main (`528b74f`); development experiments executed, exploratory |
| #12.1 | Neural diagnostics, complementarity, feature/contract ablations, statistical correction and external-benchmark plan | Historical development on `research/stage12.1-diagnostics`; figures and descriptive complementarity complete; feature ablation implemented but not run; Linux access verified 2026-11-30 |
| #13 | Reproduce/adapt selected open-source benchmarks after protocol and license review | Specification only in `docs/stage13-external-benchmarks.md`; no model implemented |
| Final evaluation | Freeze protocol after development and May validation; train permitted final models and evaluate June once | Reserved; must not be used for debugging, tuning or selection |

## Reexecução para o universo de um contrato mensal

Auditoria e comandos preparados em `docs/auditoria-reexecucao-win-mensal-2026-11-30.md`.
O snapshot foi validado localmente e copiado com hash verificado para uma área
isolada no Linux; nenhum treinamento da nova população foi iniciado.

O roster desta revisão é WING26 (jan), WINJ26 (fev–mar), WINM26 (abr–mai) e
WINQ26 (jun). Junho permanece fora do novo snapshot; o CSV foi cortado em
31/05/2026. Janeiro foi fixado pelo responsável e não possui evidência local de
cobertura de dezembro para validar o corte de 25%.

Próximos passos: reexecutar baselines clássicos, Independent e MTL no novo CSV
com os mesmos folds/âncoras e seeds; depois, reexecutar os métodos Stage 12
(Voting/seed averaging, block bagging, stacking OOF) sob a mesma população e
orçamento comparável. Parear previsões com o legado por contrato, pregão,
instante e escala e apresentar separadamente cobertura e suporte. O comparativo
atual registra apenas a variação de população (63.517 para 44.925 âncoras
conjuntas até maio), não desempenho de modelos. MCC não seleciona contratos.

## Current split and model matrix

January initializes training. Folds 01–03 produce OOF predictions for February,
March and April. Fold 04 trains through April and evaluates May as external
development validation. The current neural runner supports 4 architectures ×
2 strategies, one seed by default. Independent fits one model per horizon;
MTL fits one shared model with three heads. The full matrix is 64 fits for one
seed across four folds: 12 independent plus 4 MTL fits per architecture.

The sequence contract is a causal 60-clock-minute window, at least 48 observed
candles, explicit missing-candle mask, no crossing sessions/contracts, and
first decision at 10:00 local. The snapshot's simulated post-session label
release is conservative but not historically observed. Any change to candle
availability, label intervals, feature generation or splits requires targeted
tests and an updated source manifest.

The current 21 features are grouped into returns (5), candle/price shape (4),
volatility (4), close-versus-SMA trend (4) and volume/activity (4). The Stage
12.1 ablation runner compares full, group-only and leave-one-group-out sets
while asserting identical anchor eligibility. Actual model ablation runs remain
pending; protocol and budget are in `docs/experimental-budget-stage12.1.md`.

## Required gates

1. Pass CPU CI and targeted boundary/leakage tests for each code change.
2. On the Linux RTX host, verify CUDA, record hardware/software, benchmark
   FP32/AMP, TF32, worker/pinned transfers, batch sizes and optional compilation
   on development-only data. Report startup and steady-state time separately.
3. Compare predictions and metrics against the FP32 reference; document numeric
   tolerances before treating an optimization as the standard configuration.
4. Record every run's code/data hashes, parameters, seed, device, runtime,
   memory, checkpoints, history, predictions and metrics without overwriting.
5. Keep June inaccessible until the protocol, model selection and ensemble
   choices are frozen. Then execute its evaluation once and retain its full
   manifest and predictions.

## Known non-goals for the current neural stage

No claim of DAME novelty, label truth, exact future-price prediction, or PnL is
made. Trading metrics require a separate pre-specified execution and cost model.
Do not invent missing candles, label-known timestamps or training results.

## Reexecução WIN mensal v1 — 2026-11-30

Cinco baselines e a matriz neural completa de 16 execuções foram concluídos na
população mensal, com validação de 105.297 chaves e `y_true` por método. Foram
gerados bootstrap pareado por sessão, figuras de MCC/acurácia/curvas, e
comparação LR legado-mensal nas 105.297 chaves comuns. Artefatos de execução
estão no Linux em `results/monthly-v1/`; `AI_HANDOFF.md` registra hashes,
contagens, métricas resumidas e limitações. São resultados exploratórios sob a
hipótese simulada de disponibilidade B0. Junho permanece reservado; não houve
DAME ou benchmark externo.

A matriz pós-refit e o bootstrap pareado estão em `reports/stage12/refit-2026-11-23/`; a auditoria antiga sem refit permanece em `reports/stage12/preliminary-2026-11-23/` somente como histórico. Os 16 novos runs usam o mesmo snapshot e têm as mesmas 170.100 chaves e classes que o baseline. Resultados de Voting/Seed Ensemble, Block Bagging e Stacking estão em `reports/stage12/averaging-2026-11-23/`, `reports/stage12/block-bagging-2026-11-23/` e `reports/stage12/stacking-2026-11-23/`; os artefatos versionados contêm agregados e manifestos, sem previsões privadas completas.

Os ensembles usam probabilidades pós-refit: pesos uniformes em Voting/Seed Ensemble; metamodelo cronológico treinado apenas em folds OOF anteriores para Stacking; Logistic Regression com blocos móveis de cinco sessões para Block Bagging. Maio é somente validação e junho não foi acessado. ICs pareados usam 5.000 bootstraps por sessão sem correção de multiplicidade; resultados são exploratórios. Ver `docs/protocol.md` e os relatórios por método.

Figuras de MCC e acurácia na mesma população OOF março–abril e validação de maio estão em `figures/stage12-mcc-2026-11-23.png` e `figures/stage12-accuracy-2026-11-23.png`, com PDFs vetoriais e dados/manifesto em `reports/stage12/paired-metrics-2026-11-23/`.

## Correção do normalizador e critérios da Fase 11 — 2026-11-30

A auditoria posterior encontrou incompatibilidade entre o normalizador usado
no refit e o aplicado na inferência externa. A correção foi implementada e as
16 execuções mensais foram recuperadas por inferência dos checkpoints, sem
retreinamento. A reprodução das probabilidades originais teve erro máximo 0;
saídas corrigidas e agregados ficaram em raízes separadas e os resultados
históricos foram preservados. Ver o relatório auditável em
`reports/monthly-v1-corrected/REPORT.md`.

A Fase 11 permanece **parcial**, portanto a tarefa ainda não atende todos os
critérios de aceitação. O gate `no_leakage_violation` está
`NOT_EVALUATED`: o horário de disponibilidade B0 às 18:02 é simulado, não
observado historicamente. Também faltam curvas diagnósticas por época com
métricas comparáveis de treino interno e validação interna; os diagnósticos de
checkpoints disponíveis são descritivos. Ainda não foram produzidos nesta
auditoria o paired max-T corrigido nem a comparação legada atualizada, e o CI
remoto deve ser conferido após publicação. Nenhuma dessas lacunas pode ser
preenchida inferindo evidência ausente. Junho continua inacessível e a branch
experimental não deve ser mesclada automaticamente.


## Consolidação F0 corrigido — 2026-11-30

A rodada diagnóstica separada concluiu 16 execuções e produziu curvas internas por época; o max-T pareado corrigido para 21 métodos também foi calculado. Os agregados, figuras e detalhes estão em `reports/monthly-v1-corrected/REPORT.md`. A disponibilidade histórica real de B0 permanece `NOT_EVALUATED`; verificações causais e temporais são condicionais às hipóteses documentadas. A divergência legada de 174.189 versus 170.100 previsões permanece no backlog, sem substituir o histórico. O CI do commit anterior `2f7f7a8` passou; conferir o commit final após publicação.

## Task D — seleção e extração multiescala — 2026-11-30

A implementação inicial está isolada na branch `feat/multiscale-feature-selection-v1`, derivada do commit `24324476aa09c822090613a9f71aecef420b6864`. `feature_contract.py` vincula F0 ao hash do snapshot e preserva sua ordem histórica; F1 exige hash do CSV, hash do manifesto confiável, correspondência do snapshot e allowlist ordenada. A entrada dos runners clássico walk-forward e neural usa essa matriz explícita e rejeita datas de junho, atributos ausentes/adicionais ou duplicados e nomes retrospectivos/alvos.

`feature_selection.py` oferece Mutual Information, mRMR, L1 Logistic Regression, RFE, Boruta e PCA com imputação e ajuste apenas dentro de `fit`; as transformações são congeladas. PCA mantém o eixo temporal e o canal de máscara. O protocolo em `docs/feature-selection-protocol.md` define F0–F5, parâmetros iniciais e orçamento futuro. Isso é implementação e teste sintético, não resultado experimental: nenhum seletor ou classificador foi ajustado em snapshot real, nenhuma matriz F2–F5 foi executada e junho não foi consultado. A evidência histórica de disponibilidade B0 continua `NOT_EVALUATED`.

Validação local em Windows: `pytest -q` com basetemp no workspace passou (85 passed, 7 skipped); `ruff check src tests` passou. O teste sintético de PCA sequencial foi pulado porque PyTorch opcional não está instalado neste ambiente. No commit de código/testes `d2e5f26`, os dois workflows pytest e os dois workflows neurais do PR passaram.

## Task E1 — protocolo congelado antes da triagem — 2026-11-30

A branch `research/feature-selection-screening-v1` parte do HEAD autorizado
`a9da886cc85917312a3499593151bb7bbfb8c870`. O protocolo em
`docs/feature-selection-screening-v1.md` fixa F2 em MI do alvo 10m, F3 por
horizonte, F4 pela média dos rankings normalizados e o uso exclusivo das
partições internas de treino/validação; nenhum ajuste real foi iniciado.

Antes da execução, foram corrigidos o vínculo entre os bytes com hash validado
e o DataFrame consumido, a normalização MI–Pearson do mRMR, a identificação da
variante simplificada de Boruta e a paridade de PCA tabular/sequencial em teste
sintético. Hashes F0, F1 v2 e manifesto conferem. Testes sintéticos dirigidos:
17 passed, 1 skipped por PyTorch opcional; Ruff passou. CI E1 ainda pendente.
Não foram lidas linhas F0/F1 nem usados folds externos, maio ou junho. Próximo
gate: commit e CI do protocolo antes de qualquer fit real. A disponibilidade
histórica B0 continua `NOT_EVALUATED`.

Preparação complementar: helpers sintéticos de folds internos Jan–Abr, digest
de chaves e ranking F4 têm cobertura. O CI inicial apontou incompatibilidade
no hash de uma fixture neural sintética; agora ela calcula o SHA-256 dos bytes
do CSV temporário. Suíte local completa: 89 passed, 7 skipped; Ruff e
`git diff --check` passaram com basetemp no workspace. CI do novo HEAD pendente.
O runner da triagem ainda não está pronto e nenhum fit real começou.

Publicação parcial: commit `1eddc9c` está em `origin/research/feature-selection-screening-v1`; PR draft #16 para `main` está aberto. CI `46475860625` passou nos jobs pytest e neural. `TASK.md` do usuário permanece fora do commit. A branch contém protocolo e preparação sintética, não a triagem; não aprovar merge como conclusão de E1.

### Execução E1 concluída — 2026-11-30

A triagem foi executada nos quatro folds internos Jan–Abr, com 576 registros
de classificação (144 por fold), 24 escolhas locais e 220 objetos de seletores/
transformações preservados no servidor. A grade passou pela auditoria de
configurações, igualdade de chaves, métricas, estabilidade, PCA, hashes de
agregados e objetos. A consolidação preservou cópias dos 17 snapshots de origem
com hashes verificáveis em `evidence/source_snapshots/` no servidor. Apenas os
16 agregados e os relatórios/manifests de auditoria foram publicados no Git;
objetos ajustados e snapshots de evidência permanecem no servidor.

O resumo para apresentação está em `reports/feature-selection-screening-v1/RESUMO.md`
e o relatório completo em `REPORT.md`. Os 12 ajustes Boruta ficaram com atributos
tentativos após o limite congelado de 30 iterações; esse bloqueio está explícito,
somente o suporte confirmado foi pontuado, e Boruta não participa das escolhas.
Os resultados são triagem interna descritiva, não evidência confirmatória ou de
PnL. Disponibilidade histórica B0: `NOT_EVALUATED`. Não houve avaliação OOF,
uso de maio/junho, treinamento neural ou implementação DAME.

O CI dos eventos push e PR no commit `766a7d0` passou nos jobs pytest e neural
(runs `46490717439` e `46490726644`). `TASK.md` do usuário segue preservado
fora do commit. PR #16 para `main` aberto, sem merge até revisão humana.
