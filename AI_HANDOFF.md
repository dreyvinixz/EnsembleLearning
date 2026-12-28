# AI handoff — 2026-11-23

## Task D — seleção e extração multiescala — 2026-11-30

- Branch: `feat/multiscale-feature-selection-v1`, sobre `24324476aa09c822090613a9f71aecef420b6864`. Commit de implementação `3abaf36` (`feat: add snapshot-bound multiscale feature selection`). Implementados contratos F0/F1 vinculados a hashes e ordem, integração da matriz explícita nos runners clássico walk-forward e neural, seis seletores/extrator (MI, mRMR, L1, RFE, Boruta e PCA), protocolo F0–F5 e testes sintéticos. PCA sequencial opera por candle, conserva tempo e máscara e zera slots ausentes após projeção.
- Verificação local após auditoria dos critérios: suíte completa `pytest` passou com 85 passed e 7 skipped; `ruff check src tests` passou. Testes cobrem contrato de 51 nomes sintéticos, ordem F0 histórica, a regressão da comparação tautológica, reprodutibilidade dos métodos, desempate canônico e penalidade de redundância mRMR. Um teste opcional de PCA sequencial dependente de PyTorch foi pulado localmente; o workflow neural remoto anterior executou esse teste. Há avisos de depreciação do scikit-learn e de `Timedelta` nos testes/ambiente.
- Limites: nenhum seletor foi ajustado em dados reais; a matriz F2–F5 não foi executada; junho não foi consultado; não houve escrita em BovDB/QuantBase. Disponibilidade histórica B0 continua `NOT_EVALUATED`, sem alegação de ganho experimental ou novidade DAME. A edição preexistente do usuário em `TASK.md` foi preservada e ficará fora do commit da tarefa.
- Publicação: PR #15 aberto para `main` em `https://github.com/dreyvinixz/EnsembleLearning/pull/15`. No head remoto `41fed47`, os checks pytest passaram e os neurais falharam porque testes usavam snapshots sintéticos sem contrato; a integração rejeitou corretamente hashes não autorizados. Foi adicionado fixture sintético apenas aos testes neurais, também cobrindo o walk-forward clássico pareado. No head de código/testes `d2e5f26`, os dois checks pytest e os dois checks neurais passaram após ampliar a cobertura sintética (85 passed, 7 skipped localmente). Ruff e diff check passaram; o PR permanece aberto e sem merge.
- O checkout local acompanha `origin/feat/multiscale-feature-selection-v1`; `TASK.md` segue como modificação local não staged e fora do PR. Referências: `docs/feature-selection-protocol.md` e seção Task D em `docs/roadmap.md`. Não iniciar Task E nem mesclar.

## Integração de arquiteturas — 2026-11-23

- PR #8, branch `feat/integrate-architectures`, parte da main após merge do PR #7. Integra seletivamente regressão logística, random forest, hist gradient boosting, XGBoost e arquiteturas MLP/CNN/LSTM/GRU independentes e multitarefa. O CLI seleciona modelos tabulares e preserva o split por datas. XGBoost foi incluído nas dependências.
- GitHub Actions Linux executou pytest/Ruff e job PyTorch CPU com testes de forward e gradientes, usando dados sintéticos. Não houve treinamento real nem avaliação do teste final. Arquiteturas neurais ainda não possuem gerador causal de sequências nem treinador. Próximo passo: implementá-los e verificar disponibilidade de dados antes de qualquer treino.

Goal: one journal research project combining multiscale B0 label quality with
Independent Learning, MTL, Voting, Bagging, Stacking, Boosting and (conditional)
disagreement-aware adaptive ensemble (DAME). GRU independent/MTL are candidate
encoders. Related Work is planned instead of a standalone SLR.

Current execution layer: provisional binary CSV contract, conservative chronological
session holdout, validation-only independent logistic benchmark, optional untrained
PyTorch GRU architecture. No BovDB files or real experimental outputs exist here.

Open scientific blockers:
- Confirm actual B0 labels (binary vs three-class), pivot and confirmation timing.
- Confirm decision timestamp relative to candle close and causal feature availability.
- Obtain licensed/readable snapshot, ground truth protocol, and data provenance.
- Agree on folds, inference unit, primary metric, test lock, and regimes with advisors.
- Evaluate negative transfer BEFORE designing/training DAME.

Next implementation: a read-only BovDB adapter that produces a reviewed snapshot
plus independent label audit, then a multi-fold walk-forward runner. Run pytest on
every change; do not push results invented from synthetic fixtures.

## Infrastructure update — 2026-11-23

- The intended test host is `ginfolab-maquinario` (Linux), accessed as `ginfolab` over Tailscale. The project clone is `/home/ginfolab/EnsembleLearning`.
- The Linux clone was initialized at commit `2971f72`; this local checkout is at merge commit `bcebe16`. The clone has not yet been synchronized with the newer implementation. Its untracked `AGENTS.md`, `docs/ambiente-linux.md`, and `environment-linux.freeze.txt` must be preserved when reconciling it.
- Two local SQLite files were copied into the Linux clone's `data/`: `bovdb-labels-B4-v1.sqlite` and `bovdb-v3.1-internal.2.sqlite`. SHA-256 values matched the source copies and SQLite `PRAGMA quick_check` returned `ok` for both. This verifies transfer and basic integrity, not provenance, label semantics, suitability, or scientific validity. The earlier statement that no BovDB files exist here no longer applies to these local and remote data directories; an audited snapshot is still pending.
- The server has an NVIDIA GeForce RTX 5060 Ti (16 GB), driver 595.99.02 and Python 3.12. Its project `.venv` contains PyTorch 2.11.0+cu128, NumPy, pandas, SciPy and scikit-learn. CUDA availability and a GPU matrix multiplication were verified; `pip check` passed. `environment-linux.freeze.txt` captures installed versions. The CUDA compiler `nvcc` was not installed.
- `docs/ambiente-linux.md` is an untracked setup note present locally and on the server. No real-data training or research results were produced during setup. Existing experimental code and tests are described in `docs/implementation.md`; the server has not yet been validated against the newer checkout.
- Next: reconcile the Linux clone with the current branch without overwriting its untracked files or databases; verify dependencies and tests, then audit the source and label availability before preparing any training snapshot. Do not run the reserved test set during debugging.

## BovDB source repository — 2026-11-23

- Authorized read access verified through GitHub CLI to the private repository `GInfoFinanceLab/bovdb-pipeline`, default branch `main`, observed commit `0a79b64292c8856349d5aaa38f68644f7010a211`. Access was read-only; no clone or changes were made to that repository.
- `rotulos/README.md` describes B4 as separate SQLite output containing B0 binary trends in `trend_5m`, `trend_10m`, and `trend_15m`, a derived `trend_mean`, and `label_run` provenance. It states SIDEWAYS features use centered windows and are ex-post, and that the mean is derived from the three labels. This is the repository's description; the local database's provenance and correspondence to this commit remain unverified.
- Next inspect the actual B0/B4 generator and database `label_run`, timestamps, label confirmation and source hash before constructing any causal dataset. Do not use SIDEWAYS or `trend_mean` as causal predictors or treat derived consensus as independent ground truth. The binary benchmark contract is compatible with the README's described trend classes, but still needs verification against the actual database and generator.

## BovDB provenance and label audit — 2026-11-23

- Read-only audit is documented in `docs/auditoria-bovdb-inicial.md`. B4 `label_run.source_sha256` matches the actual source SQLite hash; both contain 1,255,202 source/label rows, 41 tickers and 119 dates. Counts do not establish key-level correspondence.
- The generator commit recorded in the database (`7c224cd807041ba0384b908a97a2696bae754254`) has author/committer time 2026-10-26 13:50:18 UTC, later than the database's recorded generation time 13:33:15.993570 UTC. Provenance is therefore unresolved; do not treat the commit as proof of the exact executed tree. The B4 builder and B3 labeling implementation blobs match between that commit and the inspected main commit, but other dependencies were not fully checked.
- Inspected code uses future macro candles and retrospective pivots. B4 has no proven confirmation timestamp; `segment_end_time` is a pivot timestamp, not confirmation. Never fabricate `label_known_at` from that field or horizon. SIDEWAYS is centered/ex-post. Null counts for 5/10/15-minute labels are 11,270 / 15,402 / 20,588 respectively. Further work must audit causal timing, keys, and provenance before training.

## B0 label availability rule — 2026-11-23

- `docs/disponibilidade-rotulos.md` defines a conservative per-label policy: use the entire input session as the information interval and release non-null labels only after all session candles are available and processing completes. This is an upper-bound policy, not an observed first confirmation timestamp. Apply separately per asset/session, and require all three task labels for the current joint contract.
- The recorded B4 artifact was generated on 2026-10-26, not on each historical trading day. A historical walk-forward must explicitly state its simulated source/processing latency and vintage assumptions; original receipt, candle close semantics, timezone, completeness and actual job completion per session are not recorded. No exact `label_known_at` values were fabricated and no training snapshot was created.
- Read-only database query found 3,330 asset-sessions, with only 292 ending at timestamp 18:00; early final observations do not prove complete sessions. WINM26 on 2026-04-29 ranges from 09:02 to 18:00. An adapter and boundary tests remain necessary before training; session-close policy also depends on resolving the recorded generator-version inconsistency and validating that session-local computation matches the actual run.

## Study period decision — 2026-11-23

- The research owner selected the available six-month period, 2026-01-02 through 2026-06-30, for the study. The aggregate source has 119 dates, 41 tickers and 1,255,202 one-minute candles; this does not imply complete coverage for each ticker. Asset inclusion, chronological folds and the held-out test period remain to be defined. Apply the conservative session-level label availability policy; no historical confirmation times have been established.

## Mini-index universe and split — 2026-11-23

- User chose only mini-index contracts and the two most liquid each month. `docs/protocolo-mini-indice.md` records an initial causal operationalization: prior-month liquidity ranking among contracts eligible at the beginning of the target month, fixed before the month, with no retroactive replacement. Confirm the source `volume` units and expiry/calendar. January has no previous month in the supplied snapshot; obtain prior information or exclude January from predictive comparisons that require this selection. Monthly full-period rankings in the document are descriptive, not causal selections.
- Initial coverage thresholds: at least 80% of eligible sessions per contract-month and 90% jointly non-null 5/10/15 labels among matched source candles, with reporting of gaps and session completeness. These are proposed thresholds, not empirically validated; expiration and no-trade periods must not be treated as missing data automatically.
- Proposed chronological blocks: Jan–Apr training (January conditional), May validation, June final test, with session-level separation, conservative label availability and development-only walk-forward. No model evaluation or final test executed.

## QuantBase ClickHouse December inspection — 2026-11-23

- User authorized read-only inspection of `quantbase-clickhouse-dev` container. ClickHouse queries used `--readonly 2`. December 2025 exists in `candles_1d`, but searches for symbols beginning WIN returned zero rows for December in `candles_1d`, `candles_1s`, and `asset_historical_registry`.
- `candles_1s` has WIN history outside December: WING26, WINJ26 and WINZ25 in October and five November dates; WING26 and WINJ26 in January. This instance cannot currently establish the requested December WIN ranking from those tables. Other stores, snapshots or symbol conventions remain possible; no writes or exports performed.

## Public B3 source for December — 2026-11-23

- Found B3 daily BDI documents with WIN volume and contract counts by expiration, for example https://arquivos.b3.com.br/bdi/download/bdi/2025-12-02/BDI_03-1_20251202.pdf. These can support reconstruction of the December ranking without the missing local database. No complete monthly aggregation or selected pair is yet verified. Archive source links, hashes, sessions and extraction method; filter December-expired contracts before selecting January's eligible pair.

## B3 December ranking extraction — 2026-11-23

- Extracted official B3 BDI data for 20 December 2025 sessions, with URLs, page numbers and PDF SHA-256, into ignored local `data/b3-win-dezembro-2025.csv` (60 rows; CSV SHA-256 b1114cfe81b7f0b523f7295852496a38401d92a203aa5525bf68969933047a37). Read `data/b3-win-dezembro-2025-LEIA-ME.md`; reproduce with `scripts/extrair-bdi-dezembro-2025.py` without overwriting existing output.
- Aggregated published BDI volume: WING26 3,938,357,648,152; WINJ26 4,222,235,450; WINM26 1,033,256,290. Top two among these three: WING26 and WINJ26. PDF extraction was spot-checked; other eligible maturities have not been comprehensively checked, '-' cells were normalized as zero, and BDI volume units versus BovDB require verification. Selection remains provisional pending those checks. December data is for January universe selection, not training.

## B3 WIN universe and volume comparison — 2026-11-23

- Full BDI extraction covers nine detected WIN maturities from 2026 onward across 20 December sessions; normalized 180-row `data/b3_win/b3-win-dezembro-2025-todos.csv`, SHA-256 eb544c656d220e017cd565f860f3f1fe0b339a95fca4395f87c2fd0ec9227159. Six maturities beyond WING26/WINJ26/WINM26 have no numeric volume published (`-` stays null). All 60 previous rows match after accounting for null versus zero. The leading published values are WING26 then WINJ26. Code: `scripts/auditar-bdi-todos-vencimentos.py`; evidence and limitations: `docs/auditoria-liquidez-b3-bovdb.md`.
- Local BovDB checkout `8b9ff1a8a59cea5e9437a16bcfef1f6adbeb0620` computes minute volume as sum(price * quantity); B3 WIN multiplier is 0.20 BRL per point. Theoretical conversion is x0.20, but a four-case comparison for Jan 2 and Jan 5 shows adjusted BovDB/BDI daily ratios 0.8318–0.9863 and quantities differ. Cause unverified; cannot claim equality or combine values without reconciliation. Normalized comparison: `data/b3_win/comparacao-bdi-bovdb-janeiro-2026.csv`.
- Data were reorganized under `data/db/` and `data/b3_win/` since prior handoff entries; preserve these paths. No datasets or source databases were changed by this audit.

## January contracts selected — 2026-11-23

- User explicitly decided to proceed with WING26 and WINJ26 for January 2026. This supersedes earlier provisional-selection wording for January only. Monthly selection for later months remains to be determined under the prior-month policy.
- Read-only B4 cross-scale key intersection in January: WING26 21 dates, 11,126 common rows, 11,046 with three non-null labels (99.28%); WINJ26 21 dates, 8,677 common rows, 8,598 with three non-null labels (99.09%). These are label-table intersection denominators, not a verified complete reconciliation to price1 or proof of session completeness. No training snapshot or model run was created. Preserve user-selected contracts while auditing remaining coverage and causal availability.

## Monthly WIN contract coverage figure — 2026-11-23

- User requested the start and end of both monthly contracts across all six months. Created `figures/contratos-win-seis-meses-2026.png` and PDF, plus per-session CSV and `scripts/figura-selecao-mensal-win.py`, based on read-only `price1` observations. Each dot is an observed session, not evidence of complete intraday coverage or proof of expiration.
- January WING26/WINJ26 is user-selected. February WING26/WINJ26; March and April WINJ26/WINM26; May and June WINM26/WINQ26 are preliminary illustrations based on prior-month volume and excluding expired contracts. Only January was explicitly selected; remaining assignments, eligibility and liquidity metric require validation. No models were trained.

## Contract count and data gaps — 2026-11-23

- User asked whether visible gaps justify three contracts. Read-only `price1` date enumeration shows three absent May sessions across the entire source table: May 13, 21 and 25. BovDB `release.py` states these dates have no retained source. A third symbol in the same database cannot fill a date when no `price1` rows exist for any instrument. This is a source-coverage issue; some other gaps are weekends/holidays or contract end dates and require calendar classification.
- Recommendation: maintain two eligible contracts selected using prior information; separately audit exchange sessions and per-contract intraday completeness, report missing dates, seek authorized independent source if available, and never synthesize missing candles. If a rolling replacement after expiry is desired, define it prospectively and treat it as a distinct methodology; the user has not selected that approach.

## Approved contract replacement and calendar — 2026-11-23

- User approved maintaining up to two WIN contracts, with a prospective replacement after expiry. `docs/protocolo-mini-indice.md` specifies the first trading session after expiration, preserving the other contract and choosing the next eligible candidate from a ranking fixed using prior information. This supersedes the previous no-replacement rule. Concrete replacement contracts, dates and eligibility must still be calculated and validated; do not present the earlier no-replacement chart as implementing this decision.
- Added `figures/calendario-b3-bovdb-jan-jun-2026.png`, PDF and CSV with script `scripts/figura-calendario-b3.py`; previous figures preserved. B3 calendar verifies closed weekdays and special session on Feb 18. The figure marks May 13, 21, 25 as no `price1` records, weekends, B3 closures, and days with at least one WIN candle; it does not prove intraday completeness or coverage of both selected contracts.

## Regular trading hours — user decision 2026-11-23

- User selected Monday through Friday, regular B3 sessions only, 09:00–18:00 exchange-local time; exclude weekends, B3 holidays and special-hour sessions, including 2026-02-18. Missing regular sessions (May 13, 21, 25) are missing data, not holidays. Existing coverage figures preserve observed data and do not represent the final filter.
- Confirm timezone and whether `price1.time` identifies candle start or end before implementing the exact 18:00 endpoint and feature-availability rules. No database or training snapshot was modified, and the filter has not yet been applied.

## Candle timing and intraday coverage — 2026-11-23

- BovDB v3.1 data dictionary defines `price1.time` as the start of each one-minute interval in B3 local time; inspected parser truncates seconds and groups trades by minute. For 09:00–18:00 use full minute starts 09:00 through 17:59; `18:00` is the beginning of the next minute, and full OHLC is not available at 18:00. Historical B4 label generation included bars timestamped 18:00; restricting predictors does not remove label dependencies. Exact executed-tree provenance remains qualified.
- `scripts/auditar-cobertura-intradiaria.py` generated read-only local `data/b3_win/auditoria-cobertura-win-2026.csv`, 377 observed contract-days, 540 expected clock minutes per regular session, gaps and hours; excludes special/closed days. It contains no rows for entirely absent contract-days, and missing minutes do not by themselves prove missing source data. `docs/auditoria-cobertura-intradiaria.md` records methods and limitations.
- January WING26: 21 sessions, median 538 minutes; WINJ26: 21 sessions, median 408. A 90% (486-minute) diagnostic would leave 20/21 WING26 sessions and only 5/21 WINJ26; this threshold is NOT approved. WINQ26 in February has only 3–14 minutes per observed session. Select contracts using previously available liquidity and coverage; audit retrospective coverage separately and apply causal intraday no-trade/abstention rules without future lookahead. No training snapshot created.

## Three contracts and causal recent coverage — 2026-11-23

- User chose an experimental universe of up to three WIN contracts, replacing the previous cap of two. Keep prior-information selection/replacement and regular-session rules. WING26 and WINJ26 remain chosen for January; WINM26 is third by reported December BDI volume but December historical intraday coverage under the new rule is unverified. No three-contract roster or coverage threshold for historical selection is established.
- Added `src/ensemble_learning/coverage.py` and `tests/test_coverage.py`: timezone-aware minute-aligned 60-minute same-session window, 80% (48) closed bars by default, optional 90% sensitivity (54), optional longest-gap cap (value not chosen). Future/incomplete bars do not count; no previous-session history is borrowed. This is a standalone check, not wired into training or the data adapter; no real-data predictions or TEST evaluation performed.
- Global Python lacked scikit-learn, so the initial full pytest collection failed. An isolated local `.venv` is being prepared for complete validation; report actual final results.
- Validation completed in isolated Windows `.venv`: `pytest -q` passed 13 tests with 1 skipped (optional dependency), and Ruff passed for the new coverage module/tests. The earlier global-environment collection failure was resolved in this isolated environment.

## January third contract approved — 2026-11-23

- User explicitly approved WINM26 as the third January 2026 contract, alongside WING26 and WINJ26. This overrides the earlier pending-candidate status. Approval does not waive causal coverage checks or establish a maximum gap; later monthly rosters and replacement candidates remain to be validated. No training performed.

## Three-contract calendar figure — 2026-11-23

- Created `figures/contratos-win-tres-calendario-2026.png`, PDF and per-day CSV using `scripts/figura-tres-contratos-calendario.py`; earlier figures remain untouched. Colors identify weekend, B3 closure, excluded special session, missing price1 date, absent contract candle and post-expiry periods. Dots represent at least one regular-hours candle, not meeting 80% recent coverage.
- January WING26/WINJ26/WINM26 is user-approved. Subsequent months depict illustrative candidates, not final liquidity/coverage selections; approved rollover is not yet calculated, and post-expiry areas are explicitly marked. The figure is an availability view, not a result of the model or the causal coverage gate.

## Figure with causal 80% coverage — 2026-11-23

- User corrected the preceding request: the figure must use the 80% recent-window criterion, not merely the presence of a candle. Generated `figures/contratos-win-80porcento-2026.png`, PDF, and `figures/contratos-win-80porcento-dados.csv` with `scripts/figura-tres-contratos-80.py`; previous figures preserved.
- A dot means at least one decision minute from 10:00 through 18:00 has 48 or more completed 1-minute bars in its preceding 60 minutes, within 09:00–18:00. CSV records the number of qualifying decision windows for each ordinary contract-day. No maximum gap is applied because no threshold was selected. A dot does not imply the whole day qualifies. Calendar exclusions and source gaps remain marked. January contracts approved; later rosters preliminary and no replacement yet calculated. Spot-checked against `recent_coverage` for sampled sessions over all 481 decision minutes.
- WINM26 has no qualifying windows in January. The figure is retrospective descriptive coverage, not a model run or evidence of prediction performance. No train/test data selection or model evaluation was performed.

## 80% coverage figure contrast — 2026-11-23

- Increased contrast of `figures/contratos-win-80porcento-2026.png` and PDF and added distinct hatch patterns for B3 closures, special sessions, missing data, no qualifying window, and post-expiration; updated the figure script and visually inspected the generated PNG. Coverage calculation and interpretation are unchanged.

## WIN roster with 50% prior-session coverage — 2026-11-23

- User explicitly selected minimum coverage of 50% of eligible prior-month regular sessions, counting eligible days with no candle. Operational definition: a qualifying prior day has at least one causal 60-minute window with >=48 closed candles; candidates must have known positive prior-month BovDB volume and no null volume among observed candles. Rank within source by volume, then trades and symbol; at most three; replacement after expiry only from the ranking frozen before the month. No max-gap threshold is yet set.
- `scripts/evidencia-selecao-win.py` and `scripts/selecionar-win-cobertura.py` generated ignored evidence, candidate ranking, daily roster and manifest in `data/b3_win/`; `docs/selecao-win-cobertura-50.md` contains outputs and caveats. January is the user's manual WING26/WINJ26/WINM26 exception. Diagnostic roster: February WING26/WINJ26 then WINJ26 after expiry; March WINJ26 only; April WINJ26/WINM26 then WINM26; May WINM26/WINQ26; June WINM26/WINQ26 then WINQ26.
- The denominator conservatively uses all regular prior-month sessions through expiry; actual first listing dates were not verified. Three source-missing May sessions count against June coverage. Historical vintage and availability remain assumed, not proven; one qualifying window does not guarantee full-session suitability. No training dataset, model evaluation or TEST performance was generated. Older figures show candidate rosters and do not implement the new schedule. 363 daily slots were validated for prior-month evidence, 50% and expiration.

## January roster corrected — 2026-11-23

- User explicitly removed WINM26 from January after observing it has no qualifying 80% windows; January roster is WING26 and WINJ26 only. The decision overrides the earlier approval of a third January contract.
- Generated versioned v2 criteria, daily schedule and manifest under `data/b3_win/selecao-win-50-v2-*` via `scripts/selecionar-win-cobertura-v2.py`, preserving v1. Verified only January slot 3 changed and all hashes match. Updated `docs/selecao-win-cobertura-50.md` and protocol. This is a retrospective user decision using January coverage; it is not proof of ex-ante selection, although the causal per-window gate would reject every WINM26 January prediction regardless. December historical coverage remains unverified. No training dataset or model run.

## Figura da programação v2 e janelas de 80% — 2026-11-23

- Gerada `figures/contratos-win-selecao50-janela80-2026.png` e PDF, mais CSV e `scripts/figura-selecao50-janela80.py`. A figura combina a programação v2 por pregão com a auditoria anterior de cobertura; WING26 e WINJ26 são os únicos de janeiro, e períodos após vencimento aparecem diferenciados. As figuras anteriores permanecem preservadas.
- Cada ponto indica pelo menos uma janela de 60 minutos com 48 candles fechados, não o pregão inteiro. A seleção de janeiro é manual e retrospectiva; a de fevereiro a junho é diagnóstica, com listagem histórica e disponibilidade ainda por validar. Conferido que todos os contratos da programação aparecem no CSV da figura e WINM26 não aparece em janeiro.


## Seleção mensal recalculada com corte de 25% — 2026-11-23

- Usuário autorizou incluir WINM26 em março e adotar 25% de pregões com pelo menos uma janela causal de 60 minutos com 48 candles fechados, usando o mês anterior. 25% é mais permissivo que o corte anterior de 50%. Fevereiro tem 17 pregões elegíveis; WINM26 passou em 7 (41,2%), acima do mínimo inteiro de 5. Foi o segundo candidato aprovado por volume BovDB para março.
- Recalculada a seleção inteira de fevereiro a junho em arquivos v3, preservando todos os resultados v2 de 50%: `data/b3_win/selecao-win-25-v3-criterios.csv`, `...-por-pregao.csv`, `...-manifest.json`; script `scripts/selecionar-win-cobertura-v3.py`. Janeiro segue manual com WING26/WINJ26. A única composição mensal alterada foi março, que agora tem WINJ26/WINM26; demais rosters mantiveram-se. Conferido que todas as sessões de março no cronograma trazem ambos os contratos.
- Nova figura e dados: `figures/contratos-win-selecao25-janela80-2026.png`, PDF e CSV, via `scripts/figura-selecao25-janela80.py`; figura inspecionada visualmente. O Matplotlib não está no `.venv` do projeto, então a figura foi renderizada com o Python global que possui a dependência; nenhuma dependência do projeto foi alterada. Documentação: `docs/selecao-win-cobertura-25.md` e atualização aditiva de `docs/protocolo-mini-indice.md`.
- Limitações mantidas: denominador inclui datas sem candles e não confirma o início de listagem; histórico/vintage e liquidez BovDB precisam de validação; 25% mensal não garante qualidade no instante da previsão; nenhuma base de treino/modelo foi criado/executado.

## Base inicial de mini-índice em Parquet — 2026-11-23

- Gerada base local `data/processed/win_2026_v1/` da seleção v3 de 25%, com `market_candles.parquet` (105.319 candles), `b0_targets_retrospective.parquet` (rótulos alinhados, nulos preservados), `session_coverage.csv` (216 contrato-pregões) e manifesto com hashes SHA-256. Fontes SQLite foram abertas como `mode=ro&immutable=1`; não foram alteradas.
- Universo efetivo: WING26/WINJ26 em jan-fev; WINJ26/WINM26 em mar-abr (WINJ até o vencimento); WINM26/WINQ26 em mai-jun (WINM até o vencimento). Apenas candles iniciados entre 09:00 e 17:59, em dias regulares da programação; nenhum candle sintético. Seis contrato-pregões ficaram sem fonte: WINM26 e WINQ26 em 13, 21 e 25/05. 210/216 sessões têm ao menos uma janela causal de 80%; 89.347 instantes de decisão passam no gate.
- 105.078/104.753/104.609 alvos B0 não nulos para 5/10/15m; 104.387 linhas têm as três escalas não nulas. Labels são retrospectivos. B4 não registra tempo de conhecimento nem intervalos informacionais individuais; não foi criado `label_known_at`. Por isso o artefato é base analítica/feature development, ainda não um snapshot pronto para treinamento causal. `trend_mean`, SIDEWAYS e `segment_end_time` foram excluídos.
- Sem indicadores técnicos ou imputação nesta etapa. Relatório de conteúdo/uso: `docs/base-win-parquet.md`; reprodução: `scripts/build_win_parquet.py` (somente leitura das fontes; saída não sobrescrita). Validação estrutural confirmou chaves únicas, correspondência de chaves entre candles e alvos, contratos/período conforme cronograma e exclusão de candles 18:00+. Não foram executados testes de modelos nem treinamento.

## Auditoria do gerador B0 e liberação dos alvos — 2026-11-23

- Inspecionados `rotulos/scripts/build_b4_experimental.py` e `generate_chart_b3_regime.py` do checkout BovDB local, sem modificá-lo. O B4 gera cada ativo/data separadamente, usa apenas candles dessa sessão entre 09:00 e 18:00 inclusive, agrega 5/10/15m, identifica sequências de pivôs e atribui cada classe até o pivô seguinte; depois do último, o alvo é nulo. `segment_end_time` é a fronteira de pivô, não sua confirmação.
- Os blobs dos dois arquivos no commit B4 registrado `7c224cd807041ba0384b908a97a2696bae754254` coincidem com o checkout atual `8b9ff1a8a59cea5e9437a16bcfef1f6adbeb0620`. Reexecução somente leitura do algoritmo atual em 216 contrato-pregões selecionados reproduziu 105.495 linhas por escala e todos os rótulos, fronteiras e tipos, sem chaves ausentes ou divergências. A hora B4 gerada em 13:33 UTC antecede a hora do commit às 13:50 UTC em 17 minutos; a identidade dos dois arquivos não resolve a proveniência do restante do ambiente nem vintages da fonte.
- Janela conservadora adotada: desde 09:00 até a conclusão/disponibilidade de todos os candles utilizados na sessão. O builder inclui o candle com início às 18:00; esse minuto só fecha às 18:01. Liberar qualquer uma das três escalas após a fonte declarar a sessão finalizada e o job B0 concluir; não usar alvos da sessão no treino intrassessão. Aplicar split e purge por sessão inteira para todos os contratos e tarefas. Máximo de distância entre a linha rotulada e `segment_end_time`: 77/129/203 min (5/10/15m), que não mede atraso de confirmação.
- O B4 não contém `label_known_at`, watermark de ingestão nem tempo de conclusão por sessão; o artefato foi gerado em lote em outubro de 2026. A liberação pós-sessão é uma hipótese de simulação, não uma observação histórica. Não foram inseridos horários inventados na base Parquet nem executado treino/teste. Evidência em `docs/auditoria-gerador-b0.md`; o relatório de disponibilidade foi atualizado.

## Etapa #10 — walk-forward e tracking concluídos — 2026-11-23

- Branch `feat/walk-forward-tracking`, HEAD `daecb0af7ee8f3e015abe31ce80786d2de3769ad`. O host Linux `ginfolab-maquinario` foi sincronizado; CUDA 12.8/PyTorch 2.11 estavam disponíveis (`torch.cuda.is_available() == True`), mas o baseline Logistic Regression usa CPU.
- O primeiro ensaio foi interrompido antes de publicar artefatos porque o bootstrap copiava repetidamente grandes tabelas de linhas. Implementado bootstrap equivalente somando contagens de confusão por sessão; teste compara o IC com reamostragem explícita. O snapshot tinha offset ISO 8601 básico (`-0300`), válido, mas recusado pelo validador; regex agora aceita formatos básico e estendido, mantendo obrigatoriedade do fuso explícito.
- Testes no Linux: `29 passed`, quatro avisos de depreciação NumPy preexistentes no pipeline de preparação; Ruff passou. Execução `logreg`, seed 42 concluiu em 8,90 s e gerou `/home/ginfolab/EnsembleLearning/results/EXP_F776BE93EB` (3,61 MB), 174.189 previsões, 12 checkpoints (4 folds × 3 horizontes), métricas, configuração e manifesto. SHA-256 da fonte: `410ccbf212204b94d4705b83ec6813974e0bd2460a26deaa4aec84fed1826219`.
- Fold01/02/03 produzem previsões OOF de fevereiro/ março/abril; fold04 é validação externa de maio, agora separada das métricas agregadas OOF. Previsões terminam em 2026-05-29; assert de integridade confirmou três escalas, quatro folds, chave de amostra sem duplicatas e `test_june_accessed=false`. Junho não foi lido pelo runner nem avaliado.
- Métricas calculadas incluem MCC provisório principal, Accuracy, Balanced Accuracy, medidas por classe e Macro-F1, ROC-AUC, Average Precision, Brier, Log Loss, ECE 10 bins, matriz de confusão e IC diagnóstico de MCC por bootstrap de sessões. Exemplos de MCC (OOF fev–abr / validação maio): 5m 0,525/0,526; 10m 0,476/0,493; 15m 0,464/0,465. São resultados exploratórios do baseline; não demonstram melhoria nem justificam seleção final.
- Pendências antes de comparação confirmatória: calibração, métricas por regime, selective risk/coverage/AURC, diferenças pareadas e ajuste por múltiplas comparações, geração automática das figuras e decisão congelada de métricas. Early stopping e busca de hiperparâmetros não foram necessários para Logistic Regression; serão definidos por modelo nas próximas etapas.
- O artefato fica somente no Linux e em `results/` ignorado; nenhum dado privado, checkpoint ou previsão foi adicionado ao Git. Um ensaio anterior com métricas OOF e maio agrupadas foi preservado imutavelmente como `EXP_BF7ED064C5`, mas substituído pela execução `EXP_F776BE93EB`, que reporta esses conjuntos separadamente. O diretório temporário incompleto da tentativa lenta foi removido após conferir o caminho.
- Próximo: abrir/revisar PR da Etapa #10; depois iniciar Etapa #11 usando este contrato de previsão/artefatos. Não executar junho até congelar o protocolo final após Etapas #10–#12.

## Otimização e auditoria da Etapa #11 — 2026-11-23

- Treinamento experimental com dados continua pausado. Branch local: `feat/neural-training-stage11`, com a correção do CI no commit mais recente. No início desta investigação, a branch remota ainda apontava para `77e47fd`; o clone Linux continha a implementação em alterações não commitadas sobre essa base. O arquivo `environment-linux.freeze.txt` não rastreado foi preservado.
- Implementado: CUDA obrigatório por padrão na API/CLI (`--device cpu` explícito para testes), AMP configurável (`fp32`, `bf16`, `fp16` com GradScaler), AdamW fused automático em CUDA, TF32 opcional, DataLoader com `num_workers`, pinning automático em CUDA e cópias non-blocking, `torch.compile` opcional com pré-checagem de compilador. Batch size permanece configurável. O padrão científico é FP32, algoritmos determinísticos, zero workers, TF32 desligado e sem compile.
- Corrigido o manifesto de split para registrar `fit_start`/`fit_end` depois da purga interna; teste cronológico agora verifica o subconjunto real usado para ajustar pesos, não o limite externo do fold.
- Criados/atualizados `docs/roadmap.md`, `docs/protocol.md` e `docs/implementation.md`. `docs/roadmap.md` estava ausente antes desta tarefa. Auditoria: B0 é alvo retrospectivo por escala, não retorno exatamente em t+h; features são apenas `x_`; Independent treina um modelo por horizonte; MTL usa três saídas. Fold01–03 são OOF fev–abr, fold04 valida maio, junho permanece bloqueado. Executor final de junho, ensembles, boosting integrado, comparação estatística pareada e DAME seguem pendentes.
- Teste Linux direcionado após alterações: Ruff dos arquivos tocados passou; suíte total final: 48 testes passaram, 8 avisos de depreciação preexistentes. Ruff no repositório inteiro ainda retorna 16 achados em scripts históricos não tocados; não foram corrigidos aqui.
- CI no commit remoto anterior `77e47fd` falhou nos 8 casos parametrizados do treino neural somente porque o teste comparava `train_end` externo com o início da validação interna. Treino e artefatos completaram; a falha foi a asserção temporal. O teste e o sumário foram corrigidos para registrar/validar `fit_end` após a purga interna. A branch remota aguarda nova execução após push do commit local.
- RTX 5060 Ti confirmou CUDA. Smoke sintético do treinador concluiu FP32 e BF16+TF32+2 workers, ambos com 264 probabilidades finitas e `test_june_accessed=false`; 1,916 s e 2,144 s. FP16+GradScaler também concluiu com 264 probabilidades finitas em 2,433 s. São testes pequenos, não benchmark de throughput; não evidenciam aceleração e BF16/FP16 foram mais lentos neste fixture. AdamW fused foi utilizado.
- `torch.compile` falhou inicialmente porque o host não tem `cc` nem `gcc` e Triton não consegue compilar o backend. A opção agora falha com mensagem clara antes de iniciar a execução. Manter desligada até instalar e validar toolchain C no host.
- Adicionado `scripts/benchmark_neural_gpu.py`, que gera CSV/manifesto únicos sob `results/gpu-benchmarks/` usando somente tensores sintéticos. Matriz repetida na RTX 5060 Ti cobriu quatro arquiteturas, batches 128/256/512, FP32/BF16/FP16, TF32 e AdamW fused/unfused; outputs completos no Linux: `gpu-bench-20261123T165833Z-3183db0c`. Nos casos medidos, fused ficou cerca de 1,3–1,5× acima do unfused; BF16/FP16 tiveram throughput inferior ao FP32, TF32 ficou quase igual. Batch 512 aumentou samples/s, mas não foi adotado por alterar o regime de otimização.
- O benchmark do loader original mostrou CPU como gargalo: zero workers ~93,7k amostras/s, contra ~74,7k (2) e ~74,9k (4). `_WindowDataset` foi alterado para materializar janelas vetorizadas e reutilizá-las; teste cobre valores e máscara de lacunas. Nova medição: zero workers ~355k/s, 2 workers ~122k/s, 4 ~107k/s, artefato `gpu-bench-20261123T170153Z-35065d01`. O custo aumenta RAM em N×60×(features+mask)×4 bytes; o sumário grava bytes materializados por fold.
- Próximo: verificar os limites de RAM no snapshot real de desenvolvimento, comparar previsões/métricas de pipeline FP32 com e sem otimizações autorizadas somente em dados até maio, e escolher perfil após protocolo/tolerâncias. Não executar o holdout de junho. Os microbenchmarks sintéticos não são resultados de treinamento BovDB nem justificam ganho preditivo.

## Pareamento da Etapa 11 — investigação

- CI do commit aaf37ef concluído com sucesso no run 45231694334, incluindo o job neural.
- O runner clássico usa validate_frame e recebe apenas linhas rotuladas; o neural usa validate_sequence_frame e mantém candles sem rótulo para compor janelas. A regra de 60 minutos e 48 candles exige o contexto completo em ambos; filtrar o snapshot clássico antes de formar janelas contaria incorretamente os candles.
- Pendentes: adaptar runner clássico ao contexto completo, registrar motivos de exclusão, implementar comparação pela interseção de chaves e checagem de y_true, testes e CI; documentar early stopping e eventual refit. Não iniciar treino real ou Etapa 12 antes da validação do pareamento.

## Pareamento Etapa 11 — implementação em andamento

- O runner clássico agora recebe o contexto completo, usa janelas causais comuns 60/48 e registra coverage.csv; rótulos ainda indisponíveis são anulados sem descartar candles de contexto. Neural também preserva contexto na purga interna e registra cobertura. A comparação por interseção valida chaves únicas e igualdade de y_true; ensemble-pair grava métricas e previsões pareadas. Refit após early stopping ainda não implementado; diferença documentada.
- Em cópia isolada no Linux, suíte completa passou: 50 testes, 12 avisos e Ruff aprovado; inclui 8 combinações neurais e pareamento sintético clássico versus neural. Os resultados antigos do clássico usaram outra população e não devem ser comparados como pareados.
- Checkout Linux original preservado. Snapshot de contexto completo ainda não foi localizado; criar a extração limitada a janeiro–maio antes do primeiro treino real. CI remoto para estas alterações, PR e treino real ainda pendentes.

## Pareamento e primeira execução real — 2026-11-23

- PR #10 aberto em rascunho; CI do commit 6450d0e passou em pytest e neural. Extração limitada até maio no Linux: 88.097 candles, quatro contratos, 183 contrato-pregões; snapshot completo hash SHA-256 a3c9ea7ff2d9fe9c103a06a5ff211e41ebccb1ce081fe46c8f55e6e70bc2ca91. Disponibilidade dos rótulos pós-sessão permanece simulada.
- Primeiro treino real: EXP_STAGE11_MLP_INDEPENDENT_42, GPU RTX 5060 Ti, FP32, seed 42, até 5 épocas e paciência 2, batch 256, 12 ajustes nos 4 folds, duração registrada 38,59 s. Nenhum dado de junho foi consultado pelo runner. Baseline EXP_STAGE11_PAIR_CLASSICAL_42 e neural geraram 170.100 previsões cada; interseção contém 170.100, chaves únicas e classes iguais. Comparação em PAIR_STAGE11_LOGREG_MLP_42.
- Lote Linux iniciado no worktree isolado ensemble-stage11-run: demais 15 combinações de MLP/CNN/LSTM/GRU, Independent/MTL e seeds 42/43, com o mesmo orçamento inicial. Está em execução; não presumir conclusão. A seleção científica final e treino de ensembles continuam pendentes.

- Revisão adicional: fit_start/fit_end agora derivam das âncoras efetivamente usadas, inclusive quando a purga remove todos os rótulos de uma sessão que continua como contexto. Teste de fronteira confirma que label_known_at igual ao primeiro instante da validação é excluído; 14 testes direcionados e Ruff passaram no Linux. Os experimentos do lote em curso usam o commit 6450d0e anterior a esse ajuste de relato; conferir os limites antes de reutilizar seus manifestos.

## Correção de pareamento e refit neural — 2026-11-23

- A `main` já contém o PR #10. Para não misturar a auditoria exploratória da Etapa #12, esta correção está isolada na branch `fix/neural-pairing-refit`, criada de `origin/main` (`a4cd889`).
- Implementado no comparador o requisito de população idêntica por `instrument`, `session_date`, `decision_time`, `scale` e `fold`; qualquer chave presente só de um lado agora causa erro, assim como duplicatas, timestamps sem fuso ou discordância de `y_true`. Testes sintéticos cobrem população incompleta e chave de fronteira ausente.
- Confirmado por inspeção: runner clássico e neural constroem âncoras com `build_causal_windows`, 60 minutos, mínimo de 48 candles, decisão desde 10:00 e os três alvos B0. Ambos registram cobertura por partição com contexto, alvos faltantes, decisões antes do horário, insuficiência de janela e aceitas.
- Implementado refit neural padrão: early stopping escolhe apenas o número de épocas na validação interna cronológica/purgeada; um modelo reinicializado é treinado nesse número de épocas no bloco de treino completo já purgado antes do OOF. Validação e OOF não entram no ajuste. Manifesto/sumário registram âncoras, limites, tempo e fase; checkpoints de seleção e refit são distintos. CLI permite desativar apenas explicitamente com `--no-refit-after-early-stopping`.
- Validação local até aqui: `compileall`, Ruff nos arquivos alterados e `git diff --check` passaram. Os testes Python locais não coletaram `ensemble_learning`/PyTorch no interpretador Windows; o CI remoto e a suíte Linux ainda não foram executados para esta correção. Nenhuma nova execução de treinamento foi iniciada e junho não foi aberto.
- Próximo: concluir testes direcionados no host Linux, confirmar job neural e suíte completa no CI, abrir PR corretivo e, após CI verde, executar novamente as configurações necessárias no snapshot Jan–Mai; manter as 16 execuções anteriores como exploratórias sem refit.

## Matriz Stage 11 pós-refit e avanço Stage 12 — 2026-11-23

- PR #11 foi integrado em main no commit `6fa1ea6555d6cb7078e29663ad8fa8d184be28f3`; suíte Linux 53/53 e CI pytest/neural verde. A comparação agora falha para populações parciais. Treino neural seleciona época na validação interna purgeada e reajusta do zero em todo bloco do fold disponível antes do OOF.
- Foram concluídos 16 treinos (MLP/CNN1D/LSTM/GRU × Independent/MTL × seeds 42/43) na RTX 5060 Ti, FP32, batch 256, máximo cinco épocas/paciência dois, snapshot Jan–Mai SHA-256 `a3c9ea7ff2d9fe9c103a06a5ff211e41ebccb1ce081fe46c8f55e6e70bc2ca91`. Cada execução gerou 170.100 previsões; todas tiveram igualdade exata de chaves e `y_true` com o baseline. June not accessed.
- A auditoria recalculou MCC e métricas complementares, além de ICs de diferenças por bootstrap pareado de sessões (5.000 reamostragens). São 128 ajustes, 362,1 s somados em `fit_seconds` (150,1 s refit). Duas seeds e 192 contrastes sem correção de multiplicidade limitam a evidência; nenhum vencedor global foi selecionado. Resultados em `reports/stage12/refit-2026-11-23/`; previsões/checkpoints permanecem no Linux.
- Testes do auditor Linux: `2 passed`; Ruff passou. Iniciada a Etapa #12: próximo implementar ensembles usando somente previsões OOF de fevereiro–abril para ajuste, com maio separado para validação de desenvolvimento. Junho não foi acessado.

## Etapa #12 — ensembles e pareamento — 2026-11-23

- Checkout isolado `C:\Users\User\EnsembleLearning-stage12`, branch `feat/stage12-ensembles`, baseado na main que contém PR #11; um commit local anterior preserva a auditoria Stage 11 pós-refit. Implementados módulos e testes para Voting/Seed Ensemble, Block Bagging temporal e Stacking OOF cronológico. O PR da Etapa #12 ainda não foi aberto.
- Voting/Seed Ensemble agrega igualmente as seeds 42/43 e oito configurações (MLP/CNN/LSTM/GRU × Independent/MTL). A execução `EXP_STAGE12_AVERAGING_MEMBERAUDIT_20261123` cobre 170.100 previsões por ensemble. OOF: MCC 0,5226/0,4764/0,4657 nas escalas 5/10/15m; maio: 0,5269/0,5002/0,4578. ICs de diferença contra LR incluem zero em todas as células.
- Stacking usa regressão logística por escala, treinada apenas em folds anteriores: fold01→fold02; folds01–02→fold03; folds01–03→maio. Não produz fold01. Tem 132.192 previsões de março a maio. Todos os ICs de MCC contra LR e soft voting incluem zero. Maio não entrou no ajuste do meta-modelo; junho não foi acessado.
- Block Bagging usa LR, 10 membros, blocos móveis de 5 sessões e seed base 42. A execução V2 `EXP_STAGE12_BLOCKBAG_LOGREG_B5_M10_V2_20261123` encerrou no host Linux: 170.100 previsões agregadas, 1.701.000 de membros, 98,31 s de parede e 64,93 s somados de ajuste. Pareamento integral confirmado no manifesto; OOF/maio têm 44.702/11.998 linhas por escala. Dois de seis ICs de maio contra LR excluem zero em sentidos opostos; 12 contrastes sem ajuste de multiplicidade impedem inferir ganho geral.
- Artefatos agregados copiados para `reports/stage12/{averaging,block-bagging,stacking}-2026-11-23/`. Previsões completas e por membro permanecem no Linux e não são versionadas. Conexão recuperada pelo IP Tailscale `100.107.190.8`, chave já fixada em `known_hosts`; host confirmou `ginfolab-maquinario`.
- Limitações: todos os resultados são exploratórios; ICs por bootstrap de sessão (5.000) sem correção de multiplicidade. OOF do stacking cobre março–abril, maio é validação; junho está intocado. DAME continua condicional a evidência e análise de novidade, sem implementação ou alegação de superioridade.
- Validação Linux no worktree temporário: `62 passed, 16 warnings` em 15,95 s; avisos são de depreciação de `Timedelta` em código/teste preexistente. Ruff nos arquivos Stage 12 passou. O teste Windows não coletou por falta das dependências instaladas; não é usado como validação.
- Commit `3c184fc` foi enviado à branch `feat/stage12-ensembles`; PR #12 aberto: https://github.com/dreyvinixz/EnsembleLearning/pull/12. Os jobs `pytest` e `neural` passaram em ambos os workflows de push/PR (runs 45250818172 e 45250857481). PR aguarda revisão; não foi feito merge.
- Próximos passos: revisar o PR e, após aprovação, integrar Stage 12. Treinamento final/teste de junho não faz parte desta etapa.

## Diagnósticos Stage 12.1 — figuras MCC, acurácia e curvas neurais — 2026-11-23

- O PR #12 da Etapa #12 foi integrado remotamente em `origin/main` no commit `528b74f090cbbba0c8cfeb0b850d7c29a920deb2`. Esta investigação está isolada no worktree `C:\Users\User\EnsembleLearning-stage12.1`, branch `research/stage12.1-diagnostics`, baseado nesse commit; não alterar os outros checkouts.
- A conexão SSH com o host Linux `ginfolab-maquinario` foi confirmada via Tailscale IP fixado `100.107.190.8`. Do host foram exportados apenas históricos agregados e hashes das 16 execuções `EXP_STAGE11_REFIT_*`; previsões e checkpoints não foram copiados. Snapshot BovDB Jan–Mai SHA-256 `a3c9ea7ff2d9fe9c103a06a5ff211e41ebccb1ce081fe46c8f55e6e70bc2ca91`; junho não foi consultado.
- Geradas e inspecionadas figuras PNG/PDF para curvas de loss/MCC/acurácia interna e comparações de MCC/acurácia de MLP, CNN1D, LSTM, GRU (Independent/MTL) e Logistic Regression em `figures/stage12-diagnostics-2026-11-23-v4/`. Essa pasta também contém gráfico de diversidade e Δ MCC/accuracy de combinações pareadas com LR.
- A auditoria de complementaridade validou manifestos e snapshot para 28 fontes (16 redes com seeds individuais, oito seed ensembles, LR, Voting, Block Bagging, Stacking). Produziu 3.321 registros agregados, com chaves completas e `y_true` idêntico em cada par/período/escala. CSV e manifestos em `reports/stage12/diagnostics/`; resumo neural MCC/acurácia em `neural_metrics_summary_v4.csv`; interpretação e reprodução em `REPORT.md`. Nenhuma previsão linha a linha foi copiada do Linux.
- No teste descritivo, LR e Block Bagging têm correlação de probabilidades 0,9982–0,9998; Voting 0,9410–0,9604; Stacking 0,9209–0,9473. As médias das probabilidades não mostram ganho estável de MCC/acurácia; trata-se de busca exploratória entre milhares de contrastes, sem IC ou ajuste de multiplicidade. Não sustenta superioridade nem DAME.
- Achados descritivos: LR permanece competitiva; em maio os maiores MCC neurais variam por escala (GRU MTL 5m 0,5310; GRU Independent 10m 0,4981; LSTM Independent 15m 0,4666). Curvas agregadas estabilizam loss de validação por volta das épocas 3–4; 46/64 escolhas de época por run-fold são 4 ou 5. O teto de cinco épocas pode limitar alguns ajustes, mas não prova subtreinamento. LR e redes não diferem apenas pela arquitetura: LR consome features tabulares por instante e as redes recebem janelas causais de 60 minutos com máscara.
- Limitações: duas seeds, resultados descritivos, sem IC neural nessas figuras nem inferência de significância; OOF neural fev–abr não é a mesma população OOF mar–abr do stacking. Nenhuma conclusão sobre rentabilidade, superioridade ou benefício confirmatório de MTL. Não executar junho.
- Validação deste incremento: 4 testes direcionados passaram com pytest em diretório temporário dentro do workspace; Ruff e `py_compile` passaram. O pytest inicialmente não conseguiu criar a pasta padrão em `%LOCALAPPDATA%\Temp`; `--basetemp=.pytest-stage12-diagnostics` resolveu. Figuras geradas localmente com pandas/matplotlib e inspecionadas. Ainda faltam concluir o relatório integral Stage 12.1, atualizar o protocolo de otimização, investigar ablações e preparar benchmark Stage 13. Nada foi commitado ou enviado.

## Figuras MCC e acurácia Stage 12 — 2026-11-23

- A pedido do usuário, geradas figuras de MCC e acurácia para Logistic Regression, Voting, Block Bagging e Stacking, com intervalos percentis de 95% por bootstrap de sessões (5.000 reamostragens). OOF usa somente março–abril (42 sessões, n=32.066 por escala), para manter Stacking e os demais métodos na mesma população; maio é separado (17 sessões, n=11.998 por escala).
- `scripts/summarize_stage12_common_metrics.py` lê as previsões no Linux, exige igualdade exata de chaves e `y_true` e salva apenas métricas agregadas e hashes. `scripts/plot_stage12_metrics.py` gera PNG/PDF vetoriais; `matplotlib` foi adicionado como dependência opcional `plots`.
- Figuras em `figures/stage12-{mcc,accuracy}-2026-11-23.{png,pdf}`; dados/manifesto/descrição em `reports/stage12/paired-metrics-2026-11-23/`. As duas imagens foram inspecionadas; junho não foi consultado. ICs de métrica são marginais e não substituem os contrastes pareados já reportados.
- Commit `73c83db` adicionou figuras, scripts, CSV agregado, manifesto e instruções ao PR #12. Ruff e `compileall` nos scripts passaram; os jobs `pytest`/`neural` passaram nos workflows 45253196012 e 45253207732. PR continua aberto para revisão, sem merge.

## Continuação da Etapa 12.1 — ablações, orçamento e auditoria — 2026-11-23

- Revalidado o objetivo em `C:\Users\User\.codex\attachments\c6d8f80c-f73e-41c5-8017-cc62a746d09c\goal-objective.md`. Worktree atual é `C:\Users\User\EnsembleLearning-stage12.1`, branch `research/stage12.1-diagnostics`, base `528b74f` (merge Stage 12 em `origin/main`). Não houve commit ou push.
- O pedido das figuras MCC e acurácia está atendido em `figures/stage12-diagnostics-2026-11-23-v4/`, com PNG/PDF e relatório `reports/stage12/diagnostics/REPORT.md`.
- Implementado `scripts/run_feature_group_ablation.py`: cria baseline completo, cada grupo isolado e variantes full-minus-one; usa walk-forward existente, hashes, resultados imutáveis e recusa períodos além de maio. Taxonomia atual cobre exatamente as 21 features: returns 5, candle/price shape 4, volatility 4, trend_vs_sma 4 e volume_activity 4. Testes asseguram classificação exaustiva/disjunta e igualdade de elegibilidade. Nenhuma ablação real foi executada.
- Uma regressão sintética revelou que `build_causal_windows` fazia aritmética em ns sobre inteiros de timestamps que podem estar em us. `sequences.py` agora normaliza explicitamente para `datetime64[ns]`; teste dedicado verifica unidades em microssegundos. Isso explica janelas vazias/incompletas sob tal resolução, mas não demonstra que afetou os treinos Linux anteriores; verificar os tipos/versão de pandas do host antes de reutilizar essas execuções.
- Implementado `scripts/paired_session_max_t.py`: compara previsões de arquivos por método, valida chaves e `y_true`, reamostra pregões mantendo contratos juntos e calcula intervalos simultâneos max-T para MCC/acurácia por período × escala. O método ainda não rodou nos resultados Linux e não altera as estimativas Stage 12 já publicadas.
- Adicionados `docs/experimental-budget-stage12.1.md` (fases progressivas de GPU e critérios de avanço) e `docs/stage13-external-benchmarks.md` (triagem CRAFT, LOBCAST, TLOB, adequação de tarefa e licenças). Atualizados `REPORT.md`, `docs/implementation.md` e `docs/roadmap.md` para corrigir estados antigos de Stage 12 e explicitar resultados exploratórios e lacunas.
- Fontes oficiais consultadas para benchmark: CRAFT arXiv/repositório, LOBCAST Springer/repositório e TLOB arXiv/repositório upstream dos autores. Licença MIT de TLOB confirmada; licenças dos repositórios CRAFT e LOBCAST não estavam visíveis na listagem consultada. Nada foi clonado nem executado.
- A conexão com `ginfolab-maquinario` não foi restabelecida neste checkout: `C:\Users\User\.ssh\config` não possui alias para o host, e a tentativa de SSH falhou na verificação da chave. O agente SSH também não está ativo. Não contornar a verificação de host; o próximo treino GPU aguarda restaurar a configuração legítima de host/chave.
- Validação local: `14 passed` em `test_sequences.py`, `test_feature_group_ablation.py`, `test_paired_session_max_t.py` e `test_stage12_diagnostics.py`; Ruff e `py_compile` passaram nos arquivos novos/alterados e `git diff --check` passou. `test_pairing.py` não coletou porque o Python Windows não tem `scikit-learn`; suíte completa e execução Linux ainda pendentes.
- Próximos passos: (1) obter conectividade SSH válida ao host e confirmar o snapshot e versões sem consultar junho; (2) executar o primeiro ablation Logistic Regression e comparar métricas por sessão na população pareada; (3) executar orçamento estendido inicialmente para GRU MTL e LSTM Independent; (4) preparar contrastes com Holm após pré-especificar a família; (5) fazer revisão final, testes Linux/CI e PR único. Não alterar `main` nem acessar junho.
## Revisão de universo WIN mensal v1 — 2026-11-23

- O responsável fixou um contrato por mês: WING26 (jan), WINJ26 (fev), WINJ26 (mar), WINM26 (abr), WINM26 (mai), WINQ26 (jun), sem substituição intramensal. `scripts/selecionar-win-contrato-mensal.py` registra ranking anterior, gate de cobertura 25% e vigência integral. Janeiro é uma decisão manual explícita; cobertura de dezembro não está no snapshot local e não foi possível verificar o gate nesse mês. A disponibilidade real do vintage continua não demonstrada.
- Base nova local gerada somente até 31/05/2026: 100 pregões agendados, 51.058 candles/targets, 21 features, três rótulos B0; 44.925 âncoras conjuntas com 60m/48 e três alvos. Três pregões de maio (13, 21, 25) não têm candles. CSV e Parquet estão ignorados pelo Git; hashes/manifests e métricas agregadas em `reports/win_single_contract_v1/`. Junho não foi consultado para a base.
- Preservada a figura histórica `contratos-win-selecao25-janela80-2026.png` e gerada nova `contratos-win-contrato-mensal-v1.png`/PDF. A figura inclui cobertura WINQ26 de junho existente na fonte de cobertura visual (21 dias com janela); isso não inclui junho no snapshot. O comparativo antigo/novo mede apenas população: 63.517 → 44.925 âncoras conjuntas (-29,3%), sem comparar métricas de modelo.
- Baselines, Independent, MTL e métodos Stage 12 já existentes devem ser reexecutados sobre a nova população; nenhum modelo foi treinado. Ressalvas de disponibilidade de B0/vintage e plano em `docs/relatorio-protocolo-win-mensal-v1.md`.

## Auditoria de reexecução mensal — 2026-11-30

- Checkout local `audit/win-monthly-rerun`, baseado em `ad82d6d5409f1f011db8fc8c13f268ceb20476fe`; alterações desta auditoria ainda não commitadas. Preservadas branches e alterações preexistentes no Linux. O relatório e os comandos não executados estão em `docs/auditoria-reexecucao-win-mensal-2026-11-30.md`.
- CSV local e cópia isolada Linux conferidos com SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`: 51.058 linhas, 21 features, três B0 e 44.925 âncoras. Script `scripts/audit_monthly_rerun.py` conferiu datas, roster jan–mai, isolamento de todas as janelas e fronteiras de folds externos e internos. Não há dados de junho no CSV; não foram consultados bancos ou executados treinos.
- Linux RTX 5060 Ti: CUDA disponível e multiplicação testada; `pip check` sem conflitos; checkout extraído isoladamente do commit passou 76 testes, 2 skips, 20 avisos e Ruff `src tests`. Snapshot e extração permanecem em `/tmp/ensemble-monthly-audit-3HEopt1p`; não é checkout Git e não deve produzir manifestos finais. Validação depende da hipótese simulada de liberação B0 pós-sessão, não de confirmação histórica.
- Próximo passo após revisão da auditoria: preparar checkout Git isolado com esta auditoria, revalidar hash e usar comandos documentados para LR seed 42 e matriz neural seeds 42/43, sem sobrescrever resultados. Parear chaves e classes antes de comparar; não usar junho nem expandir para DAME.
- Continuação: o commit preexistente `117c817` da branch de auditoria contém TAR temporário e remoções de artefatos históricos de teste. A branch experimental `research/win-monthly-baselines-v1` parte de `ad82d6d` e incorpora seletivamente apenas a documentação e o script da auditoria, preservando os artefatos do commit-base; a branch preexistente não foi reescrita. Teste direcionado verifica rejeição de CSV com hash divergente. Não incluir TAR, snapshots, bancos ou diretórios temporários no novo commit.
- Testes locais no checkout da PR: 53 passed, 5 skipped; `ruff check src tests` passou após corrigir três violações em dois testes existentes. `ruff check .` ainda encontra 17 avisos em scripts históricos fora de `src/tests`. Hashes de dataset, manifestos, roster e figura conferidos. PR #13 está aberto sobre `origin/main`; os dois workflows pytest/neural passaram no commit `a71ec23`. Não fazer merge sem aprovação.

## Resultados da reexecução WIN mensal v1

**Investigação aberta:** revisão posterior identificou inconsistência entre a
normalização do refit e da inferência externa. As métricas neurais históricas
abaixo estão sob suspeita e não devem ser usadas para seleção até recuperação
e validação. A correção do runner está em andamento; não confundir essa falha
de pré-processamento com prova de vazamento de dados.

Em inspeção somente leitura no Linux, os 16 experimentos mensais e 16 legados
pós-refit têm, respectivamente, 12 checkpoints `refit_best` por execução
Independent e 4 por execução MTL; todos os checkpoints inspecionados possuem
um campo `normalizer` não vazio. Isso não verifica sua correspondência com as
previsões originais nem a compatibilidade dos demais metadados. O teste
sintético de regressão falhou no modo refit no código original (sem refit
passou) e ambos passaram com a correção local. A recuperação e seu inventário
detalhado continuam pendentes.
Os commits registrados nos manifestos mensais (`201e09d`) e legados
(`6fa1ea6`) foram inspecionados no Git: ambos constroem o dataset de previsão
com `normalizer` interno. Para execuções com refit comprovado, essa é evidência
do caminho defeituoso, não apenas associação por arquitetura. O impacto por
execução ainda depende de recuperar e comparar as probabilidades.
Inventário agregado em `/tmp/ensemble-normalizer-test-v1/inventory.csv`:
32 execuções, 256 checkpoints (128 por hash de snapshot), todos com campo de
normalizador presente e `test_june_accessed=false` no manifesto. Contagens por
execução: 16 × 12 Independent e 16 × 4 MTL. A contagem e presença não validam
os valores dos normalizadores nem a reprodução das previsões.
Recuperação piloto MLP seed 42: Independent e MTL reproduziram as previsões
originais com erro máximo 0,0; reexecuções corrigidas completas coincidiram com
as probabilidades corrigidas recuperadas em 105.297 chaves cada, erro máximo
0,0. Tolerância definida antes da reprodução: 1e-5. Referências em
`/tmp/ensemble-normalizer-test-v1/reference-runs/` não têm commit Git por
serem executadas em cópia isolada; SHA-256 do `neural_training.py` usado é
`652ad4a501d960bec0a83e266d2c835321a8524814d9d5f67e152a4bbfe9d340`, igual
ao arquivo local no momento da verificação. Script de recuperação SHA-256
`7464dd66a077ea5de8436ff9fe5c218acf99e511c8503bb2514f90f2e0f2e5d9`.
Faltam testes adicionais e validação por execução antes de tratar a matriz
completa como recuperada.
O lote de recuperação mensal parou em `EXP_313E6B5DA9` (LSTM Independent,
seed 43): erro máximo de reprodução antiga `0.0004646778106689453`, acima da
tolerância prévia `1e-5`. Quatro execuções anteriores ao erro têm saídas em
`/home/ginfolab/ensemble-monthly-v1-ZC7osGrG/repo/results/monthly-v1-normalizer-corrected/`;
nenhuma conclusão de validade global. Não prosseguir com o lote ou métricas
corrigidas até investigar determinismo, versões, configuração de hardware e
identidade dos checkpoints. Preservar todas as saídas e fontes existentes.
A repetição após aplicar ao script de recuperação `_seed`, cuDNN determinístico
e configuração TF32 registrada no experimento reproduziu a execução LSTM
Independent seed 43 com erro máximo 0,0. Isso aponta para a diferença de
configuração de inferência como causa da falha observada; a tolerância 1e-5
não foi alterada. A execução bem-sucedida está em
`/tmp/ensemble-normalizer-test-v1/retry-deterministic-lstm43/`.

- Na branch `research/win-monthly-baselines-v1` foram executados cinco baselines e 16 redes (MLP/CNN1D/LSTM/GRU × Independent/MTL × seeds 42/43). Cada método tem 105.297 previsões; auditoria das 21 fontes confirmou as mesmas chaves e `y_true` nas âncoras esperadas e `test_june_accessed=false` em todos os manifestos. Snapshot SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`.
- Baselines: Majority 5,14 s; Logistic Regression 9,96 s; Random Forest 67,65 s; HistGradientBoosting 6,88 s; XGBoost 7,30 s. LR reproduz seed/configuração histórica; demais usam parâmetros fixos documentados em `docs/plano-baselines-win-mensal-v1.md`; sem busca em maio/junho.
- Max-T pareado por sessão, 5.000 draws seed 42, 21 métodos por família: `results/monthly-v1/paired/max-t.csv` e manifesto no Linux. Tabelas/figuras em `results/monthly-v1/summary-v2/` incluem MCC, accuracy e curvas internas. Resumo das redes é média descritiva das duas seeds; resultados OOF fev–abr são separados de validação maio.

### Correção do normalizador e estado de aceitação — 2026-11-30

- Corrigido o pré-processamento de inferência: o refit usa o normalizador
  ajustado no bloco completo permitido; sem refit, usa o normalizador do treino
  interno. Checkpoints agora validam ordem de features, parâmetros numéricos e
  hash determinístico. Testes de regressão cobrem os dois modos e a divergência
  entre normalizadores em fixture sintética.
- Inventário verificável: 32 execuções (16 mensais e 16 legadas), 256
  checkpoints refit; 128 checkpoints mensais foram recuperados por inferência
  em 16 runs, sem treinamento. A reprodução das probabilidades antigas teve
  erro máximo 0, as chaves e `y_true` coincidiram e cada execução corrigida
  contém 105.297 previsões. Resultados originais não foram sobrescritos.
- Auditoria quantitativa: 96 contrastes pareados run×horizonte×partição,
  bootstrap por sessão com 5.000 amostras (seed 42) e ajuste de Holm. As
  variações de MCC foram mistas; não há evidência de melhora geral. Um contraste
  isolado sobreviveu Holm, conforme detalhado em
  `reports/monthly-v1-corrected/REPORT.md`.
- Testes reais de invariância temporal do gerador de features passaram. O gate
  agregado de ausência de leakage permanece `NOT_EVALUATED`, pois a
  disponibilidade histórica dos rótulos B0 às 18:02 não foi observada; não
  apresentar a hipótese simulada como fato.
- Fase 11 ainda parcial: faltam métricas diagnósticas internas por época para
  curvas válidas, paired max-T corrigido, atualização da comparação legado-
  mensal e confirmação do CI remoto depois do push. Diagnósticos de checkpoints
  não substituem curvas por época. A suíte isolada Linux passou (`91 passed`,
  54 avisos de depreciação); Ruff nos arquivos ativos/alterados, compileall e
  `git diff --check` passaram. Varredura de todos os scripts históricos tem 17
  apontamentos em arquivos não alterados.
- Agregados e figuras locais em `reports/monthly-v1-corrected/` e
  `figures/monthly-v1-corrected/`; checkpoints e previsões individuais não
  foram copiados para o repositório. Os diretórios de resultados do servidor
  original e da recuperação permanecem separados. Nenhum dado de junho foi
  consultado; sem DAME e sem merge.
- Documentação canônica atualizada em README, protocolo, implementação,
  roadmap, handoff e novos documentos de pré-validação/correção neural.
- Commits desta rodada: `cdfcae9` (normalização e regressão), `b92c262`
  (recuperação e auditorias), `4c3b84a` (relatórios, figuras e documentação).
  Registro adicional de publicação em `6c47a5f`. A branch foi publicada até
  esse SHA; a API de status combinado retornou `statuses: []` e não foi aberto
  PR, então não há CI remoto reportado. Continuar mantendo abertas as
  pendências de evidência descritas acima.
- Comparação LR legado vs mensal: previsões completas 170.100 vs 105.297; 105.297 chaves comuns, 61,9% do legado e 100% da população mensal; `y_true` igual na interseção. MCC comum legado→mensal: 5m 0,5240→0,5134; 10m 0,4783→0,4513; 15m 0,4587→0,4274. Artefatos `legacy-comparison/` no Linux. Métricas das populações completas mantidas distintas; não interpretar a diferença como efeito causal isolado do protocolo.
- Estes são resultados exploratórios de classificação B0. A disponibilidade pós-sessão é simulada e não observada historicamente; não há inferência de PnL nem evidência confirmatória. Junho segue bloqueado; DAME e benchmarks externos não foram executados.
- Validação final local: 21 testes direcionados passaram; Ruff nos quatro scripts novos e dois testes passou. Linux `pip check` está limpo. `summary-v2/` contém tabelas e PNG/PDF (MCC, accuracy, curvas internas); `legacy-comparison/` contém interseção e métricas completas/comuns. Os manifests e hashes dos artefatos estão ao lado dos resultados no host.
- Os scripts `validate_monthly_predictions.py`, `summarize_monthly_v1.py` e `compare_legacy_monthly.py`, mais o teste de divergência de rótulo, foram adicionados nesta branch. Diretórios `.pytest-*` locais permanecem apenas no workspace não rastreado e não entram no commit.


## Consolidação F0 corrigido — 2026-11-30

A rodada diagnóstica separada concluiu 16 execuções e produziu curvas internas por época; o max-T pareado corrigido para 21 métodos também foi calculado. Os agregados, figuras e detalhes estão em `reports/monthly-v1-corrected/REPORT.md`. A disponibilidade histórica real de B0 permanece `NOT_EVALUATED`; verificações causais e temporais são condicionais às hipóteses documentadas. A divergência legada de 174.189 versus 170.100 previsões permanece no backlog, sem substituir o histórico. O CI do commit anterior `2f7f7a8` passou; conferir o commit final após publicação.

## Task B — F1 em andamento — 2026-11-30

Branch `feat/multiscale-feature-engineering-v1` criada a partir de `fb9a54c`;
`TASK.md` não rastreado foi preservado. Tailscale e SSH a `ginfolab-maquinario`
responderam. O CSV F0 local tem o SHA-256 esperado; o manifesto do Parquet de
mercado limita a extração a maio e registra 51.058 candles. Bancos de origem
não foram consultados. `docs/feature-engineering-f1.md` registra as convenções
antes da geração; o código BovDB atualmente inspecionado define quantidade,
notional e média ponderada, sem provar a versão histórica executada.
O gerador, indicadores e testes sintéticos foram iniciados. A geração F1,
igualdade após serialização, cobertura por fold, suíte completa, CI e publicação
continuam pendentes até seus respectivos resultados serem registrados. Junho
permanece reservado; nenhum treinamento foi realizado nesta etapa.

Atualização: F1 v2 gerado no commit `11d1775`, com SHA-256
`ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294`;
o F1 v1 preliminar foi preservado e ambos têm hash igual. A releitura confirma
igualdade exata das colunas F0, 51.058 linhas, 44.925 âncoras e 105.297
chaves de avaliação. Cobertura por fold, manifesto e limites em
`reports/win_f1_v2/REPORT.md`. Não houve feature inteiramente ausente no
contexto de treinamento de qualquer fold. Suíte Windows: 69 passaram, 5
ignorados, 58 avisos após corrigir o caminho temporário; Ruff passou em src,
testes e gerador. Testes individuais das fórmulas ainda não cobrem exaustivamente
todos os indicadores; CI remoto e publicação da branch seguem pendentes.
O snapshot permanece fora do Git e junho continua reservado.

Complemento: testes analíticos adicionais cobrem EMA, linha/sinal/histograma
MACD, bandas, DI/ADX e estocástico; cinco testes F1 direcionados passaram.
A branch foi publicada; CI do commit `cf65071` estava em execução no momento
da consulta. Consultar novamente o CI do HEAD após publicar este complemento.

O CI remoto do commit `3818f3b` passou nos jobs pytest/Ruff e neural:
GitHub Actions run `46462009939`. A atualização seguinte contém apenas
documentação deste resultado; verificar o CI do HEAD de documentação após push.

O CI do commit `3f97bd8` passou nos jobs pytest e neural (run `46462317353`).
O manifesto e a cobertura em `reports/win_f1_v1/` são o registro preliminar
do commit `396862e`, preservado para rastreabilidade; a referência revisada
continua em `reports/win_f1_v2/`. `TASK.md` registra a especificação recebida.
Os snapshots continuam fora do Git.

## Task C — auditoria complementar F1 — 2026-11-30

Partiu-se do commit `8604f7f`, igual ao remoto, com CI pytest e neural aprovado;
o SHA-256 do snapshot F1 v2 corresponde ao manifesto. Em 97 sessões, foram
verificados 291 instantes quanto a truncamento, perturbação futura e máscara
de lacunas; 97 testes de isolamento por sessão e contrato; e 1.531.740 valores
F1 contra o gerador. Resultado PASS sob tolerância 1e-10. Nenhum acesso a
junho/bancos de origem, treinamento ou seleção foi realizado.

`reports/win_f1_v2/audit/REPORT.md` e `revision2/` registram cobertura efetiva
das âncoras e janelas por split, matrizes/heatmaps e redundância somente no
treino. Nenhuma feature inteira ausente, infinita ou de variância zero nas
populações analisadas. Encontrada pendência concreta para futuros runners:
`validate_feature_allowlist(columns, columns)` no neural é tautológico e não
valida a ordem autorizada do manifesto; `feature_columns` usa ordem alfabética,
diferente da ordem no manifesto F1. A matriz de entrada e a máscara foram
testadas sinteticamente com 51 atributos; não é GO para seleção até adaptar
o contrato e demais validadores fixados em F0. B0 continua NOT_EVALUATED.

Validação: 12 testes direcionados Windows, 1 teste de contagem e 2 testes
sintéticos Linux passaram; Ruff dos novos arquivos passou. A auditoria usa
derivações de CSV/Parquet já autorizados e preserva F0/F1. O diretório de teste
`/tmp/f1-audit-code-xIKqO2Ek` contém cópia temporária somente de código e teste;
nenhum dataset foi copiado para ele. Verificar CI do commit de publicação.

## TASK A01 — GaussianNB baseline

Branch `research/dame-a01-naive-bayes` based on `origin/main` adds fixed GaussianNB with train-only median imputation, empirical class priors and `var_smoothing=1e-9`, without search or calibration. Code commit `16fb741` ran against F0 snapshot SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`; report, metrics, comparison and hashes are in `reports/dame-a01-naive-bayes/`. Local ignored run `results/dame-a01-naive-bayes/EXP_FB87829C21/` contains 105,297 probabilities and 12 checkpoints. All keys and labels matched the five classical and 16 corrected neural runs; no June data was accessed. Full tests: 119 passed, 79 warnings; Ruff passed on src/tests and new script. No claim of causal B0 release: historical availability and aggregate no-leakage gate remain NOT_EVALUATED. No merge or subsequent DAME task was performed.

## TASK A02.1 — Decision Tree baseline

Branch `research/dame-a02-decision-tree` starts at A01 report commit `504e76d` and contains the A01 implementation. Code commit `2f2460c` ran on the audited Jan–May F0 snapshot. The fixed monthly protocol used seed 42, median imputation fitted on eligible training anchors, max_depth 5 and min_samples_leaf 50. All 12 trees reached depth 5 with 26–32 leaves. The first run stopped while writing a NumPy integer to metrics JSON. The corrected run published complete artifacts under local ignored `results/dame-a02-decision-tree/EXP_D7E4CCB4F4/`. Report, manifest, metrics, fit history and comparison are under `reports/dame-a02-decision-tree/`. All 105,297 keys and labels matched the six existing classical and 16 corrected neural results, with the same reference hashes as A01. Existing models were reused. The tree led the classical comparison at 15m in both development periods by observed MCC. Validation: 120 tests passed, 79 warnings, Ruff passed on src/tests and the comparison script. June was not accessed. Historical B0 availability and the aggregate leakage gate remain NOT_EVALUATED. This dedicated branch is ready for review. No merge or subsequent model task was performed.

## TASK A02.2–A02.3 — CatBoost and LightGBM baselines

Branch `research/dame-a02-boosting-baselines` starts directly at A02.1 `ed7fd44`. It adds CatBoost 1.2.8 and LightGBM 4.6.0 with fixed CPU settings and seed 42 on the audited corrected monthly WIN F0 snapshot. LightGBM run `EXP_B3DA6190E4` completed from `c6eef33`. The first CatBoost attempt stopped at prediction due to missing scikit-learn tags. A compatibility subclass in `75a058d` fixed the interface and CatBoost run `EXP_2B67F9B3A0` completed with the original configuration. Only CatBoost was retried. Results, metrics, timings, checkpoint sizes, manifests and figures are under `reports/dame-a02-boosting-baselines/`. Private checkpoints and predictions remain local under `results/dame-a02-boosting-baselines/`. All 105,297 keys and labels matched the seven prior classical and 16 corrected neural predictions. Their hashes still match A02.1. Full local suite: 122 passed, 79 warnings. Ruff and pip check passed. B0 historical availability and the aggregate leakage gate remain NOT_EVALUATED. June was not accessed. The branch contains A02 only and the GitHub push workflow verifies the published revision.

## TASK A04 — Aligned predictive tensor

Branch `research/dame-a04-predictive-tensor` starts at A02.2–A02.3 commit `a2ae4ce`. The tensor module validates prediction and checkpoint provenance using the A02 alignment and corrected monthly inventory. All 25 runs retain 105,297 keys each, with joint counts of 26,978 February–April OOF and 8,121 May anchors. The corrected neural tensor uses MLP/CNN1D/LSTM/GRU × independent/MTL × 5m/10m/15m × seeds 42/43. Saved arrays round-trip all corrected and pre-correction neural probabilities and all nine classical probabilities exactly. Classical checkpoint inference reproduced archived probabilities with max absolute error 0.0. The 128 neural refit checkpoint and normalizer hashes match the recovery records. Two builds produced identical manifest and partition file hashes. The report and manifest are in `reports/dame-a04-predictive-tensor/`. Private arrays and anchors are ignored under `results/dame-a04-predictive-tensor/`. Local validation: 131 tests passed and Ruff passed. Historical B0 availability remains NOT_EVALUATED. No June access, training, model selection or gate implementation occurred.

## TASK B01 — IL/MTL predictive complementarity

Branch `research/dame-b01-complementarity` starts at A04 `1b5b0d7`. B01 validated hashes and layout for exactly the five corrected OOF files (26,978 matched anchors per horizon in 59 sessions). The analysis kept seed 42, seed 43 and seed-averaged comparisons separate, summarized relative Brier advantage by session/month and both weighting schemes, and calculated dependence and hindsight-only Brier oracles. Group classification disagreement was 4.97%, 6.37%, 5.24% and residual Pearson correlations exceeded 0.994. Mean observation-weighted delta at 5/10/15m was +0.002555, -0.000699, +0.000056. The oracle by session improved Brier over uniform by 0.001183, 0.001334, 0.001387. These are descriptive and do not establish prospective learnability or causal negative transfer. Result tables, plots, source/output hashes and reproduction instructions are in `reports/dame-b01-complementarity/`. No private observation-level data was written, no May, June or legacy arrays were opened, and no models were fitted. The delta identity verified to 1.11e-16. The existing remote B01 implementation commit was integrated on the task branch. The final version retains the original module command and pins the A04 manifest hash. Local checks: 139 tests passed, 79 warnings, Ruff passed. Historical B0 availability remains NOT_EVALUATED. B02 and gate design were not started.

## TASK B02 — Structured predictive disagreement

Branch `research/dame-b02-structured-disagreement` starts at B01 `c6819de`. The extractor accepts only existing probabilities and preserves the B01-verified OOF anchor order. The five controlled views have 8/24/12/48/72 columns for LOCAL_RAW, FULL_RAW, LOCAL_STRUCTURED, FULL_STRUCTURED and FULL_RAW_STRUCTURED respectively. All three variants (seed mean, 42 and 43) have 26,978 rows per view. Structured features cover signed and absolute architecture/group differences, population variance and three oriented horizon pairs per architecture. Group probabilities and the supervised labels, delta and squared difference are saved in separate directories. Two independent builds matched all 38 private hashes. All 27 stored feature matrices had zero constant columns; ranks were 8/24/11/33/45 as expected from the fixed linear identities. Local suite: 148 passed, 79 warnings, Ruff passed. Public schemas, report and aggregate diagnostics are in `reports/dame-b02-structured-disagreement/`; private outputs are ignored under `results/dame-b02-structured-disagreement/`. No May, June, legacy arrays, training, feature selection or gate. Historical B0 availability remains NOT_EVALUATED. B03 was not started.

## TASK B03 — DAME-L chronological evaluation

Branch `research/dame-b03-linear` starts at B02 `7dad705`. Protocol commit `2907b0f` froze the chronological split, Ridge alpha and aggregation lambda grids before fitting. The runner verified B02 seed_mean plus the A04 OOF classical control tensor. It evaluated March (trained on February) and April (trained on February–March), using expanding whole-session inner folds and train-only scaling. It reports all 12 comparisons, selection scores, active clipping and effective degrees of freedom. Primary DAME-L pooled macro Brier was 0.170569 vs 0.170746 uniform and 0.170574 historical constant delta. Delta estimation macro R² was -0.0371 versus the constant and all six horizon/fold R² values were negative. Both boosting controls had lower Brier; the preliminary Ridge comparisons do not isolate capacity or penalty effects. Repeat runs matched every private prediction and fitted checkpoint hash. Reports, figures, timing and manifests are in `reports/dame-b03-linear/`; private predictions and models are ignored under `results/dame-b03-linear/`. Local suite: 154 passed, 79 warnings, Ruff passed. No May, June, legacy data or specialist retraining. Historical B0 availability remains NOT_EVALUATED and results retain the simulated post-session assumption. No DAME-S or DAME-Hybrid work was started.

## TASK B04 — DAME-S shared conditional advantage

Branch `research/dame-b04-shared` starts at B03 `cc3a01f`. Protocol commit `65703e6` fixed the 3×3 shared/specific penalty grid, three fully shared candidates, and B03's lambda grid before execution. B04 reproduced exact B03 inner/outer session boundaries and checked hashes and labels for seven archived methods. The centered SVD solver separates horizon-average and contrast channels, uses training-only scaling and three unpenalized intercepts, and matches the augmented least-squares objective and both limiting cases. On 19,120 OOF anchors/horizon, structured DAME-S reduced pooled macro delta MSE by 0.0000138 versus DAME-L while remaining 0.0000119 worse than historical constant delta. Macro Brier 0.170561 was 0.000008 below DAME-L, with March deterioration and April improvement. Fully shared reduced estimation MSE further but worsened Brier versus DAME-L. Strict clipping was 44.43% versus 61.00%; infeasible estimates 17.85% versus 20.23%. The structured model selected the upper endpoint of both penalty grids. These results are exploratory and capacity equivalence is untested. Two executions matched private predictions, checkpoints and selection/metric tables. The six saved checkpoints reloaded and reconstructed group weights and probabilities exactly. Local tests: 160 passed with 79 warnings; Ruff passed. Reports are in `reports/dame-b04-shared/` and private artifacts are ignored in `results/dame-b04-shared/`. B03 results are unchanged. No May, June, legacy data, specialist retraining, B05 or hybrid/nonlinear gate. Historical B0 remains NOT_EVALUATED.

## TASK B05 — DAME mathematical and temporal verification

Branch `research/dame-b05-verification` starts at B04 `dd36722`. The audit is read-only for B03/B04 and writes `reports/dame-b05-verification/verification.json` with 15 PASS gates, explicit tolerances and per-checkpoint evidence. An independent bounded optimizer agreed with analytical weights on 1,024 controlled cases (maximum weight difference 5.48e-9). Reused synthetic regressions cover the shared/independent limits, train-only scaling and same-fold March/April label perturbation; added axis permutation and near-zero tests. The archived schedules have 7,858 initial February anchors and disjoint 10,091 March / 9,029 April anchors per horizon. All assumed training releases preceded evaluation cutoffs; the minimum margin was 15h58m. Audited hashes cover both archives. Read-only replay of 36 checkpoints reproduced all 458,880 recorded advantages, weights and probabilities exactly. Independent recalculation matched 2,328 metric values exactly. The 30 saved outer scalers matched history-only statistics exactly. Local suite: 165 passed, 79 warnings; Ruff passed. Negative delta R², clipping, feasibility violations, upper grid selections, limited group diversity and missing capacity equivalence remain as scientific limitations. No real-data fitting, tuning, changes to B03/B04 results, May/June access or C01 work. Historical B0 availability remains NOT_EVALUATED.

## TASK C01 — Voting and static aggregation

Branch `research/dame-c01-static-aggregation` starts at B05 `fa07747`. Protocol commit `738e991` froze majority ties as class 0, historical expert ties in canonical order and deterministic SLSQP simplex criteria. C01 reused A04 OOF seed means and the verified B03/B04 schedule, making 21-way comparisons on 19,120 anchors/horizon. The six static optimizations converged (largest simplex gap 4.09e-9). Eight-expert uniform voting matched uniform IL/MTL exactly. Static pooled macro Brier 0.165459 was lower than uniform 0.170746 and DAME-S 0.170561, nearly tied with the historical best expert 0.165455, and higher than boosting controls. The binary realized-loss oracle Brier fell from 0.162131 (two groups) to 0.092083 (eight experts), a hindsight-only diagnostic. Hard-vote classes and uncalibrated vote fractions are separate. The rerun reproduced private predictions, fitted weights and metric tables. Reports, costs, manifests and figures are in `reports/dame-c01-static-aggregation/`; private predictions remain ignored in `results/dame-c01-static-aggregation/`. Local tests: 172 passed, 79 warnings, Ruff passed. Existing artifacts are unchanged. May, June and legacy predictions were not accessed; no specialists were retrained. Historical B0 availability remains NOT_EVALUATED. C02 was not started.

## TASK C02 — Temporal stacking and session block bagging

Branch `research/dame-c02-stacking-bagging` starts directly at C01
`ab00613e0e0ad9f20dcdca20429a38a419897cd5`. The frozen protocol and
configuration precede all fits. Exact C01 paired coverage is 19,120 anchors
per horizon (10,091 March and 9,029 April), 42 sessions, 20 methods and
three seed variants. Logged 270 purged inner fits, 18 outer stacking fits
and 1,800 whole-session bootstrap fits. Two runs reproduced the private
and public output hashes. Macro MCC: CatBoost 0.49853, Static C01 0.49361,
stacking 0.49356, bagging 0.49320. Stacking/bagging Brier were worse than
Static C01 across horizons. Paired max-T MCC intervals for bagging vs
stacking include zero throughout. Results are exploratory and do not
establish historical B0 release (`NOT_EVALUATED`). May and June were
untouched, with no specialist retraining or edits to earlier artifacts.
Reproduction, figures and aggregate results are in
`reports/dame-c02-stacking-bagging/`. Private predictions and fit logs
remain in the local ignored `results/dame-c02-stacking-bagging/`.
Full local suite: 180 passed, 79 warnings. Ruff passed on src, tests and the
new runner. The optional repository-wide scan retains 17 historical issues.
No subsequent experiment or merge was performed.

## TASK C03 — Controlled adaptive aggregation of eight experts

C03 starts directly at C02 `a2c7e5084a9fabeae938f778127ef2319dab9da5`.
The protocol preceded fitting. A recorded numerical correction used diagonal
preconditioning and a tighter function tolerance after incomplete solver
attempts, preserving the criterion in original coordinates and the statistical
design. Seven identifiable softmax linear gates used the exact B02 views and
two rank-matched controls. The 17 methods matched all 19,120 anchors per
horizon and the C02 control metrics exactly. FULL_RAW was the best gate by
pooled macro Brier (0.165482), versus 0.165459 for Static C01. The joint
600-estimate max-T analysis found no macro Brier gain over C01, and neither
matched structured view improved reliably over its raw reference.
36/42 primary cells were approximately static at the prespecified L1 threshold.
Initialization sensitivity remained in some individual-seed fits. Two complete
runs reproduced all output hashes. Reports and aggregates are under
`reports/dame-c03-eight-expert-gating/`. Private predictions with weights and
fit checkpoints remain local in ignored `results/dame-c03-eight-expert-gating/`.
Local suite: 189 passed, 79 warnings, with Ruff passing in the active scope.
Historical B0 remains NOT_EVALUATED. May, June, specialists and prior result
artifacts were preserved. No subsequent stage or main merge was performed.

## TASK D01 — Adaptive aggregation limits and scientific consolidation

D01 starts at C03 `6689d76b4e65f52440cd4cf8f6e9d74805ea756b`. The diagnostic
protocol and stratified circular session blocks (1/3/5) were frozen before
analysis. Verified A04 and C02/C03 input hashes, prior intervals and exact
19,120-anchor alignment per horizon. No new model, fit or tuning. The exact
Brier decomposition has a positive squared-change term, which accounted for
about 97–98% of the DAME-L/S gap against eight-expert Static C01. The
FULL_RAW DAME-8 Brier macro contrast to C01 was +0.000023 and all three
D01 simultaneous intervals included zero. Diversity concentrated in few
directions despite full numerical rank, with recurrent rank changes at the top.
The manuscript decision is to center a limitations study with DAME as an
exploratory family. Theory, evidence matrix, decision, tables and figures
are in `reports/dame-d01-aggregation-limits/`. Reproduction matched
diagnostic hashes. Local suite: 198 passed, 79 warnings, Ruff clean in
the active scope. B0 remains NOT_EVALUATED. May, June and legacy remained
unopened. Prior results and intervals were preserved. No merge or next stage.

A concurrent remote preliminary protocol and notes were preserved verbatim in
the D01 `preliminary/` subdirectory. Its 600 original C03 comparisons
replayed exactly. The additional noncircular 1/2/5-session max-T analysis
also found the FULL_RAW contrast inconclusive and retained the negative
15m FULL_RAW_STRUCTURED versus FULL_RAW result. Both prespecified sensitivity
families are reported. Publication retained the preliminary remote history.

## TASK D02 — Scientific reformulation and confirmatory design

D02 starts directly at D01 `721b04f69b44b47165277de35e491df37d7047e4`.
The documentation in `reports/dame-d02-scientific-reformulation/` contains
six refutable research questions, a verified primary-source literature
review and bibliography, novelty matrix, B0 and holdout exposure audits,
external benchmark candidates, confirmatory draft and an eight-page ICML
2027 outline. Recommendation A is a scoped limits study, pending advisors'
approval. DAME remains an experimental family. The confirmatory draft
separates the softmax constant with C03 intercept penalty from the C01 exact
simplex, proposes matched Brier contrasts and a provisional 0.001
relevance margin, and distinguishes superiority, equivalence and inconclusion.

May 2026 was previously evaluated in development and has predictions and
metrics in historical runs; DAME B01–D01 excluded it. June has documented
market coverage/volume exposure, with no supervised evaluation found in the
audited history. June stays blocked; May remains reserved operationally and
is excluded from confirmation. Historical B0 remains NOT_EVALUATED. No
reserved datasets, prediction arrays or metrics tables opened in D02. No
experiments, model fits or algorithm changes. External datasets were only
reviewed via public documentation. All earlier research outputs are
unchanged. No next stage or main merge.

## TASK E00 — Experimental feasibility and synthetic research preparation

E00 starts directly at D02 `c422f1836fc7c4fd43f85d35835eb6b4421f7f3c`.
The eight documents and simulated-loss tables are in
`reports/dame-e00-experimental-feasibility/`. EXR USD/JPY/GBP keys were
verified through SDMX serieskeysonly with no observation elements. UCI
metadata, calendars and reuse terms were checked without downloading values.
Both confirmatory strata remain blocked by unverified historical availability
and independent custody. B0 remains NOT_EVALUATED and advisor approval
is pending.

The synthetic generator separates current forecast inputs from latent truth,
and uses shared random streams for fixed-envelope observability, redundancy,
quality and signal inversion interventions. Only unit-test fixtures were
generated. No fit or trajectory experiment matrix was run. Tests verify
the Brier/projection identities, known-channel gain and the distinction
between independent and persistent hidden regimes. The future C03-penalized
constant softmax is specified separately from the C01 simplex.

The frozen artificial loss simulation used 512 replications, 1,499 bootstrap
draws and three noncircular block sizes. Two runs reproduced all outputs.
At 189 raw days per stratum in the reference IID case, ten-day blocks gave
88.1% joint coverage and 83.2% joint equivalence power. Strong dependence
reduced equivalence power to 3.7% at the same raw size. The proposed 0.001
margin and 378 effective days were retained, while the interval method
requires further coverage calibration before opening. Full local suite:
210 passed (79 warnings), active Ruff passed. No real training, reserved data
or metrics access, new confirmatory experiments, subsequent stage or merge.


## TASK T01 — target-oriented auxiliary-task ablation (2026-12-17)

Branch research/dame-t01-target-auxiliary starts from E00 087ffcc. Implements explicit target/auxiliary supervision and target-only inner-validation CE checkpoint selection, preserving mean-loss legacy behavior and common all-label anchors. CLI flags and synthetic pairing/regression tests added. Protocol: docs/dame-t01-target-auxiliary.md. Real runs, gradient diagnostics, adaptive weighting and E01 remain pending; May operationally reserved, June blocked, B0 NOT_EVALUATED. No real datasets or earlier results accessed. G-Info Lab fetched the published branch at 695ac8a, clean and synchronized. Targeted synthetic tests passed: 12 passed, 16 deselected in 9.04 s, including GRU B5 four-arm exact anchor/label pairing, target CE selection, and June rejection. Full suite and GPU/real-data runs have not been executed.


### T01 protocol clarification — 2026-12-17

Research owner confirmed the original four-fold expanding walk-forward, including May as separate development validation, June reserved. This supersedes the earlier T01-specific May reservation note only. Frozen B5 pilot runner uses A04 F0 SHA, four GRU arms per seed (42/43), historical five-epoch/patience-two budget and exact per-fold anchor counts; descriptive paired comparisons are separate for OOF and May. No real results in this code commit. E00/D02 confirmation restrictions remain unchanged.

## T01/T02 — B0 availability policy amendment (2026-12-21)

Research owner approved replacing the simulated 18:02 dependency with
prior-session eligibility for new target-oriented neural experiments.
The legacy snapshot policy remains explicitly selected by the frozen T01
runner and historical aggregation replay; raw F0 and all prior outputs
remain unchanged. New policy checks exchange-local session dates and
strict information-end cutoff, never claims observed label publication.
Manifests/config record the policy. T02 consolidation uses archived
predictions/gradients, requiring no training.

Validation performed against an isolated copy of these source changes:
4 targeted synthetic tests passed (no model training). F0 SHA matched the
pinned digest; direct comparison of train, OOF, inner fit and validation
frames across all four existing folds yielded exact equality (16/16).
Eligible anchor counts fit/inner/refit/OOF:
fold01 7638/2188/9826/7858; fold02 13859/3825/17684/10091;
fold03 22454/5321/27775/9029; fold04 29345/7459/36804/8121.
June was not accessed. Historical B0 remains NOT_EVALUATED. No preexisting
experiment was retrained, replaced or reclassified as confirmatory.

### Consolidação T01/T02 — 2026-12-21

Applied the supplied prior-session patch after `git apply --check`; checkout initially clean. Archived two-seed, four-arm T01 B5 predictions and T02 gradient logs were summarized without model fitting or June access. `reports/dame-t01-t02-consolidation/RELATORIO.md` documents descriptive results, provenance and limits; `scripts/consolidate_dame_t01_t02.py` validates archived manifest/prediction hashes, exact pairing and recomputed summaries. 31,741 gradient pair records were summarized by seed, arm, fold, phase and epoch. Three targeted synthetic prior-session tests passed in the existing `/home/ginfolab/EnsembleLearning/.venv`; `pytest` was absent from the default PATH. Historical labels remain unchanged and may use the candle starting at 18:00, which closes after 18:01; the new availability assumption does not establish label inputs available by 18:00. Actual historical availability remains NOT_EVALUATED; no confirmatory claim or adaptive-weight comparison is supported.


### Auditoria temporal local sobre d3eb63e

Ver reports/dame-t01-t02-consolidation/AUDITORIA-TEMPORAL.md. F0 jan–mai, 16/16 partições iguais. Disponibilidade histórica NOT_EVALUATED. Import neural adiado, Ruff corrigido, 62 testes passaram e quatro derivados idênticos em saída temporária sem torch. Sem treino, junho ou publicação. Próxima ação: auditar publicação B0 por sessão. Alterações locais para revisão.

## T01 robustness campaign — local implementation

Branch `research/dame-t01-robustness`, isolated worktree based on PR #17
checkpoint `b24b31c`. See `docs/dame-t01-robustness.md` and the frozen
`experiments/dame-t01-robustness.json`. 12 arms × 10 seeds (42–51) × four
folds. Paired encoder/target-head initialization and seeded batch order,
prior_session, and target CE checkpoint selection with refit. The internal
20-epoch stage freezes the extension to 40 for all four arms in a seed/target
group if any fold reaches the cap with patience remaining. Final execution
resumes model, optimizer, scaler and RNG state; no OOF scoring during probe.

Runner has dry run, isolated attempts, hash-verified resume and Linux GPU
locking/admission. Default one worker; comparative 1/2-worker GPU benchmark
requires training authorization. Consolidation rejects mismatched anchors,
labels, seed/fold populations or pairing signatures. Nine primary contrasts
and three directional asymmetries, daily Brier, anchor sensitivity and
secondary metrics. Temporal simultaneous intervals condition on frozen seeds;
seed variability is reported separately. Synthetic E00-inspired diagnostic
(128 repetitions, 499 draws per cell, 48 cells) produced joint coverage from
4.7% to 89.1%, below nominal. Treat the intervals as exploratory until
calibrated. No training, June access, label changes, commit, push or merge.

Verified: dry run emits exactly 120 unique experiment IDs (12 arms × 10 seeds).
53 selected tests passed without optimizer updates or training, including an
isolated probe/checkpoint continuation with synthetic scoring, strict pairing,
campaign budget freeze and artifact tamper detection. Ruff and
`git diff --check` passed. GPU continuation, throughput and memory still need
an explicitly authorized benchmark on the target hardware.

### T01 controlled RTX 5060 Ti benchmark — 2026-12-22

Executed only the four B5 arms at seed 42 against the pinned Jan–May F0
(SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`),
with identical protocol in separate output roots. Both 1-worker and 2-worker
runs completed all four internal probes and final/refit fits. Wall time was
203.51 s (`--jobs 1`) versus 120.37 s (`--jobs 2`), a 1.69× throughput gain.
GPU telemetry at 1 s resolution (including existing desktop/background GPU
load): utilization average/max 34.2%/62% serial and 48.6%/91% parallel;
total VRAM used peak 1,597 MiB and 1,961 MiB respectively. A repeated two-
worker run measured process-tree peak 4,217 MiB RSS / 3,659 MiB PSS. The first
runs' `/usr/bin/time` peak RSS was 2,158,168 KiB serial and 2,147,960 KiB
parallel (largest individual process; not aggregate concurrent RSS).

The four jobs selected the base 20-epoch budget; no fold hit the extension
trigger (selection file records empty triggers). Probe checkpoints had 12–15
epochs and patience exhausted; final manifests report those resumed epoch
counts and target-selected best epochs/refit lengths. On GPU, serialized
resume states were inspected and contain model, AdamW optimizer, scaler,
DataLoader generator, CPU RNG and CUDA RNG. Initial encoder/target-head and
batch-order signatures match across corresponding arms/runs. Since no probe
triggered extension, extra optimizer steps after restoring a 20-to-40 budget
were not exercised on GPU; extension decision and continuation remain covered
by synthetic tests only.

All 280,792 paired prediction rows across the four arms were exactly equal
across serial and parallel outputs (including a second two-worker repeat):
identical keys/labels, bit-identical probabilities, substantive metrics,
epoch histories excluding timing fields, selected budgets and final checkpoint
bytes. Runner integrity verification passed for every probe/final artifact in
all three outputs. The only observed file differences were wall-clock and
per-epoch duration fields. No correction to model logic was needed. Ruff and
`git diff --check` passed. Targeted pytest reported 41 passed and two failures
in pre-existing `test_neural_training.py` normalizer expectations: the fixture
expects different inner/full normalizers, but both compute to the same values
(`median/mean=100`, `scale=2`) in both refit modes. This path is outside the
campaign runner and the campaign's model outputs remain identical; do not
change normalizer behavior to resolve a fixture assertion without a separate
investigation.

Recommend `--jobs 2` on this host for the campaign: it reduced measured time
40.8% with ample GPU memory and about 3.6 GiB peak PSS for the two-worker process
tree. Linear scaling of the 120.37 s four-configuration benchmark gives about
60 min for 120 target/auxiliary/seed configurations; allow roughly 60–75 min
for fold and target variation. Any 40-epoch extension may add runtime. A
third worker was not benchmarked. Benchmark outputs live only in the ignored
local `results/t01-bench-*` directories; no complete campaign, June access,
commit, push or merge occurred.

### T01 benchmark follow-up

Both normalizer regressions passed on an isolated archive of `b24b31c`.
T01 had moved inner validation ahead of full training in dataset construction.
The test records normalizers by call order, so it compared the inner
normalizer with its expected reuse for validation. Restored the checkpoint's
construction order for complete runs. Probe runs still build only fit and
inner validation. Normalizer calculation, inputs, and inference policy are
unchanged. Both original tests passed without edits.

The opt-in synthetic CUDA test exercised one B5 arm and one fold on the RTX
5060 Ti. Its controlled selection scores triggered 20-to-40 extension, while
FP32 GRU gradients, fused AdamW updates, evaluation, and refit ran normally.
The resumed fit took 40 new minibatch steps and reached 80 total. The 40-epoch
uninterrupted reference matched its AdamW step counters and moments, CPU/CUDA
RNG trace, continued losses, four checkpoint files, and prediction
probabilities exactly. To reproduce from the project environment:

```bash
DAME_T01_CUDA_SMOKE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src:. \
  pytest -q tests/test_dame_t01_robustness.py -k cuda_extension
```

50 targeted tests passed (27 temporal audit fixture deprecation warnings),
including the CUDA test. Ruff and `git diff --check` passed. Two workers are
now the runner default and the documented campaign and resume setting. The
benchmark evidence stays in its original output roots. The benchmark and
the 120-configuration campaign were not rerun.

### T01 expanded campaign delivery

Review branch: `research/dame-t01-robustness`. PR #18. PR base:
`research/dame-t02-gradient-diagnostic` at PR #17 checkpoint `b24b31c`.
The delivery contains campaign source, protocol, documentation, and synthetic
tests. Snapshots, benchmark logs, checkpoints, and predictions stay local.
Use two workers with the pinned Jan–May F0 and a fresh output directory.
The first remote CI exposed a PyTorch metadata lookup in the synthetic
runner test. The fixture now supplies a synthetic version for PyTorch,
allowing the project's CPU-only test job to exercise protocol freezing.

```bash
PYTHONPATH=src python scripts/run_dame_t01_robustness.py \
  --snapshot "$SNAPSHOT" --jobs 2 --output results/t01-robustness-v1
```

### T01 expanded GRU campaign consolidation

The local three-worker campaign completed 120 probes and 120 final runs
(exit 0). The versioned consolidator verified all artifact hashes, exact
pairing, the frozen budgets and resume/refit metadata. Supplementary checks
replayed target checkpoint selection from validation histories, checked
480 probe optimizer step counters and verified internal and refit checkpoints.
All 30 seed/target groups retained cap 20; two folds hit 20 with patience
exhausted, and zero extended. There were 435,447 inner updates and 286,888
refit updates. File-clock estimate is 39m47s and 3.02 configurations/min.
Per-process peaks were 2,117 MiB RSS and 131.42 MiB CUDA allocated. Aggregate
concurrent memory and continuous utilization were not captured.

Primary OOF B15 <- B5 had delta Brier -0.003632, negative for 10/10 seeds.
May B10 <- B5 had -0.001628, negative for 10/10 seeds. The signal depends on
direction and period. Synthetic E00-inspired joint coverage (512 repetitions,
1,499 draws, 48 cells) ranged from 5.9% to 88.3%; temporal intervals are
exploratory. May remains development, and historical B0 availability remains
NOT_EVALUATED.

Versioned analysis outputs: results/t01-robustness-v1-report/.
Scientific report, derived CSVs, figures, and reproduction code:
results/t01-robustness-v1-presentation/RELATORIO.md. These outputs remain
local under the ignored results tree. No new training, benchmark, reserved
holdout access, or changes to the protocol. Branch remains
research/dame-t01-robustness; pre-existing AGENTS.md and .codex changes remain.

### DAME T02.1 checkpoint gradients

Branch research/dame-t02-checkpoint-gradients is based on T01 checkpoint
619dba1 (PR #18). Implemented a read-only diagnostic of all 12 GRU arms,
10 seeds and four folds, with five states and eight paired batches per state.
The 2,400 state digests matched before and after autograd; no optimizer or
parameter update. Checkpoint hashes, fixed T01 roster/budgets, both
phase-specific preprocessing contracts, initialization and batch signatures
were checked. Total 19,200 state-batches, 38,400 task rows and 24,000 pair
rows. All nine transfer and three asymmetry contrasts reconcile to the T01
analysis. Fold-level differences in epochs and updates versus IL accompany
the associations. The hashed pilot logs (31,741 records, snapshot) remain
separate from the prior_session checkpoint analysis.

A frozen B5 benchmark (320 state-batches per configuration) took 11.37 s,
10.22 s and 10.20 s for one, two and three workers, respectively. Outputs
were numerically equivalent at rtol 1e-7 and atol 1e-10 with identical state
and batch hashes. Two workers used 1,958 MiB peak device VRAM versus
2,393 MiB with three and were selected for the full collection. Full
collection took 139.15 s (137.98 state-batches/s), excluding prior integrity
checks. GPU utilization was 39.8% mean and 62% sampled peak, device VRAM
2,025 MiB peak, PyTorch CUDA allocation 142.20 MiB peak per process and RSS
1,652 MiB peak per worker. Benchmark overlap was rechecked after collection.

At the selected inner OOF state, B15 <- B5 had target/aux cosine 0.209 and
delta Brier -0.003632, while B10 <- B15 had cosine 0.611 and delta Brier
+0.000597. Centered-rank association of cosine and delta Brier was +0.061
in OOF and -0.135 in May. For the OOF B5/B15 asymmetry, the cosine gap was
0.019 but the aux/target norm-ratio gap was 0.679. More alignment at a
checkpoint did not consistently accompany better transfer. Results are
exploratory, cover sampled endpoints rather than trajectories, and do not
identify transfer mechanisms or the effects of changing weights. June and
other architectures were untouched, HPO was outside scope.

Reproduction: docs/dame-t02-checkpoint-gradients.md. Evidence stays local
under results/t02-checkpoint-{benchmark,collection,report}-v1. Local
results/t02-checkpoint-executed-runner.py preserves the exact collection
source hash prior to an equivalent lint-only dict literal edit. Scientific
report and output hashes are under results/t02-checkpoint-report-v1.

### DAME T02.2 longitudinal fidelity pilot

Isolated branch research/dame-t02-training-dynamics based on T02.1 6d3af19.
Implemented guarded optional epoch observations on the T02.1 fixed batches
and pre/post observations of sampled original AdamW steps. No change to
the loss, initialization, sampling, selection, precision or optimizer.
The authorized pilot used two workers, seed 42, IL B15, B15 <- B5, IL B10
and B10 <- B15 across the four T01 folds. Full campaign remains disabled.

Exact replay against T01: 112 checkpoint payloads, fold metadata, loss
histories except timings, prediction frames and final metrics. Probe
optimizer, scaler and RNG tensors were exact. The pilot logged 2,704 fixed
batch measurements and 1,147 sampled real steps. T02.1 reconciliation
matched all 640 fixed state-batches, 960 task rows and 320 pair rows at
rtol 1e-7 and atol 1e-10, with exact state and batch fingerprints. Resume
validated and skipped all completed arms. Targeted pytest 38 passed and
one skipped; Ruff and git diff --check passed.

For seed 42 OOF inner fit, B15 <- B5 had lower longitudinal mean cosine
than B10 <- B15 across all three folds and negative delta Brier in each.
This is descriptive and does not determine incremental diagnostic value
over the T02.1 checkpoint analysis. Benchmark omitted at user request.
May remains development, June untouched, historical availability NOT_EVALUATED.
See docs/dame-t02-training-dynamics.md and reports/dame-t02-training-dynamics/.
Detailed evidence is local under results/t02-dynamics-{pilot,report}-v1.

## DAME autonomous campaign checkpoint · 2026-12-22

### T02.2 and T02.3 complete

The full GRU diagnostics ran all 120 T01 arms/seeds across four folds, in probe and final/refit
phases. T01 was replayed without changing its loss, optimizer, initialization, sampler, budget,
selection, refit, snapshot, or prior_session contract. Validation passed for 3,360 exact
checkpoint payloads and 480 folds; 81,712 fixed-batch and 35,481 sampled real-update records
were collected. T02.1 reconciliation matched 19,200 batch, 38,400 task, and 24,000 pair rows
under frozen tolerances (rtol 1e-7, atol 1e-10).

The run began with two workers and 29 complete arms. At the researcher's explicit direction it
was stopped and resumed with four. Completed arms were kept, two partial seed-44 attempts were
retained as hidden staging records, and those two arms were restarted. All 120 final arm
directories passed exact T01 comparison. The worker count changed only execution concurrency.
No controlled 2-vs-4 benchmark was run. The source supports the 1, 2, and 4 worker settings.
The full local output is results/t02-dynamics-full-v1; its report is
results/t02-dynamics-full-report-v5.

Observed run: 40 minutes from first completed job to last; sum of per-job wall times 2.15 hours.
The four-worker monitor sampled peak 2,804 MiB VRAM, 53 °C, mean GPU utilization 66% (95th
percentile 95%), peak sampled process RSS 8,852 MiB and minimum available RAM 18,334 MiB.
The result tree is about 0.49 GiB. June was not read.

T02.3 gives the nine directed transfer contrasts and three asymmetries, with seed-level summaries
and separate February–April OOF and May development. Mean OOF ΔBrier ranged from −0.00363
(B15←B5) to +0.00060 (B10←B15); the latter was positive in 6/10 seeds. May examples include
B5←B10+B15 at +0.00124 (9/10 seeds positive) and B10←B5 at −0.00163 (0/10 positive).
Variation by seed and period is retained in CSV. Gradient correlations are descriptive at the
seed level and do not establish causal mechanisms or justify configuration selection.

### T03.0 and E01 gate

T03.0 records primary literature, hypotheses, controls, and a synthetic-only algebra module.
The 19 targeted tests and full suite (257 passed, 1 skipped) passed; Ruff and diff-check passed.
No modified-loss training occurred.

E01 ran 48 frozen synthetic coverage cells (512 replications, 1,499 bootstrap draws). Joint
coverage ranged from 0.059 to 0.883, below the nominal 0.95 across the tested cells. This
confirms that current temporal intervals are not calibrated for confirmatory use. No interval
method was changed after seeing these results. Paired generator identities passed: analytic
Brier gain 0.003600 versus observed 0.003560 on 100,020 synthetic observations (absolute
difference 0.000040, declared tolerance 0.001); exact duplicate experts were confirmed.

Queue state: T02.2, T02.3 and T03.0 completed; E01 is blocked at its coverage gate; DAME real
intervention remains REQUIRES_HUMAN_REVIEW. Do not start a real intervention until the interval
procedure is revised and independently calibrated, then reviewed. May stays development-only;
June stays blocked; historical B0 availability stays NOT_EVALUATED.

Reproduction commands:

- PYTHONPATH=src:. python scripts/run_dame_t02_dynamics.py ../t01-robustness/results/t01-robustness-v1 ../t01-robustness/results/t01-robustness-v1-report ../t02-checkpoint-gradients/results/t02-checkpoint-collection-v1 /home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv results/t02-dynamics-full-v1 --jobs 4 --resume
- PYTHONPATH=src:. python scripts/report_dame_t02_dynamics.py ../t01-robustness/results/t01-robustness-v1 ../t02-checkpoint-gradients/results/t02-checkpoint-collection-v1 ../t01-robustness/results/t01-robustness-v1-report/paired-by-seed-and-period.csv results/t02-dynamics-full-v1 results/t02-dynamics-full-report-v5 --full-campaign
- PYTHONPATH=src:. python scripts/run_dame_e01_synthetic.py results/dame-e01-synthetic-v1

### CI follow-up · 2026-12-22

The first remote pytest checks for PRs #19–#21 failed during collection because the
T02 transfer-analysis test imports PyTorch while the general CI job installs only
the lightweight development dependencies. The test now skips collection when
PyTorch is absent and is explicitly included in the neural CI job, where PyTorch
is installed. The test remains exercised in CI. No scientific code or protocol
changed.

Validation after the fix: local full suite 253 passed, 1 skipped; Ruff and
`git diff --check` passed. Remote Actions passed both `pytest` and `neural` jobs
on PR #19 (run 51195952943), PR #20 (run 51196483813), and PR #21 (run
51196546595). CI-only commits: T02 `264b7b80d71c61d97ab63a4f411d02d8a574f53f`,
T03 `9eab261b6cbe8f6abbf89c98018c8443fd18c809`, and E01
`3be70aa061ed8bc39b317a3d0756fa5a6bc61780`. All three PRs remain open and
unmerged. The two-worker start/four-worker resume campaign detail above remains
unchanged; no 2-vs-4 benchmark was run.

### Final autonomous campaign audit · 2026-12-22

See `reports/dame-autonomous-campaign/FINAL_REPORT.md` for the consolidated
evidence, nine directional contrasts, three asymmetries, costs, E00/E01 gate,
reproduction commands and pending human decision. Final local integrity pass
rehashed 6,000 T02 arm files (522,674,549 bytes) with zero mismatches. The only
campaign-source hash discrepancy is the post-start addition of CLI support for
four workers; removing that option reproduces the exact recorded runner hash.
The remote `AI_HANDOFF.md` blob was verified against the complete local file,
not a truncated excerpt.

The queue retains correct final states and artifact hashes, but historical T02
state-transition timestamps were not captured; no timestamps were reconstructed.
`TASK.md` remains the unrelated, older F1 task. T02.2/T02.3/T03.0 are complete;
E01 remains blocked by its frozen coverage gate, and real intervention remains
`REQUIRES_HUMAN_REVIEW`. No PR was merged.


## DAME Mission 02 · A00/A01 and E01.1

See reports/dame-e01-1/A00_AUDIT.md for the archived-source checks and
T02.3 fold-label erratum, and A01_QUEUE.md for the evidence-checked local
queue. T01 daily estimands match the reconstruction; all 120 prediction
files match their T02.2 replay. Prior session policy and archived outputs
are preserved. The 540 OOF rows in the original T02.3 fold table carry
the period response; T02.4 uses fold-specific outcomes.

E01.1 ran independent development, calibration and final simulation
streams under separate T01/T02 and D02/E00 designs. No method satisfied
all frozen gates. See reports/dame-e01-1/REPORT.md. Confirmatory D02 and
real T03 remain REQUIRES_HUMAN_REVIEW. No June access or real training.

### T02.4 — Diagnostic incremental value

See reports/dame-t02-4/REPORT.md. Ridge fits use existing artifacts only,
compare metadata, checkpoint, trajectory and combined families and respect
seed and fold holdouts. In-sample association improved, but trajectories
worsened chronological held-out RMSE in OOF and May for both availability
cutoffs. Sensitivities preserved this direction. No additional GRU
training or gradient collection was needed.

### E01.2 — Synthetic aggregation mechanism study

See reports/dame-e01-2/REPORT.md for matched scenarios and
reports/dame-mission02/FINAL_REPORT.md for the completed mission.
RAW and STRUCTURED benefited from stable observable auxiliary signals,
but both degraded with hidden, uninformative or inverted inputs. C01
simplex and P1 were evaluated separately. E01.1 failed its frozen criteria.
June and the external confirmatory recuts remain blocked, May remains
development, and historical B0 remains NOT_EVALUATED. E01.2 is exploratory.
All authorized Mission 02 queue tasks have manifested outputs. Real T03
and D02 confirmation still require explicit human review.

## DAME Mission 03 · IL/MTL only

The ICML 2027 investigation is scoped to independently trained and
multitask models, directed transfer among temporal configurations, task
properties, and optimization diagnostics. Keep all prior aggregation
experiments as future work. This turn used PR #24 as the unchanged
baseline and registered the new design and queue v3.
L01 identifies prior art in asymmetric MTL, task affinity, temporal
auxiliary scheduling and horizon-dependent optimization. The directional
asymmetry hypothesis was motivated by the already explored T01 results.

T05 verified the T01 IL population and found increasing label persistence
from B5 to B15, while IL skill decreases. T02.5 used original artifacts,
six directed pairs and chronological seed-held-out splits. A small early
gradient block worsened RMSE, including with matched effective degrees
of freedom. See reports/dame-t05 and reports/dame-t02-5.

T04 planned the whole LSTM/CNN1D/MLP matrix, then ran a synthetic-only
compatibility pilot. Paired initial states, batch orders and refit passed
on four artificial folds per architecture. Resumed and uninterrupted
predictions were exact. The plan is inspectable with --plan. The real
campaign remains REQUIRES_HUMAN_REVIEW and GRU was not rerun.

### Mission 03 completed studies

T06 ran the frozen nine-scenario synthetic MTL matrix. Reversing which
task receives training-label noise flipped the mean asymmetry but both
average directional gains were negative; all scenario A intervals were
descriptive and included zero. E01.3 planned the equal-pairs asymmetry
estimand, found AR-dependent power limits and reproduced HAC
undercoverage under serial dependence. Both were CPU-only and reused
no market-training data. See reports/dame-mission03/FINAL_REPORT.md.
The protected real-architecture, optimization-intervention and
confirmation gates remain under explicit researcher review.
