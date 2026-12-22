Warning: truncated output (original token count: 29843)
Total output lines: 965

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
- `scripts/auditar-cobertura-intradiaria.py` generated read-only local `data/b3_win/auditoria-cobertura-win-2026.csv`, 377 observed contract-days, 540 expected clock minutes per regular session, g…19843 tokens truncated… passed (no model training). F0 SHA matched the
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
