# AI handoff — 2026-11-23

## Task E1 — triagem interna de seleção/PCA — 2026-11-30

- Branch de pesquisa `research/feature-selection-screening-v1` criada sobre o HEAD especificado `a9da886cc85917312a3499593151bb7bbfb8c870`. A Task E1 está em preparação; o protocolo congelado está em `docs/feature-selection-screening-v1.md` e deve estar commitado antes de qualquer fit real.
- Integridade verificada por SHA-256 para F0 local (`f9910726...4069ff`), F1 v2 (`ad690c58...b8294`) e o manifesto F1 (`c8131f73...29cbf`). Ainda não foram carregadas linhas nem ajustado seletor/classificador real. O runner agora carrega e faz parse dos mesmos bytes do snapshot validado e rejeita DataFrame substituto; foram preparados testes sintéticos de regressão.
- Correções adicionais: mRMR usa MI normalizada pelo maior MI de treino, com caso all-zero explícito; Boruta é documentado como variante simplificada, não BorutaPy; PCA recebe os valores de origem e seu teste sintético compara projeção tabular com projeção temporal, incluindo máscara.
- Verificação sintética local antes da rodada: 17 passed, 1 skipped (PyTorch opcional); Ruff passou. CI ainda não foi executado para a branch E1. Nenhum fit real foi iniciado. A disponibilidade histórica B0 permanece `NOT_EVALUATED`.
- Próximos passos: publicar o commit do protocolo e ajustes, obter CI verde, implementar a triagem interna sem materializar blocos externos, e verificar disponibilidade do servidor Linux para preservar os transformadores fora do Git. Se o servidor não puder ser alcançado, registrar o bloqueio de persistência sem alegar que foi cumprida.
- Atualização da publicação: helpers sintéticos para folds internos Jan–Abr, digest determinístico de chaves e ranking médio F4 foram adicionados. O CI do commit do protocolo (`46474397122`) encontrou hash estático em uma fixture neural sintética; a fixture agora deriva SHA-256 dos bytes do CSV temporário. Suíte completa local: 89 passed, 7 skipped; Ruff e `git diff --check` passaram com basetemp dentro do workspace. A tentativa com diretório temporário padrão do Windows falhou por acesso negado ao diretório pytest compartilhado. CI do novo HEAD e PR para `main` pendentes. Isto é revisão parcial: runner/artifacts ainda faltam, não houve leitura de linhas F0/F1 nem ajuste real; branch não está pronta para merge.
- Publicação verificada: commit `1eddc9c` enviado para `origin/research/feature-selection-screening-v1`; PR draft #16 aberto para `main` (`https://github.com/dreyvinixz/EnsembleLearning/pull/16`). GitHub Actions run `46475860625` terminou com os jobs `pytest` e `neural` aprovados. HEAD local/remoto confirmado em `1eddc9c`; a edição do usuário em `TASK.md` segue modificada e fora do commit. Próximo: implementar runner e artefatos E1, validar e executar somente fits nas divisões internas autorizadas, persistir transformadores no servidor isolado e manter o PR como draft até conclusão e revisão. Nenhum fit real ocorreu nesta atualização.
- Continuação local: runner em `scripts/run_feature_selection_screening.py` permanece em desenvolvimento e não versionado. Foram corrigidos o acesso ao alvo na checagem de classes e a ausência do candidato F3 MI 10m; leitura limitada por data e testes sintéticos foram acrescentados. Ruff passou e 12 testes direcionados passaram. O runner ainda precisa de revisão integral e validação integrada antes de qualquer fit real; não há resultados experimentais desta etapa. O checkout contém alterações locais não commitadas em contrato, seletor e testes, além de `TASK.md` do usuário. Preservar estas alterações ao retomar.
- Leitura real limitada a Jan–Abr, com hash dos arquivos completos: 41.898 linhas em cada snapshot, 21 atributos F0 e 51 F1, chaves e rótulos comparados entre representações. Não houve fit. Corrigida a geração da frequência por atributo e adicionada verificação da ordem das chaves. Testes direcionados: 20 passed, 1 skipped; Ruff passou. O runner ainda necessita validação integrada e persistência de resultados antes de ser considerado pronto. `TASK.md` segue fora do commit.
- Servidor `ginfolab-maquinario`: clone separado em `/home/ginfolab/EnsembleLearning-screening-v1-run`, commit `b5ec77e`, e cópias dos dois snapshots verificadas com hashes autorizados. O manifesto versionado no clone tinha bytes diferentes (normalização de fim de linha); foi substituído pela cópia local, com hash autorizado `c8131f73...29cbf`. O checkout preexistente do servidor não foi modificado. Uma inspeção de âncoras Jan–Abr sem fit está em execução na sessão local `71444`; conferir seu estado antes de repetir. CI do commit `b5ec77e` estava em execução na última consulta. Ainda não há ajuste ou resultado experimental.
- A inspeção `71444` terminou com sucesso: contagens de treino/validação para 5m, 10m, 15m respectivamente são fold01 7679/2194, 7662/2188, 7639/2194; fold02 13949/3840, 13902/3826, 13875/3830; fold03 22590/5342, 22529/5328, 22477/5326; fold04 29511/7505, 29436/7477, 29373/7467. A elegibilidade difere entre horizontes. Inspeção sem fit; validar o fluxo completo sintético antes da execução experimental.
- CI `b5ec77e` passou nos eventos push e PR (runs `46478531142` e `46478543717`). O runner recebeu checkpoint após cada classificador e candidato bloqueado; a escolha por MCC agora compara candidatos dentro de cada fold/horizonte/classificador. Testes sintéticos novos verificam frequência, desempate e serialização/releitura PCA; 7 testes direcionados e Ruff passaram. Falta validação sintética integrada do fluxo completo antes dos fits reais. O servidor ainda está no commit anterior; atualizar somente o clone isolado após publicar as correções e preservar o manifesto de bytes autorizados.
- O fluxo de um fold sintético passou cobrindo as famílias do runner e os três horizontes; para rapidez, o teste substitui Boruta por uma implementação simulada, limita k e usa apenas LR. Não prova a execução real completa nem os gráficos. A triagem real deve ser iniciada no clone isolado após sincronizar o código e verificar o manifesto autorizado, com resultados/transformadores fora do Git e acompanhamento dos checkpoints.
- Triagem real iniciada no clone isolado do servidor em commit `5d2654a`, processo Linux PID `38908`; saída `/home/ginfolab/feature-selection-screening-v1/`, log `run.log` e objetos `fitted/`. Manifesto F1 conferido após fast-forward. Primeira consulta: processo ativo, 82 linhas de métricas no fold01 (baselines, PCA, MI e mRMR), nenhum resultado consolidado ainda. Verificar o mesmo PID e o log antes de considerar reinício; o runner salva checkpoints incrementais, mas não oferece retomada automática. Não houve avaliação externa OOF, maio, junho ou fontes externas.
- Consulta subsequente: PID `38908` ativo, 96 linhas no fold01, incluindo L1 e RFE; log contém avisos de depreciação do scikit-learn, sem traceback observado. CI do commit anterior `7fb38c0` passou; os dois runs do commit de execução `5d2654a` ainda estavam em andamento na consulta. Continuar acompanhando o mesmo processo e preservar seus checkpoints.
- CI de `5d2654a` passou nos eventos push e PR (`46479284994`, `46479295393`). PID `38908` segue ativo, com CPU acumulando; no último checkpoint ainda havia 96 linhas no fold01 e Boruta/F4 e folds posteriores pendentes. Máximos parciais de MCC não são comparação final; não escolher candidatos até concluir o orçamento previsto.
- PID `38908` permanece ativo e o checkpoint avançou para 110 linhas; Boruta 5m do fold01 concluiu. Scikit-learn instalado mantém a penalidade explícita L1 apesar do aviso de depreciação. Foi acrescentada localmente saída de Jaccard por par de folds, com teste sintético; como o processo em andamento usa código anterior, aplicar a consolidação atualizada somente após conclusão e preservar o manifesto e os agregados originais.
- Enquanto PID `38908` continua ativo, foi preparado `scripts/audit_feature_selection_screening.py` para checar arquivos, cobertura de configurações/classificadores por fold e horizonte, igualdade dos digests e hashes dos agregados e transformadores no servidor. O teste sintético confirma rejeição de diretório incompleto; Ruff passou. Executar a auditoria somente após a consolidação, no host que contém o manifesto dos transformadores. O processo em execução ainda não terminou; não substituir seus arquivos nem reiniciá-lo.
- PID `38908` segue ativo; checkpoint chegou a 124 linhas no fold01, incluindo Boruta 5m/10m. Em paralelo, foram preparados relatório com escolhas por fold e gráfico de MCC por configuração, além de `scripts/consolidate_feature_screening.py`: ele exige manifesto completo, confere hashes de origem e cria saída separada, preservando a rodada original. Nove testes de screening e Ruff passaram; o CLI de consolidação foi carregado com `--help`. Após a execução, sincronizar o código num local separado e executar a consolidação e auditoria sem alterar a origem.
- Para a apresentação de hoje, gerada prévia identificada como incompleta em `reports/feature-selection-screening-v1-preview/PREVIA.md`, a partir de cópia do checkpoint com 240 registros concluídos e hash registrado no documento. A prévia contém cobertura e maiores MCCs disponíveis, sem alegar conclusão ou superioridade. PID `38908` seguia ativo na consulta; resultados finais e auditoria continuam pendentes. Teste sintético de consolidação verificou hash da origem e preservação dos arquivos.
- Verificação posterior: fold01 registrou os seis métodos e F4; fold02 em andamento, PID `38908` ativo. O hash local do checkpoint da prévia corresponde ao documento. A geração dos quatro PNGs foi executada com sucesso sobre cópias parciais em `/home/ginfolab/feature-screening-plot-check`; estes arquivos são apenas teste de geração, não consolidação final. CI do HEAD de publicação estava em andamento na consulta.
- Verificação do checkpoint com 240 resultados: para cada fold/horizonte presente, todos os candidatos registrados têm a mesma contagem e o mesmo digest de treino e validação; nenhum classificador registrado foi marcado como não convergente. PID `38908` segue usando CPU no fold02. Um teste sintético completo da auditoria agora cobre matriz de candidatos, divergência de chaves e alteração de hash de artefato ajustado. A verificação não substitui a auditoria do resultado final.
- Para acelerar a apresentação, com 16 núcleos e memória disponível verificados no servidor, iniciados folds 03 e 04 em processos separados (`40967` e `40968`) usando o mesmo runner `5d2654a`, mesmas sementes e parâmetros, e `scripts/run_screening_single_fold.py` como filtro de fold. Saídas intermediárias isoladas em `/home/ginfolab/feature-selection-screening-v1-fold03` e `...-fold04`; o processo original `38908` permanece ativo. Manifesto F1 novamente conferido. Os relatórios desses diretórios são intermediários de um único fold e não representam a rodada completa. Verificar os três PIDs antes de repetir qualquer execução; a consolidação deverá registrar a origem de cada fold e conferir hashes, parâmetros e ausência de duplicatas.
- Preparado `scripts/assemble_feature_screening_folds.py` para unir folds 01/02 do processo original com folds 03/04 paralelos em novo diretório, sem refit. Ele exige grade completa, split digests compatíveis, fontes distintas, hashes dos snapshots e dos manifestos paralelos, commit e versões esperados, e copia transformadores com manifesto próprio antes de gerar relatório e executar auditoria. Testes direcionados de proteção contra sobrescrita e de auditoria passaram; Ruff passou. Ainda não executado com resultados reais: processos `38908`, `40967`, `40968` estavam ativos com 254, 96 e 96 registros respectivamente na consulta. A união completa precisa ser testada e auditada após conclusão das fontes.
- Teste sintético integrado da união passou com quatro folds e fontes distintas, incluindo exclusão de fold duplicado da fonte original e auditoria de saída. O teste revelou risco de incluir `manifest.json` no próprio mapa de hashes quando já existisse; a geração agora exclui manifesto e auditoria desse mapa. Ruff passou. Os três processos seguem ativos; última contagem 268/96/96. O teste simula gráficos e transformadores e não equivale à auditoria real após conclusão.
- Auditoria da grade reforçada para rejeitar duplicação de resultados de classificador e de bloqueios para uma configuração. Testes sintéticos de matriz completa, chaves, hash alterado, duplicação e união passaram; Ruff passou. Última consulta aos PIDs `38908`, `40967` e `40968`: todos ativos; os folds 03/04 continuam na etapa computacionalmente cara. Manter execução e conferir os mesmos PIDs e manifestos antes de consolidar.
- Criada prévia parcial ampliada em `reports/feature-selection-screening-v1-preview-v2/PREVIA.md`, com 460 resultados disponíveis dos quatro folds. Checkpoints copiados das três fontes são preservados em `reports/feature-selection-screening-v1-preview-v2-inputs/`, com hashes e seleção de fold em `sources.json`. A prévia continua incompleta, não é ranking final nem evidência confirmatória. Teste sintético da combinação por fonte/fold passou, assim como Ruff.
- Auditoria agora compara também os valores exatos das configurações com a grade congelada; o fold01 do checkpoint real parcial passou nessa verificação. O manifesto da união registra parâmetros resolvidos dos classificadores e versões. Testes sintéticos de grade e união passaram; Ruff passou. Na última consulta os processos `38908`, `40967` e `40968` seguiam ativos com 384/110/96 linhas; o original já avançou ao fold03, portanto os folds 01/02 devem ser verificados pelos splits/checkpoints antes da união final.
- A grade completa dos folds 01 e 02 no checkpoint original passou em `audit_grid` (zero falhas) e `split_digests.json` contém três registros de igualdade F0/F1 para cada um. Os hashes das três fontes e do checkpoint combinado da prévia v2 também conferem. Processos `38908`, `40967` e `40968` permaneciam ativos na consulta; folds 03 e 04 continuam pendentes. Isso não é a auditoria final de artefatos.
- Preparada auditoria complementar em `scripts/audit_feature_screening_results.py` para faixas e finitude das métricas, gap MCC, contagens e tempos, cardinalidade dos suportes, compartilhamento F2/F4 e variância/loadings PCA. Teste sintético detectou valores e gap inválidos; verificação numérica dos 460 registros da prévia passou. Executar a auditoria completa nos agregados finais antes de afirmar conclusão; os processos reais seguiam ativos na última consulta.
- Cópias dos agregados dos folds 01/02 passaram na auditoria detalhada (`audit_details`, filtros explícitos): métricas, cardinalidade dos suportes, compartilhamento F2/F4 e 30 componentes PCA por fold. Ruff e teste sintético da auditoria passaram. Os folds 03/04 continuam em execução; esta verificação parcial não substitui a auditoria dos quatro folds e dos hashes finais.
- A união exige agora aprovação tanto da auditoria da grade/hashes quanto da auditoria detalhada; os dois JSONs recebem hashes no manifesto, e alteração posterior é detectada. Testes sintéticos da união e da matriz passaram; Ruff passou. Na última consulta, PIDs `38908`, `40967`, `40968` ativos e checkpoints com 384/120/110 registros. Nenhum processo foi reiniciado.
- Ferramentas de união/auditoria copiadas para `/home/ginfolab/feature-screening-assembly-tools` e quatro hashes SHA-256 conferidos com os arquivos locais. CLI carregou no ambiente do servidor; auditorias de grade e detalhes dos folds 01/02 passaram novamente nesse ambiente. Os três processos permaneciam ativos, última contagem 390/124/110; não executar união até os manifestos dos dois folds paralelos existirem e a grade de 01/02 estar completa.
- A união foi ampliada para registrar no manifesto hashes dos quatro scripts de consolidação/auditoria; teste sintético de união passou e Ruff corrigiu a ordenação de imports. Antes da união real, atualizar somente a cópia das ferramentas no diretório isolado e conferir novamente os hashes. Os PIDs `38908`, `40967`, `40968` permaneciam ativos na última consulta; fontes paralelas ainda sem manifestos completos.
- A união exporta agora `boruta_features_by_fold.csv` a partir dos objetos ajustados, preservando as categorias confirmado, rejeitado e tentativo; detecta sobreposição ou ausência de seletor para candidato concluído. Para bloqueio sem objeto serializado registra explicitamente a ausência. Teste sintético das três categorias e teste de união passaram; Ruff passou. PIDs reais seguem ativos; contagem mais recente 398/124/120. Atualizar e conferir ferramentas isoladas antes da união.
- A exportação Boruta foi executada em cópia separada com objetos reais disponíveis; confirmou partições de 51 atributos nos três horizontes dos folds 01/02 e no 5m do fold03. As três categorias estão presentes; nenhuma alteração foi feita nos checkpoints da rodada. Os processos seguem ativos e a extração final deve ser repetida na união com todos os folds.
- Relatório da consolidação foi adaptado para português e informa explicitamente os folds presentes; a geração dos quatro gráficos e de relatório com dois folds foi verificada novamente em cópia de teste no servidor. Teste de resumo e Ruff passaram. PIDs `38908`, `40967`, `40968` seguem ativos; folds 03/04 tinham 124 registros cada na consulta. Atualizar `run_feature_selection_screening.py` na pasta de ferramentas isolada e conferir hash antes da união; não alterar o runner dos processos em execução.
- Fold03 paralelo concluiu em `/home/ginfolab/feature-selection-screening-v1-fold03` com 144 registros; PID `40967` terminou e manifesto foi gerado. Auditoria de grade: zero erros; auditoria detalhada: PASS; hashes dos agregados, manifesto de objetos e todos os objetos/sidecars conferem. Folds 01/02 passaram nas auditorias parciais anteriores. PID `40968` do fold04 e PID original `38908` continuam ativos; aguardar fold04 e repetir as verificações antes da união.
- Prévia v3 em `reports/feature-selection-screening-v1-preview-v3/PREVIA.md` registra 556 resultados: 144 em cada fold 01–03 e 124 no fold04, ainda incompleto. `audit_grid` passou para folds 01–03 e a auditoria numérica dos 556 registros retornou zero erros; fontes e hashes estão em `preview-v3-inputs/` e `sources.json`. A prévia permanece exploratória e não substitui a consolidação final.
- A união agora exige hash conhecido do wrapper que selecionou os folds paralelos e verifica seed 42 e protocolo nos manifestos das fontes. O hash do wrapper no servidor conferiu com a cópia local; teste sintético cobre rejeição de wrapper alterado, e Ruff passou. O fold04 (`40968`) seguia ativo, sem manifesto, na última consulta. Atualizar script de união na pasta isolada antes de executar a consolidação.
- O manifesto da união também registra parâmetros resolvidos dos estimadores usados diretamente após PCA, além dos pipelines de referência; teste sintético de união passou e Ruff passou. O fold04 seguia ativo na última consulta. Atualizar e conferir a ferramenta isolada antes da união.
- Fold04 concluiu Boruta 15m e estava finalizando classificadores F4 na última leitura. Relatório explica que tempos de seletores compartilhados não devem ser somados, que F4 reutiliza MI e que convergência RFE cobre apenas o estimador final. Gráficos de MCC e Jaccard foram redesenhados e inspecionados visualmente em cópia parcial; frequência exclui baselines e PCA. Ruff e teste de resumo passaram. Atualizar o script de relatório na pasta de ferramentas isolada antes da união e aguardar manifesto do fold04.

### Fechamento da execução E1 — 2026-11-30

- Execução real completada em quatro folds internos Jan–Abr: 576 registros, 144 por fold; 24 escolhas MCC locais. Foram usados apenas F0/F1 autorizados, seis famílias de seleção/PCA e os classificadores fixos. Não houve avaliação externa OOF, maio/junho, fontes externas, neural, DAME ou PnL. B0 histórico continua `NOT_EVALUATED`.
- Consolidação final no servidor: `/home/ginfolab/feature-selection-screening-v1-assembled-v6`. Auditoria de grade e auditoria detalhada passaram; 220 objetos ajustados conferem com o manifesto. Cópias imutáveis dos 17 snapshots de agregados/fontes usadas ficam em `evidence/source_snapshots/`, com SHA-256 ligado ao manifesto. O manifesto distingue o hash do runner efetivamente executado do hash do gerador de resumos. Os objetos ajustados e essas cópias não foram baixados para o Git.
- Os 12 ajustes Boruta terminaram 30 iterações com atributos tentativos. Registrados como bloqueio de convergência em 24 linhas (dois classificadores por ajuste); as métricas usam exclusivamente o suporte confirmado e Boruta foi excluído das 24 escolhas. O resumo e relatório são descritivos, sem alegação de superioridade.
- Exportados para `reports/feature-selection-screening-v1/` apenas 16 agregados, quatro figuras e manifests/auditorias; os 19 arquivos foram conferidos contra todos os hashes SHA-256 do servidor. `RESUMO.md` contém a síntese para apresentação e `REPORT.md` traz os detalhes.
- Suíte Linux em clone temporário isolado: 134 passed; Ruff nos scripts/testes alterados e `git diff --check` passaram. Teste direcionado final da consolidação após acrescentar o caminho do servidor e o hash do runner: 1 passed. A tentativa inicial de teste Windows não coletou por falta de `joblib` no Python desse checkout. Push e PR do commit `766a7d0` passaram nos jobs `pytest` e `neural` (runs `46490717439` e `46490726644`).
- O processo duplicado `38908` foi encerrado após auditar e preservar os quatro folds; não havia trabalho adicional necessário. Branch `research/feature-selection-screening-v1`; manter a edição preexistente de `TASK.md` fora de stage/commit. PR #16 para `main` está aberto e os checks do head `766a7d0` passaram; não mesclar sem revisão humana.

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
