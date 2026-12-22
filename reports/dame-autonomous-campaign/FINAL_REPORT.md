# DAME — relatório consolidado da campanha autorizada

**Estado em 2026-12-22.** A fila T02.2, T02.3 e T03.0 está completa. E01 executou
os testes sintéticos previstos, mas seu gate de cobertura falhou; a intervenção
real permanece `REQUIRES_HUMAN_REVIEW`. Nenhum PR foi mesclado.

## 1. Integridade, escopo e preservação

O checkpoint de entrada foi T02.1, `research/dame-t02-checkpoint-gradients`,
`6d3af19`. T01 permaneceu congelado como referência. A campanha T02 preservou
loss, GRU, AdamW, inicializações, seeds 42–51, quatro folds, doze braços,
snapshot, `prior_session`, seleção pela perda da tarefa-alvo, orçamento e refit.
Não houve acesso a junho, alteração de rótulos, HPO ou treinamento com perda
modificada. Maio permaneceu desenvolvimento; disponibilidade histórica B0 segue
`NOT_EVALUATED`.

Auditoria local: 120 diretórios de braços encontrados; **6.000 arquivos e
522.674.549 bytes** foram verificados contra os hashes de integridade por braço,
sem divergências. As duas pastas de tentativa parcial da seed 44 continuam
preservadas separadamente. O manifesto de análise valida 3.360 checkpoints
exatos e 480 folds; as previsões, métricas e históricos de treino sem duração
conferem com T01. A reconciliação com T02.1 cobre 19.200 lotes, 38.400 linhas
de tarefa e 24.000 pares em `rtol=1e-7`, `atol=1e-10`.

O hash de código do runner registrado no manifesto difere do arquivo atual
somente na opção CLI de workers. A versão atual, com `--jobs 4`, ao remover a
opção 4 produz exatamente o hash original `1fea82e7…`; portanto a diferença é
operacional e posterior ao início da execução. O protocolo científico não
mudou. O benchmark controlado 2-vs-4 foi omitido a pedido do pesquisador: 29
braços completos com dois workers foram preservados; os restantes foram
retomados com quatro.

## 2. T02.2 — fidelidade e dinâmica dos gradientes

Foram observados 81.712 lotes fixos sem atualização e 35.481 atualizações AdamW
reais amostradas. As verificações cobrem parâmetros, buffers, gradientes
armazenados, estados do otimizador e scaler, RNG CPU/CUDA, gerador do loader e
modo dos módulos. A instrumentação não alterou os checkpoints ou resultados
originais segundo os controles definidos antes da coleta.

O resumo científico completo, incluindo épocas, fases, folds, métricas,
trajetórias e CSVs, está em `results/t02-dynamics-full-report-v5/` (artefatos
locais ignorados pelo Git). As figuras são `trajetorias-adamw.png`,
`trajetorias-piloto.png` e `transfer-vs-gradient-conflict.png`. O hash do
manifesto da campanha é `83c0a283…`; o do relatório é `d3123b55…`.

## 3. T02.3 — transferência direcional observacional

ΔBrier = MTL − IL; valores negativos favorecem MTL nesta amostra. As médias são
por seed, com folds OOF agregados antes; “pioras” é a contagem de seeds em que
ΔBrier foi positivo. A tabela mostra a fase fit. Refit, dispersões completas,
épocas, conflitos, cossenos, persistência e as fases separadas constam dos CSVs
acima. Nenhum intervalo desta tabela deve ser interpretado como confirmação.

| Contraste | OOF ΔBrier (DP) | OOF pioras/10 | Maio ΔBrier (DP) | Maio pioras/10 |
| --- | ---: | ---: | ---: | ---: |
| B5 ← B10 | −0,001456 (0,002152) | 2 | +0,000773 (0,001515) | 7 |
| B5 ← B15 | +0,000105 (0,001439) | 5 | +0,001247 (0,001580) | 7 |
| B5 ← B10+B15 | +0,000232 (0,002229) | 6 | +0,001241 (0,001081) | 9 |
| B10 ← B5 | −0,002205 (0,003998) | 2 | −0,001628 (0,000898) | 0 |
| B10 ← B15 | +0,000597 (0,003529) | 6 | +0,000901 (0,001202) | 7 |
| B10 ← B5+B15 | −0,001739 (0,003402) | 2 | −0,000381 (0,001772) | 5 |
| B15 ← B5 | −0,003632 (0,001689) | 0 | −0,000891 (0,003048) | 3 |
| B15 ← B10 | −0,001266 (0,002502) | 2 | −0,000456 (0,001701) | 2 |
| B15 ← B5+B10 | −0,003582 (0,002131) | 1 | −0,000863 (0,002540) | 3 |

Os sinais e a estabilidade variam por tarefa e período. A assimetria é o
contraste direcional de Brier (primeira direção menos a reversa), com as
diferenças de gradiente calculadas na mesma orientação:

| Assimetria | OOF ΔBrier assim. (DP) | Maio ΔBrier assim. (DP) |
| --- | ---: | ---: |
| B5/B10 | +0,000749 (0,004332) | +0,002401 (0,001520) |
| B5/B15 | +0,003737 (0,002322) | +0,002138 (0,003982) |
| B10/B15 | +0,001863 (0,003074) | +0,001357 (0,002343) |

São associações observacionais do mesmo pipeline. Não identificam causalidade,
não escolhem retrospectivamente braços ou seeds e não demonstram que os
diagnósticos acrescentem utilidade sobre T02.1. Âncoras intradiárias não foram
tratadas como IID. Fevereiro–abril é OOF exploratório; maio é desenvolvimento.

## 4. T03.0 — preparação metodológica

O protocolo revisa Weighted MTL estático, uncertainty weighting, GradNorm,
PCGrad, MGDA, CAGrad e projeção orientada à tarefa-alvo. As hipóteses incluem
transferência positiva, negativa e instável, diferenças de velocidade de
convergência e assimetria direcional. Os controles requerem inicialização,
minibatches, folds, seeds, seleção de checkpoint e refit pareados. Os testes
sintéticos validam identidades algébricas, não eficácia preditiva. Nenhuma
intervenção em pesos reais foi autorizada ou executada.

## 5. E01 — cobertura sintética e gate

O protocolo congelado testou 48 células, com 512 repetições e 1.499 draws
internos. A cobertura conjunta observada variou de **0,059 a 0,883**, abaixo do
nível nominal 0,95. As identidades matemáticas sintéticas passaram: no fixture
pareado, ganho analítico de Brier 0,003600 e observado 0,003560, erro absoluto
0,000040 abaixo da tolerância declarada 0,001; os especialistas redundantes
foram duplicados exatamente.

E00 já mostrava subcobertura em parte de sua grade (75,4%–95,9%, incluindo
88,1% no perfil de referência). E01 não calibra cobertura em dados de mercado.
O procedimento não foi ajustado após observar os resultados. O gate continua
fechado para inferência confirmatória; não se deve trocar blocos, margem ou
método olhando os resultados. A fila mantém `E01-synthetic=BLOCKED` e
`DAME-real-intervention=REQUIRES_HUMAN_REVIEW`.

## 6. Custo e execução

| Medida observada | Valor |
| --- | ---: |
| Braços T02 | 120 (12 × 10 seeds), quatro folds cada |
| Tempo entre primeiro e último braço concluído | 40 min |
| Soma de durações por braço | 2,149 h |
| Throughput agregado no intervalo de parede | aproximadamente 180 braços/h |
| GPU: amostras; VRAM máxima; temperatura máxima | 310; 2.804 MiB; 53 °C |
| Utilização GPU média; p95 | 65,95%; 95% |
| Pico RSS amostrado; RAM disponível mínima | 8.852 MiB; 18.334 MiB |
| Diretório de saída T02 | 0,488 GiB |

O monitoramento disponível começa durante a retomada com quatro workers;
esses dados não constituem comparação controlada com dois. Nenhum processo de
treinamento T02 estava ativo na auditoria final. O hardware não foi submetido a
novo benchmark.

## 7. Fila, publicação e validação

`experiments/dame-autonomous-queue.json` registra dependências, estados,
tentativas, hashes, logs, checkpoints e condições de parada. Os hashes dos
artefatos T02/T03/E01 foram recalculados e conferem. A fila não contém eventos
históricos de transição para as tarefas T02; esses horários não foram
reconstruídos nem inventados. O código da fila registra eventos para transições
futuras. `TASK.md` neste checkout ainda descreve uma tarefa F1 antiga; esta
missão foi conduzida segundo o pedido explícito e os protocolos T02/T03/E01.

Branches/PRs permanecem abertos, sem merge:

| PR | Branch | Revisão auditada antes do relatório | CI |
| --- | --- | --- | --- |
| [#19](https://github.com/dreyvinixz/EnsembleLearning/pull/19) | `research/dame-t02-training-dynamics` | `264b7b80` | pytest e neural passaram |
| [#20](https://github.com/dreyvinixz/EnsembleLearning/pull/20) | `research/dame-t03-method-protocol` | `9eab261b` | pytest e neural passaram |
| [#21](https://github.com/dreyvinixz/EnsembleLearning/pull/21) | `research/dame-e01-synthetic` | `89e62df0` (base da revisão final) | pytest e neural passaram |

O relatório e o handoff foram adicionados em commits posteriores na mesma branch;
o SHA atual da branch está no estado do PR #21.

A correção de CI mantém o teste de análise T02 no job que instala PyTorch e o
ignora apenas no job geral sem PyTorch. O teste direcionado, a suíte local
(253 passed, 1 skipped), Ruff e `git diff --check` passaram; os três PRs também
passaram nos dois jobs remotos após os updates.

## 8. Reprodução e decisão pendente

Com os mesmos artefatos locais, a campanha já concluída pode ser revalidada sem
novos treinamentos com `--resume`; não usar isso como benchmark:

```bash
source /home/ginfolab/EnsembleLearning/.venv/bin/activate
export PYTHONPATH=src:.
SNAPSHOT=/home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/win_2026_single_contract_sequence_jan_may_v1.csv
python scripts/run_dame_t02_dynamics.py \
  ../t01-robustness/results/t01-robustness-v1 \
  ../t01-robustness/results/t01-robustness-v1-report \
  ../t02-checkpoint-gradients/results/t02-checkpoint-collection-v1 \
  "$SNAPSHOT" results/t02-dynamics-full-v1 --jobs 4 --resume
python scripts/report_dame_t02_dynamics.py \
  ../t01-robustness/results/t01-robustness-v1 \
  ../t02-checkpoint-gradients/results/t02-checkpoint-collection-v1 \
  ../t01-robustness/results/t01-robustness-v1-report/paired-by-seed-and-period.csv \
  results/t02-dynamics-full-v1 results/t02-dynamics-full-report-v5 --full-campaign
python -m pytest -q tests/test_dame_research_queue.py \
  tests/test_dame_t02_dynamics.py tests/test_dame_t02_transfer_analysis.py \
  tests/test_dame_t03_synthetic.py
```

**Próxima decisão humana:** antes de qualquer intervenção real, revisar e
pré-registrar um método inferencial que demonstre cobertura na grade sintética
relevante, pedir avaliação independente do gate e autorizar explicitamente o
protocolo real. Até lá, a conclusão científica é exploratória: há transferências
positivas e negativas dependentes da direção e do período, mas não há evidência
confirmatória nem autorização para avançar com perda modificada.
