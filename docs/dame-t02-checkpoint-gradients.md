# DAME T02.1 · Gradientes em checkpoints do T01

Diagnóstico observacional da GRU com os 12 braços, dez seeds e quatro folds
congelados pelo T01. Usa as partições de treino com prior_session e verifica a
identidade dos artefatos antes da coleta. Fevereiro–abril é OOF exploratório.
Maio continua sendo desenvolvimento separado. O piloto histórico de B5 usa
snapshot e permanece em uma série separada. Disponibilidade histórica B0
continua NOT_EVALUATED.

## Desenho

O manifesto em `experiments/dame-t02-checkpoint-gradients.json` fixa cinco
estados por seed, fold e braço. São eles a inicialização do ajuste interno,
o melhor checkpoint interno, a última época interna, a inicialização do refit
e o checkpoint final de refit. O estado inicial é reconstruído a partir da
seed e conferido pela assinatura T01 do encoder e da cabeça do alvo. O estado
fit_last do T01 guarda somente pesos e época. Seu vínculo com o
pré-processamento interno vem do hash no manifesto, da partição reconstruída
e da verificação do normalizador do checkpoint interno selecionado. O refit
é verificado contra o seu próprio normalizador e contra o checkpoint refit_last.

Cada fold e fase tem oito lotes fixos de 256 âncoras, sorteadas sem reposição
com seed comum aos braços e seeds da campanha. A ordem, rótulos dos três
horizontes e índices das janelas entram no hash de lote. Os pesos de classe
vêm da partição de treino completa da fase. Cada linha de estado registra a
época e as atualizações históricas derivadas do número de lotes por época do
T01. São 2.400 estados e 19.200 avaliações estado–lote. Usa o mesmo cálculo de
gradientes por tarefa da instrumentação T02 existente. O diagnóstico usa
autograd.grad em vez de preencher .grad. Não instancia otimizador. A execução
verifica os pesos e buffers antes e depois de medir cada estado.

Se g_h é o gradiente da perda da tarefa h no encoder, a norma é ||g_h||_2.
Para um auxiliar, o relatório mede ||g_aux||/||g_alvo|| e a projeção em
g_alvo/||g_alvo||. Para o conjunto, uma referência útil é a projeção relativa
da média, <mean(g),g_alvo>/||g_alvo||², igual a 1 no IL com gradiente não nulo.
Cancelamento é 1 − ||Σg||/Σ||g||. Cosseno negativo é conflito local. Em normas
zero, os quocientes indefinidos são vazios no CSV. Separar ajuste interno e
refit, inclusive ao comparar projeções e razões com IL.

## Reprodução

Na raiz do repositório, com o ambiente PyTorch CUDA e matplotlib. Aponte as
variáveis para a campanha T01 local, a análise consolidada, o snapshot fixado
pelo T01 e a pasta dos logs históricos. Os destinos devem ser novos.

```bash
export PYTHONPATH=src:.
python scripts/run_dame_t02_checkpoints.py \
  "$T01_CAMPAIGN" "$T01_ANALYSIS" "$SNAPSHOT" results/t02-checkpoint-benchmark-v1 --benchmark
python scripts/run_dame_t02_checkpoints.py \
  "$T01_CAMPAIGN" "$T01_ANALYSIS" "$SNAPSHOT" results/t02-checkpoint-collection-v1 --jobs 2
python scripts/report_dame_t02_checkpoints.py \
  results/t02-checkpoint-collection-v1 results/t02-checkpoint-benchmark-v1 \
  "$T01_ANALYSIS/paired-by-seed-and-period.csv" "$T02_HISTORICAL_PILOT" \
  results/t02-checkpoint-report-v1
```

O benchmark mede quatro braços B5 de seed 42 em dois folds, com conjuntos
idênticos para 1, 2 e 3 processos e telemetria global da GPU a cada 0,25 s
mais o custo da consulta. O runner confere as saídas numéricas (tolerância
relativa 1e-7 e absoluta 1e-10), lotes e hashes dos estados entre configurações.
A escolha de dois processos considera que a diferença de tempo para três foi
menor que 0,02 s e o pico de VRAM foi menor com dois. O mínimo bruto também
fica registrado no manifesto. O tempo de coleta inclui os workers e exclui
a verificação prévia dos hashes. RSS e memória CUDA do PyTorch são picos de
cada processo. VRAM e utilização via nvidia-smi refletem todo o dispositivo.

## Análise e limites

A unidade descritiva é seed, fold, braço e estado. Agregados temporais ponderam
os folds pelo número de pregões do contraste T01. O relatório junta os nove
contrastes e três assimetrias aos diagnósticos por fold e período, além de
comparar cada braço triplo com seus dois braços de auxiliar único. Diferenças
de épocas e atualizações versus IL acompanham os resultados. Correlações
descritivas por contraste e correlações de ranks centrados por contraste
descrevem associação com ΔBrier, sem testes baseados em independência dos lotes.

Os cinco estados são instantâneos. O refit reinicializa o modelo e não continua
a trajetória do ajuste interno. Uma direção favorável nos gradientes locais
não identifica efeitos de intervenções, de pesos adaptativos, de retorno
financeiro ou de generalização a arquiteturas diferentes. Dados, checkpoints
e tabelas por lote ficam na árvore local ignorada pelo Git.
