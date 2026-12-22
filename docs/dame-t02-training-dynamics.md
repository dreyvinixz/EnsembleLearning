# DAME T02.2 · Piloto longitudinal

A base é o T02.1 (6d3af19), que analisa checkpoints do T01. A entrega atual
reproduz os quatro braços IL B15, B15 ← B5, IL B10 e B10 ← B15 na seed 42,
com os quatro folds. A matriz científica preserva os 12 braços e dez seeds
do T01. A autorização atual cobre o piloto sem benchmark. A campanha
completa permanece desabilitada. Junho é reservado, maio é desenvolvimento
separado e a disponibilidade histórica B0 continua NOT_EVALUATED.

## Instrumentação

O observador é opcional. Na ausência dele, o runner T01 continua usando as
mesmas operações. O piloto usa GRU FP32, AdamW, os dados, a ordem do loader,
a inicialização, o critério de seleção, os orçamentos e as perdas do T01.
O refit reinicia os pesos. A sondagem é retomada para o refit conforme o
contrato existente. Nenhuma intervenção é aplicada aos gradientes.

- Lotes fixos são os oito lotes T02.1 em cada fold e fase, na inicialização e
  após cada época. O selecionado e o final apontam para as respectivas épocas
  já observadas. Épocas internas e de refit formam séries separadas. O
  cálculo com autograd.grad não executa passos nem preenche .grad.
- Lotes reais são o primeiro, cada 32º contado a partir do primeiro e o
  último lote de cada época. Os gradientes individuais saem do grafo original,
  antes do backward e do step originais. O observador mede a diferença de
  parâmetros do encoder após o AdamW, sem substituí-lo.
- O manifesto congela essa cadência apenas para o piloto. Os hashes antes e
  depois da observação cobrem pesos, buffers, gradientes armazenados, RNG,
  gerador do loader, otimizador e scaler. O modo dos módulos é conferido.
  O contador AdamW é validado nos estados de época e nos passos amostrados.
- Os logs separam losses ponderadas, normas, produtos internos, cossenos,
  conflitos, razões de magnitude, projeções e cancelamento da média. Para
  passos reais acrescentam norma do deslocamento e cossenos com o negativo
  dos gradientes-alvo e médio. Normas zero produzem quocientes indefinidos
  explícitos, e valores não finitos interrompem a validação.

## Reprodução

Na raiz da branch, use o ambiente PyTorch CUDA e matplotlib. Aponte as
variáveis para a campanha original, a consolidação T01, a coleta T02.1 e o
snapshot Jan–Mai fixado no manifesto.

~~~bash
export PYTHONPATH=src:.
python scripts/run_dame_t02_dynamics.py \
  "$T01_CAMPAIGN" "$T01_ANALYSIS" "$T02_1_COLLECTION" "$SNAPSHOT" \
  results/t02-dynamics-pilot-v1 --jobs 2
python scripts/report_dame_t02_dynamics.py \
  "$T01_CAMPAIGN" "$T02_1_COLLECTION" "$T01_ANALYSIS/paired-by-seed-and-period.csv" \
  results/t02-dynamics-pilot-v1 results/t02-dynamics-report-v1
~~~

O piloto usa dois workers como decisão operacional, sem inferir a
configuração ótima. O argumento --resume verifica identidade e hashes,
reutiliza braços completos e recomeça apenas braços não publicados em
diretórios isolados. As tentativas incompletas são preservadas para inspeção.
O relatório exige igualdade exata com o T01, exceto campos de duração, e
reconcilia os lotes, pesos e geometria comuns com T02.1 a rtol 1e-7 e atol
1e-10. É a mesma tolerância já usada para gradientes T02.1 na RTX 5060 Ti.
Os logs, checkpoints e dados por lote ficam locais.

## Leitura científica

O piloto demonstra a fidelidade e produz curvas exploratórias, separadas
por fase e período. Com uma seed e duas comparações direcionais, ele não
decide se diagnósticos longitudinais acrescentam informação preditiva em
relação aos checkpoints. A persistência é observada nos mesmos lotes e
pares de épocas consecutivas. A duração efetiva fica explicitada em épocas
absolutas e progresso normalizado. O deslocamento AdamW inclui momentos
e weight decay e não atribui causalidade a uma tarefa.

## Campanha longitudinal ampliada

A extensão completa agora reproduz os 12 braços do T01, seeds 42–51 e quatro folds. Cada um dos
120 trabalhos executa as fases probe e final/refit; seleção e orçamento permanecem definidos
apenas pelo pipeline T01. O relatório valida 3.360 payloads de checkpoint exatamente e
reconcilia 19.200 diagnósticos de lote, 38.400 linhas de tarefa e 24.000 pares com T02.1.

A execução foi interrompida após 29 trabalhos completos com dois workers, por solicitação do
pesquisador, e retomada com quatro. Os 29 trabalhos completos foram verificados e reutilizados;
dois diretórios de probe incompletos foram preservados e reiniciados. Não foi executado benchmark
controlado 2 versus 4; paralelismo deve ser tratado como uma decisão operacional, sem alegação de
equivalência numérica por causalidade. Os 120 resultados passaram comparação exata com T01.

O relatório T02.3 agrega folds OOF dentro de cada seed, distingue maio de desenvolvimento e não
usa âncoras intradiárias como observações IID. As correlações entre gradientes e ΔBrier são
descritivas, e não selecionam braços ou métodos. A tabela integral e as trajetórias ficam em
results/t02-dynamics-full-report-v5, fora do Git.
