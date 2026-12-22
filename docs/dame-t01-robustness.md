# T01 | Robustez e direção da transferência multitarefa

A campanha parte de `b24b31c` (PR #17). O [manifesto congelado](../experiments/dame-t01-robustness.json)
define três alvos, suas combinações de auxiliares e seeds 42–51. São 120 execuções
de quatro folds. A política é `prior_session`, condicionada à conclusão do B0
antes do corte. Disponibilidade histórica continua `NOT_EVALUATED`. O piloto B5
legado continua disponível para reprodução com sua configuração original.

## Execução e retomada

O primeiro estágio interrompe cada ajuste interno em até 20 épocas, com
paciência seis. Ele grava a curva da validação interna e o estado necessário
para continuar. Nenhum modelo do primeiro estágio é avaliado em OOF ou maio.
Se qualquer fold de qualquer um dos quatro braços de um mesmo **alvo e seed**
chegar à época 20 com paciência restante, esse grupo recebe teto 40. A seleção
dos 30 grupos e os hashes que a originaram são gravados antes de começar a
avaliação externa. Um fold que já consumiu a paciência mantém sua parada.

O segundo estágio recupera o melhor checkpoint, o último estado, o otimizador
e os geradores aleatórios. Ele continua do ponto salvo quando cabível e refaz
o ajuste no treino completo do fold pelo número de épocas escolhido pela
entropia cruzada sem pesos do alvo. As duas fases são etapas das mesmas 120
execuções, sem repetir épocas já gravadas. A perda ponderada por classe e a
média uniforme das tarefas ativas seguem iguais às do treinador original.

O encoder é inicializado com a seed pareada e a cabeça-alvo usa uma sequência
aleatória separada. A ordem dos lotes usa o DataLoader e um gerador próprio
restaurável. Os artefatos incluem hashes de encoder e cabeça-alvo, e da ordem
das âncoras de treino junto da seed e do tamanho do lote, no ajuste interno e
no refit. Gravar checkpoints e resultados em diretórios distintos evita
colisão entre braços. Retomada verifica hashes, protocolo, código, versões e
GPU. Artefatos verificados são reutilizados. Tentativas interrompidas ficam
em `attempts/` e podem ser examinadas. Retomar uma tentativa interrompida
começa essa etapa de novo a partir do último artefato publicado.

A GPU é reservada por trava entre campanhas T01, e cada worker tem processo
e diretório próprios. A admissão verifica VRAM e RAM livres com reserva por
worker e margem de 1 GiB em cada recurso. O padrão é dois workers, conforme o
benchmark dos quatro braços B5/42 na RTX 5060 Ti. A trava coordena este runner.
Processos externos podem disputar a GPU.

## Análise

O consolidador exige a campanha inteira, valida os hashes e verifica âncoras,
sessões, classes e identidade da inicialização e do lote. Para cada seed e
alvo, forma três contrastes MTL menos IL. O Brier primário tem média dentro
do pregão e peso igual entre pregões. A sensibilidade dá peso igual a cada
âncora. MCC e macro-F1 usam 0,5; log loss acompanha como métrica secundária.
Saídas incluem diferenças por seed, fold e período, dispersão de seeds e erro
Monte Carlo entre seeds condicionado aos pregões. Os três contrastes de
assimetria subtraem os efeitos das duas direções de cada par de tarefas.

Os ICs temporais usam blocos móveis de pregões consecutivos observados dentro
de cada fold, com os mesmos sorteios nos contrastes. São condicionados à média
das seeds da campanha. Usam máximos de desvios centrados e padronizados, com
famílias separadas de nove e três contrastes em cada período. O bloco primário
é de cinco pregões, com sensibilidade a três e dez. A margem de 0,001 Brier é
candidata. A simulação artificial usa os calendários de T01 e perfis de
dependência inspirados em E00. Os intervalos são diagnósticos e a cobertura
nominal exige calibração adicional. Fevereiro–abril é OOF exploratório. Maio
é validação de desenvolvimento separada.

## Comandos na raiz

Ativar o ambiente que tenha as dependências do projeto e PyTorch CUDA. A
variável `SNAPSHOT` deve apontar para o F0 Jan–Mai com o hash fixado no manifesto.

```bash
export PYTHONPATH=src:.
python scripts/run_dame_t01_robustness.py --dry-run
python scripts/consolidate_dame_t01_robustness.py coverage --reps 512 --draws 1499

# Com autorização para treinar, comparar execução em série e dois workers
time python scripts/run_dame_t01_robustness.py --benchmark --snapshot "$SNAPSHOT" --jobs 1 --output results/t01-bench-j1
time python scripts/run_dame_t01_robustness.py --benchmark --snapshot "$SNAPSHOT" --jobs 2 --output results/t01-bench-j2

python scripts/run_dame_t01_robustness.py --snapshot "$SNAPSHOT" --jobs 2 --output results/t01-robustness-v1
python scripts/run_dame_t01_robustness.py --snapshot "$SNAPSHOT" --jobs 2 --output results/t01-robustness-v1 --resume
python scripts/consolidate_dame_t01_robustness.py consolidate results/t01-robustness-v1 results/t01-robustness-v1-report
```
