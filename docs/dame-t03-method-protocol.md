# T03.0 — Protocolo prévio para intervenções de otimização MTL

## Escopo e motivação

O T01 GRU mostra efeitos direcionais variados e diferentes épocas efetivas por alvo. O T02.2
agora descreve gradientes sem intervir nos pesos. T03.0 prepara hipóteses e controles para
uma intervenção futura; esta etapa não treina em dados reais nem escolhe método a partir dos
efeitos observados no T01/T02.

## Métodos e estimandos

| Família | Regra de combinação | Pergunta e limite |
|---|---|---|
| Weighted MTL estático | `g = g_target + λ Σ g_aux`; congelar `λ` antes do experimento | Efeito de reduzir/aumentar pressão auxiliar. Escala da perda e número de auxiliares continuam relevantes. |
| Uncertainty weighting | Aprender pesos via incertezas homoscedásticas | Escala de tarefa muda junto com o objetivo; não equivale a otimizar Brier do alvo. |
| GradNorm | Ajustar normas por magnitude e taxa relativa de aprendizagem | Equilibra dinâmica entre tarefas; não garante preferência pelo alvo. |
| PCGrad | Projetar gradientes em conflito antes da soma | Intervenção local por pares; ordem e minibatch podem alterar o resultado. |
| MGDA | Combinação simplex de gradientes com menor norma | Busca direção comum/Pareto-estacionária; Pareto não implica melhor alvo. |
| CAGrad | Média dos gradientes regularizada pelo pior progresso local | Controla conflito global, sem preferência automática pelo alvo. |
| Projeção orientada ao alvo | Projetar `g_aux` contra `g_target` quando `g_aux·g_target<0`, então somar com coeficiente fixo | Testa uma regra dirigida ao alvo; remove um componente local, mas não representa causalidade nem garante generalização. |

GradNorm e incerteza são referências para balanceamento. PCGrad, MGDA e CAGrad representam
objetivos distintos de compromisso entre tarefas. A regra orientada ao alvo será tratada como
uma hipótese própria, não como equivalente às anteriores. A literatura também estuda transfer
gain e assimetria com alvo explícito.

## Hipóteses testáveis (ainda sem dados reais)

- H1: ponderação estática mais favorável ao alvo pode reduzir transferência negativa e também
  reduzir o benefício de auxiliares complementares.
- H2: conflito observado pode moderar o efeito de PCGrad/CAGrad, mas alinhamento instantâneo não
  é um substituto garantido para desempenho OOF.
- H3: GradNorm pode alterar a velocidade e o orçamento efetivo por alvo; portanto, uma aparente
  diferença de desempenho pode refletir checkpoints em pontos distintos da convergência.
- H4: regras direcionais podem diferir entre `A←B` e `B←A`; resultados devem conservar ambas as
  direções e todos os alvos/auxiliares predefinidos.

## Controles e requisitos de uma futura execução autorizada

1. Preservar T01 como referência histórica; usar novos identificadores e versões imutáveis.
2. Controlar IL, MTL uniforme, identidade sem projeção e peso auxiliar zero (redução a IL).
3. Parear inicialização do encoder/cabeça-alvo, seeds, folds, ordem de minibatches, pré-processamento,
   otimizador, critérios internos de seleção e refit.
4. Fixar uma intervenção por braço, coeficientes e critérios antes de avaliar OOF. Proibir HPO
   em OOF ou maio. Qualquer peso adaptativo deve usar somente sinais internos permitidos.
5. Selecionar checkpoints pela perda interna da tarefa-alvo para a comparação principal; registrar
   curvas e orçamento efetivo para separar ganho de transferência de velocidade de convergência.
6. Reportar Brier pareado por pregão como candidato primário, MCC/macro-F1/log loss secundários,
   nove contrastes direcionais e três assimetrias; preservar seeds, folds e magnitude/estabilidade.
7. Inferência temporal deve reamostrar blocos de pregões dentro de folds e passar primeiro pela
   calibração sintética E01/E00. Até lá, intervalos são exploratórios e não confirmatórios.

## Testes matemáticos sintéticos

As funções puras em `scripts/dame_t03_synthetic.py` verificam quatro identidades sem dados:

- pesos uniformes recuperam a média de gradientes do MTL;
- peso auxiliar zero recupera o gradiente-alvo;
- PCGrad mantém exatamente gradientes não conflitantes e remove a componente projetada de um
  par conflitante;
- uma projeção orientada ao alvo não reduz o produto escalar com o gradiente-alvo no caso
  conflitante construído; todos os resultados são determinísticos para uma ordem declarada.

Esses testes validam álgebra, não convergência, cobertura estatística ou eficácia preditiva.

## Referências primárias

- Chen et al., [GradNorm, ICML 2018](https://proceedings.mlr.press/v80/chen18a.html).
- Kendall et al., [Uncertainty weighting, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers_backup/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.pdf).
- Yu et al., [PCGrad, NeurIPS 2020](https://papers.nips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf).
- Sener e Koltun, [MGDA, NeurIPS 2018](https://papers.nips.cc/paper/7334-multi-task-learning-as-multi-objective-optimization).
- Liu et al., [CAGrad, NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html).
- [Target-oriented asymmetric transfer, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/60f9118a849e8e9a0c67e2a36ad80ebf-Paper-Conference.pdf).

## Gate

T03.0 conclui preparação sintética e revisão bibliográfica. Nenhum método de perda é ativado
no trainer GRU. Treinamento real com qualquer regra modificada aguarda revisão do pesquisador,
protocolo congelado, evidência de cobertura E01 e autorização explícita.
