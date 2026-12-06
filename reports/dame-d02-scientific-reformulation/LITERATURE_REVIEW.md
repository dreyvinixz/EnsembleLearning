# Revisão de literatura e evidência de proximidade

## Busca e seleção

Verificação em 6 de dezembro de 2026. Revisão narrativa e direcionada,
sem pretensão de exaustividade. Foram consultados PMLR, JMLR, NeurIPS,
anais de CVPR, páginas de periódicos, arXiv e repositórios indicados por
autores. Combinações usadas incluem `softmax mixture of experts
identifiability`, `dynamic ensemble selection oracle gap`,
`conditional forecast combination historical performance`,
`proper scoring rules stacking`, `ensemble diversity decomposition`,
`multitask negative transfer` e `temporal distribution shift benchmark`.
Prioridade para fontes primárias com ligação direta a uma pergunta D02 e
a pelo menos um conceito, controle ou desenho. Para 2024–2026, separar
ano da publicação final do ano de preprint. Separar material público de
reprodução completa e de licença reutilizável. Código e dados **não foram
executados ou baixados**. Uma indicação de código não constitui auditoria
da reprodução.

## Estudos fundamentais e próximos

Cada chave remete ao [BibTeX](references.bib). Em código ou dados,
“não localizado” descreve a verificação feita, sem afirmar inexistência.

| Linha e chave | Método, avaliação e relação com D02 | Código e dados verificados |
|---|---|---|
| Combinação de previsões · `bates1969` | Analisa pesos de previsões usando seus erros, com aplicação econômica histórica. Fundamenta combinação ponderada e comparação com pesos fixos, sem a tarefa binária da D02. | Artigo histórico e estudo empírico descrito, sem pacote de reprodução ou dataset reutilizável localizado. [Registro do artigo](https://doi.org/10.1057/jors.1969.103) |
| MoE · `jacobs1991` | Gate seleciona especialistas locais durante o aprendizado, com demonstração em discriminação de vogais. A ideia de pesos dependentes da entrada é anterior à C03. | Artigo e descrição do experimento disponíveis, sem arquivo oficial de implementação ou dados localizado. [Artigo](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) |
| Stacking · `wolpert1992` | Meta-aprendizado a partir das saídas produzidas fora do subconjunto de ajuste. Motiva o controle C02. O OOF cronológico com purge é uma adaptação de desenho. | Artigo histórico, sem código e pacote de dados oficial localizado na fonte consultada. [Artigo](https://doi.org/10.1016/S0893-6080%2805%2980023-1) |
| Diversidade · `kuncheva2003` | Compara medidas pareadas e não pareadas de diversidade de predições binárias e sua ligação com acurácia. O estudo documenta que a relação empírica não é uniforme. | Tarefas empíricas e simulações descritas, sem arquivo oficial de replicação localizado. [Artigo](https://doi.org/10.1023/A:1022859003006) |
| Persistência · `aiolfi2006` | Agrupa previsões por desempenho passado, combina previsões dentro dos grupos e regulariza pesos. É anterior direto para a ideia de inferir competência futura por desempenho passado. | Aplicação macroeconômica e regra descritas. Pacote completo de código/vintages não localizado. [Artigo](https://doi.org/10.1016/j.jeconom.2005.07.015) |
| Acurácia condicional · `giacomini2006` | Testa capacidade preditiva condicional de métodos usando diferenças de perda OOS e informação mensurável. Fundamenta formular estimandos condicionais e preservar séries de perdas pareadas. | Artigo e aplicações metodológicas disponíveis. Código e dados point-in-time completos não localizados. [Artigo](https://doi.org/10.1111/j.1468-0262.2006.00718.x) |
| Proper scoring · `brier1950`, `gneiting2007` | O primeiro documenta o escore quadrático de probabilidade em meteorologia. O segundo sistematiza propriedade e decomposições de regras de escore. A minimização do Brier pela probabilidade condicional e sua decomposição quadrática são conhecimento estabelecido. | Fundamentação matemática e exemplos descritos, sem bundle único de reprodução localizado. [Brier](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml) · [Gneiting e Raftery](https://doi.org/10.1198/016214506000001437) |
| DES e oráculo · `cruz2017`, `cruz2020` | META-DES.Oracle usa o oráculo de classificação para orientar meta-seleção de atributos de competência e avalia em problemas de classificação. DESlib oferece métodos dinâmicos, referências estáticas e um oráculo. O uso do oráculo para caracterizar a distância à seleção aprendida tem precedente próximo. | DESlib e exemplos disponíveis com BSD-3-Clause. O código da biblioteca e a lista de conjuntos dos artigos não implicam uma licença única de dados nem reprodução exata do otimizador META-DES.Oracle. [META-DES.Oracle](https://doi.org/10.1016/j.inffus.2017.02.010) · [DESlib](https://jmlr.org/papers/v21/18-144.html) · [Código](https://github.com/scikit-learn-contrib/DESlib) |
| Stacking probabilístico · `yao2018` | Combina distribuições usando escore próprio e predições leave-one-out, com validação preditiva Bayesiana. A D02 usa outra perda, separação OOF temporal e roster fixo de probabilidades binárias. | Artigo e exemplos descritos. Implementação de pesos disponível no pacote loo. A reprodução de todos os dados requer inspeção separada de suplementos. [Artigo](https://doi.org/10.1214/17-BA1091) · [Implementação](https://mc-stan.org/loo/reference/loo_model_weights.html) |
| Stacking condicional · `yao2022` | Pesos variam com covariáveis e têm pooling parcial. Mostra teoria e aplicações em que diferentes modelos são úteis regionalmente. É um dos trabalhos mais próximos da tese proposta. | Repositório oficial de demonstração e replicação, com pastas de eleições, GP e troca de poços. Licença de reutilização do código não localizada na página consultada; não equiparar ao CC BY do artigo. [Artigo](https://doi.org/10.1214/21-BA1287) · [Código](https://github.com/yao-yl/hierarchical-stacking-code) |
| Combinação baseada em features · `montero2020`, `fakoor2023` | FFORMA aprende ponderação por características de séries no M4. Fakoor et al. permitem pesos condicionados a quantil e características, com testes de regressão quantílica e procedimentos de calibração. Ambos antecipam a tese genérica de pesos contextuais. | FFORMA aponta para repositório da competição, e seu pacote posterior declara que não reproduz diretamente o M4. Fakoor disponibiliza código e descrição dos dados nos experiments. Licenças de cada corpus exigem verificação separada e os resultados originais não são comparações de Brier binário. [FFORMA](https://doi.org/10.1016/j.ijforecast.2019.02.011) · [Código FFORMA](https://github.com/pmontman/fforma) · [Fakoor](https://jmlr.org/papers/v24/22-0799.html) · [Código](https://github.com/amazon-science/quantile-aggregation) |
| Transferência negativa · `wang2019`, `standley20a` | Wang et al. formulam comparações com treino só na tarefa-alvo em transferência de domínio. Standley et al. medem cooperação e competição entre tarefas de visão sob orçamento. Discrepância IL–MTL no WIN descreve desempenho e não isola transferência. | Wang et al. descrevem experimentos em múltiplas tarefas de transferência, sem pacote oficial de reprodução localizado nesta busca. Standley publica código e instruções de obtenção do Taskonomy. Licenças das bases e pesos permanecem específicas. [Wang et al.](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_Characterizing_and_Avoiding_Negative_Transfer_CVPR_2019_paper.html) · [Standley et al.](https://proceedings.mlr.press/v119/standley20a.html) · [Código](https://github.com/tstandley/taskgrouping) |
| Shift temporal · `yaoWild2022` | Wild-Time compara divisão temporal fixa e fluxo em cinco aplicações. É precedente para estabelecer por protocolo a política de atualização, o acesso temporal e os regimes de teste. | Benchmark público, código MIT e termos de dados separados por componente no repositório. [Artigo](https://arxiv.org/abs/2211.14238) · [Código e licenças](https://github.com/huaxiuyao/Wild-Time) |
| Teoria da diversidade · `wood2023` | Decomposições de perda e risco incluem dependência entre membros e interação entre qualidade e diversidade. Antecede interpretar diversidade em relação à perda, além de métricas puras de espalhamento. | O PDF aponta a biblioteca Decompose para reproduzir os experimentos. Os regimes/dados não correspondem aos pregões WIN. [Artigo](https://jmlr.org/papers/volume24/23-0041/23-0041.pdf) · [Código](https://github.com/EchoStatements/Decompose) |

## Estudos recentes verificados · 2024–2026

| Chave e fonte | O que estabelece e diferença para D02 | Disponibilidade de reprodução |
|---|---|---|
| `nguyen24b` · ICML 2024 | Estabelece taxas de estimação em MoE multinomial logístico com gate softmax, incluindo interações entre parâmetros dos experts e da gate. A D02 tem experts congelados e perda de Brier com dependência temporal. O resultado não implica taxa para esse desenho. | PDF e OpenReview públicos e estudo teórico descrito. Pacote de code/dados não localizado nas fontes primárias consultadas. [PMLR 235:37617–37648](https://proceedings.mlr.press/v235/nguyen24b.html) |
| `dern2025` · ICML 2025 | Estuda os limites de ensembles de regressores de random features sobreparametrizados, com equivalências assintóticas a um modelo largo e experimentos. É um precedente importante para um artigo sobre limites, com um mecanismo matemático diferente do Brier em gates sobre OOF. | Há código oficial para reproduzir experimentos, incluindo geradores controlados. Licenças de entradas de terceiros, se reutilizadas, devem ser verificadas à parte. [PMLR 267:13369–13401](https://proceedings.mlr.press/v267/dern25a.html) · [Código](https://github.com/nic-dern/theoretical-limitations-overparameterized-ensembles) |
| `do2026` · AISTATS 2026 | Trata a não identificação por translação comum em gates Gaussianos e a hierarquia de medidas de mistura. A invariância dos logits é conhecida. A D02 distingue dela a não unicidade de decompor uma probabilidade escalar em pesos sobre experts fixos. | Artigo e apêndice abertos, com simulação e demonstração em proteômica do milho. Não foi verificado um pacote completo com licença de código e dados. [PMLR 300:5221–5229](https://proceedings.mlr.press/v300/do26b.html) |
| `schulz2026` · Machine Learning 2026 | Compara *linear pooling* e média de quantis em 12 conjuntos e sete estratégias de ensemble. Precedente próximo para estudar como composição e método de combinação interagem em distribuições preditivas. O objeto da D02 é probabilidade binária, sob ocorrência ordenada e hipóteses de informação. | Repositório ADDE MIT. O artigo aponta dados simulados e Wind no repositório. Os restantes dependem das respectivas fontes e termos. [Versão publicada](https://doi.org/10.1007/s10994-025-06946-3) · [Código](https://github.com/benediktschulz/ADDE) |

## Resultado da revisão para a reformulação

A combinação estática e dinâmica, a condicionalidade das vantagens,
o oráculo de seleção e a avaliação sob shift temporal são linhas maduras.
A revisão **não sustenta alegar ineditismo** para um gate linear softmax,
uma regra de combinação que minimiza Brier, a desigualdade entre oráculos,
uma medida usual de diversidade ou a análise de condição do simplex.
A proposta mais defensável é testar a dissociação entre oportunidade
retrospectiva e ganho OOF em um desenho que altere observabilidade, preserve
o envelope e use controles estáticos comparáveis. Esse desenho é uma
hipótese empírica a validar, e a revisão direcionada não estabelece que
ninguém tenha estudado a mesma interseção.

Antes da submissão, ampliar a busca bibliográfica para artigos que citam
Giacomini–White, META-DES.Oracle, hierarchic stacking e o trabalho de Dern,
além de OpenReview, AISTATS e periódicos de forecasting. Usar termos de
competência observável, dependência serial, mistura de experts congelados e
controle por oráculo pareado. Registrar achados concorrentes e adaptar
o posicionamento caso o desenho já exista.
[Matriz de novidade](NOVELTY_MATRIX.md)
