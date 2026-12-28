# DAME — Relatório final da Missão 02

A auditoria, o fortalecimento da fila e os três estudos autorizados
terminaram. A calibração independente não encontrou um procedimento
que passasse todos os critérios. T02.4 não encontrou valor preditivo
incremental geral nas trajetórias testadas. E01.2 mostrou ganhos
sintéticos com informação auxiliar estável e perdas sob inversão,
ocultação e ruído. A avaliação confirmatória D02 e o T03 real seguem
`REQUIRES_HUMAN_REVIEW`.

| Etapa | Resultado | Evidência e reprodução |
| --- | --- | --- |
| A00 | 120 braços auditados, 6.000 hashes T02.2 e 120 arquivos de previsões idênticos ao replay. Resposta por fold reconstruída sem alterar resultados anteriores. | [Auditoria e errata](../dame-e01-1/A00_AUDIT.md), [manifesto](audit-manifest.json) |
| A01 | Fila v2 com transições persistidas, lock, execução local restrita, verificação de hashes e proteção dos gates sensíveis. Cinco etapas autorizadas completas. | [Fila e controles](../dame-e01-1/A01_QUEUE.md), [estado](../../experiments/dame-autonomous-queue-v2.json) |
| E01.1 | 18 cenários finais em dois desenhos independentes, 512 repetições e 799 sorteios internos. Nenhum candidato aprovado. | [Relatório de calibração](../dame-e01-1/REPORT.md), [tabela de decisão](../dame-e01-1/gate.csv), [manifesto](../dame-e01-1/manifest.json) |
| T02.4 | 360 contrastes-seed-fold por momento. Em OOF retrospectivo, RMSE M3 0,015825 vs 0,007105 de M1. Em maio, 0,004307 vs 0,002885. | [Relatório de transferência](../dame-t02-4/REPORT.md), [comparações](../dame-t02-4/comparisons.csv) |
| E01.2 | 12 cenários, 24 seeds e 2.400 origens elegíveis por avaliação. RAW vs C01 ΔBrier −0,002706 com sinal parcial, +0,000606 oculto IID e +0,008918 sob inversão. | [Relatório de agregação](../dame-e01-2/REPORT.md), [tabela](../dame-e01-2/summary.csv), [manifesto](../dame-e01-2/manifest.json) |

A origem de ΔBrier foi confirmada com pesos iguais por pregão. As 540
linhas OOF do resumo por fold de T02.3 continham a resposta agregada do
período. A visão usada para T02.4 contém a resposta do próprio fold e é
arquivada separadamente. Os resumos originais por período continuam
consistentes com o estimando declarado. Os gradientes se associam ao
desempenho dentro da amostra, mas a suscetibilidade a novas datas e
a novas tarefas impede usar essa associação como critério de seleção.

Em E01.1, a subcobertura prévia de E01 reapareceu em um desenho com seeds
independentes. Em A, o MBB de cinco dias caiu de 0,781 de cobertura IID
para 0,465 sob AR(1) 0,60, com 59 pregões. Em B, o CBB studentizado bruto
atingiu 0,959 no IID, com poder de equivalência 0,838. Mesmo calibrado,
obteve 0,160 de cobertura com janelas acopladas. Sensibilidade a blocos,
marginais, FWER, potência, largura, erro Monte Carlo e classificação
em torno da margem estão nos relatórios. Simulações sob dependência
sintética não estabelecem cobertura em dados de mercado.

E01.2 separou C01 simplex e P1 softmax constante, e manteve a verdade
latente separada das features. A diferença entre gates dinâmicos e os
controles dependeu da qualidade e estabilidade da informação corrente.
Isso motiva hipóteses sobre estabilidade e atraso do sinal, sem
estabelecer nova arquitetura ou valor confirmatório.

## Checkpoints de código e validação

A base publicada foi `572de8d18c663a3a90b963ce76ca8c1fbe53c7c4`
em `research/dame-e01-synthetic` (PR #21), com os PRs #18–#20
auditados no relatório A00. A organização experimental preserva a pilha:

| Branch | Base de revisão | Conteúdo |
| --- | --- | --- |
| `research/dame-e01-1-inference` | `research/dame-e01-synthetic` | A00, A01, E01.1. [PR #22](https://github.com/dreyvinixz/EnsembleLearning/pull/22), `8167f8127f26ec10fd394935e4c6c8044f7d3429` |
| `research/dame-t02-4-transfer-value` | `research/dame-e01-1-inference` | T02.4. [PR #23](https://github.com/dreyvinixz/EnsembleLearning/pull/23), `5c3f94af8811dd8ab9d992cd84716d07b4e92f5b` |
| `research/dame-e01-2-mechanisms` | `research/dame-t02-4-transfer-value` | E01.2 e relatório final |

Fonte executada E01.1: `43717c5d8d4690255e35b36f7dc520f69883fe28`.
T02.4 tem SHA-256 de fonte
`758d088c93e2de292020ac918f4d3a8267e99d504de64a659161415bbe0bf36f`.
Fonte executada E01.2:
`cd66037bc2a79933b195911d78518aa0a28072ba4a360a1cb712904b2a73f76b`.
O CI remoto passou nos dois jobs, `pytest` e `neural`, nas revisões
científicas abaixo. O registro de CI foi anexado em commit documental
posterior no PR #24.

| PR | Revisão validada | Execução CI |
| --- | --- | --- |
| #22 | `8167f8127f26ec10fd394935e4c6c8044f7d3429` | [51424969254](https://github.com/dreyvinixz/EnsembleLearning/actions/runs/51424969254) |
| #23 | `5c3f94af8811dd8ab9d992cd84716d07b4e92f5b` | [51424999140](https://github.com/dreyvinixz/EnsembleLearning/actions/runs/51424999140) |
| #24 | `92c6a324f112a7d360410f462d7fad1aba4bb465` | [51425145677](https://github.com/dreyvinixz/EnsembleLearning/actions/runs/51425145677) |

Validação local da missão: 264 testes passaram e um foi ignorado.
Ruff e `git diff --check` passaram. Os manifestos foram verificados na
fila v2. Um teste local de contenção rejeitou acesso concorrente à fila
durante o lock. A reabertura de E01.1 e E01.2 concluídos conferiu as
evidências e preservou o hash da fila. As 360 linhas históricas por
seed e as 1.440 linhas de assimetria reconciliaram a resposta por período.
Os resultados brutos permanecem em diretórios imutáveis locais.
A custódia publicada contém apenas código, notas, figuras e tabelas
agregadas ou sintéticas. Os comandos por etapa estão nos relatórios
vinculados. A fila oferece `--verify` e execução restrita `--run`
após evidências das dependências.

E01.1 levou 407,5 s de parede somando desenvolvimento, calibração e
final, e 788,4 s somados pelos workers no estágio final. T02.4 levou
14,5 s e E01.2 levou 7,0 s de parede. Usamos CPU e uma thread BLAS
por worker. Nenhuma medição comparativa de paralelismo da GPU foi feita.

## Decisão para revisão humana

Manter o bloqueio confirmatório. Revisar como estimar dependência entre
janelas e variabilidade com pouco suporte temporal, com nova avaliação
sintética independente se houver protocolo revisado. Para T03, os
diagnósticos atuais servem para gerar hipóteses, com controles pareados
já definidos, e não sustentam iniciar uma intervenção real. Para
agregação, a evidência sintética favorece investigar informação
auxiliar estável e a sensibilidade a inversão em desenho controlado.
A autorização de qualquer trabalho real permanece explícita.

Junho, BCE EXR e UCI Electricity seguem reservados. Maio é somente
desenvolvimento. A disponibilidade histórica de B0 segue
`NOT_EVALUATED`. Os PRs permanecem separados e sem merge.
