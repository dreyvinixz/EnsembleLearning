# E01.1 — Calibração inferencial independente

**Nenhum candidato satisfez todos os critérios congelados.** O desenho A
trata as famílias de nove contrastes e três assimetrias do T01/T02, com
59 pregões OOF e 17 em maio. O B mantém dois contrastes e dois estratos
com pesos iguais, margem 0,001 e referência de 378 dias efetivos combinados
do D02/E00. Resultados de um desenho não validam o outro.

Os geradores, fluxos aleatórios e as condições de parada estão no
[protocolo](PROTOCOL.md). Desenvolvimento, calibração e avaliação final
usaram 96, 256 e 512 réplicas independentes por cenário e 399, 799 e 799
sorteios internos. Avaliação final cobriu 18 cenários, incluindo choques de
dependência entre janelas e inovações assimétricas inéditas. A decisão
usa limites de Wilson por célula, exige todas as células essenciais e
subordina poder e largura à validade. O erro MC externo máximo teórico
com 512 réplicas é 0,0221 (cerca de 0,0096 perto de cobertura 0,95).
O procedimento de calibração, o tamanho de amostra e a margem ficaram
congelados. Os cenários com efeito de seed ampliam o estimando e aparecem
como sensibilidade, fora do gate temporal condicional de A.

| Desenho e cenário, família primária | Procedimento | Cobertura conjunta | FWER misto | Largura média |
| --- | --- | ---: | ---: | ---: |
| A · IID, 59 dias | MBB 5 | 0,781 | 0,145 | 0,00281 |
| A · AR(1) 0,60, 59 dias | MBB 5 | 0,465 | 0,402 | 0,00401 |
| A · AR(1) 0,60, 17 dias | MBB 10 | 0,063 | 0,854 | 0,00405 |
| A · AR(1) 0,60, 17 dias | CBB studentizado | 0,885 | 0,072 | 0,02101 |
| B · IID, 378 dias | E00 básico, bloco 10 | 0,912 | 0,051 | 0,00104 |
| B · IID, 378 dias | CBB studentizado | 0,959 | 0,016 | 0,00113 |
| B · janelas dependentes | CBB studentizado calibrado | 0,160 | 0,670 | 0,00177 |
| B · janelas dependentes | Controle sintético com variância conhecida | 0,969 | 0,014 | 0,00965 |

![Cobertura por cenário, método e família](coverage.png)

## Auditoria do mecanismo estatístico

- **Borda e truncamento.** Em 17 dias e bloco 10, o MBB não circular
  concatena um bloco inteiro e sete dias do segundo. A frequência esperada
  de cada dia por reamostragem varia de 0,125 a 1,875, em vez de 1 para
  todos. A centragem na média bootstrap remove deslocamento do pivô,
  mas preserva a concentração da reamostragem e o subdimensionamento da
  variância. A versão circular uniformiza as frequências marginais, com
  novas adjacências artificiais nas bordas. O SB também modifica a
  adjacência e varia os comprimentos. Ambos dependem de estabilidade
  temporal suficiente.
- **Dependência e escala.** Para MBB 5, o erro padrão médio de A cai de
  84% do verdadeiro no cenário IID59 para 64% em AR(1) 0,60 com 59 dias.
  O tamanho efetivo analítico cai de 59 para 16,3 dias e chega a 4,8 com
  17 dias. Dobrar 59 para 118 dias elevou cobertura de 0,465 para 0,674
  sob AR(1) 0,60. Em AR(1) 0,30, variar a correlação transversal de
  zero a 0,90 alterou cobertura MBB de 0,580 para 0,793. O cenário de
  controle IL compartilhado ficou em 0,623. Heterogeneidade entre tarefas
  e janelas também reduz precisão. As colunas de viés, desvio empírico e
  escala estimada versus verdadeira permitem distinguir esses efeitos.
- **Simultaneidade e studentização.** O legado usa o máximo dos desvios
  absolutos, centrados e divididos pelo desvio padrão bootstrap fixo por
  contraste. É um pivô máximo padronizado de etapa única. O bootstrap-t
  CBB recalcula HAC por réplica. A melhoria de cobertura em alguns
  cenários teve custo de largura e poder. O HAC usa Bartlett e requer
  estimação adequada de autocovariância. Subsampling reduz o bloco em
  cada janela e também exige informação temporal suficiente. O cenário
  B acoplado viola a hipótese de independência entre janelas usada pelos
  métodos resamostrados. O controle de variância conhecida funciona
  como diagnóstico, pois conhece a covariância omitida. Referências
  primárias: [Künsch](https://doi.org/10.1214/aos/1176347265),
  [Politis e Romano, SB](https://doi.org/10.1080/01621459.1994.10476870),
  [Politis e Romano, subsampling](https://doi.org/10.1214/aos/1176325770),
  [Newey e West](https://www.nber.org/papers/t0055),
  [Romano e Wolf](https://doi.org/10.1198/016214504000000539).
- **Variabilidade entre seeds.** Para o estimando marginal com dez
  efeitos aditivos, incluir a variância de seed elevou a cobertura HAC
  bruta de 0,055 para 0,861. Essa decomposição pressupõe aditividade e
  as seeds não aumentam o número de pregões. Não é justificativa para
  usar HAC como inferência confirmatória.
- **Poder e MC interno.** Em B IID, o CBB studentizado bruto teve poder
  de superioridade 0,918 e de equivalência 0,838. Após calibração
  independente, ficaram em 0,855 e 0,727. Em B acoplado, a taxa de falsa
  superioridade na fronteira de −0,001 foi 0,207 mesmo calibrado.
  A diferença média do crítico ao reduzir os sorteios pela metade foi
  0,042 no MBB de cinco dias com 17 dias totais e 0,352 para o
  studentizado no mesmo cenário. Mais sorteios reduzem ruído do crítico,
  sem corrigir a variância incorporada pelo método.

A tabela [coverage-summary.csv](coverage-summary.csv) resume a cobertura por
método e versão. [gate.csv](gate.csv) mostra todas as decisões. As 712
linhas completas em `results/dame-e01-1-v2/final/metrics.csv` incluem
marginais, potência, FWER global e misto, inconclusão, deterioração,
sensibilidade a comprimentos e erro MC. Os resultados de E00 e E01
permanecem arquivados. O E01 original reutilizava a função e a seed de T01.
Aqui o MBB de legado foi testado com outro gerador e novas seeds.
A subcobertura voltou a aparecer, sem exigir que a faixa histórica de
0,059 a 0,883 se repetisse literalmente.

## Execução e recomendação

Quatro processos CPU, uma thread BLAS por processo. Parede de 23,4 s no
desenvolvimento, 124,1 s na calibração e 259,9 s na avaliação final. O
tempo somado por cenário na avaliação final foi 788,4 s. Uma amostra
de RSS agregado mostrou cerca de 0,85 GiB, com memória compartilhada
contada mais de uma vez. O desenvolvimento inicial
encontraram escala zero no cenário IID de B devido à criação de um
array inteiro com rho zero fornecido como inteiro. A correção usou
float antes de gerar as variâncias. A primeira tentativa parcial
ficou preservada em `results/dame-e01-1-v1`, e o fluxo corrigido seguiu
em v2 antes do congelamento final.

O manifesto congelado, os multiplicadores e o manifesto final estão
neste diretório. A fonte exata executada tem SHA-256
`a6327f3549e84a9843c619a7ecca491351da557d6d8c6bacc9085deb71e28133`
e foi publicada no commit `43717c5d8d4690255e35b36f7dc520f69883fe28`.
A versão atual contém limpeza de Ruff. Para reproduzir o hash de
fonte original, feche a reprodução sobre o commit citado.
A fonte do gráfico está no script de figuras.

```sh
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
ROOT=results/dame-e01-1-reproduction
timeout 3600 python scripts/run_dame_e01_1.py development "$ROOT" --jobs 4
timeout 3600 python scripts/run_dame_e01_1.py calibration "$ROOT" --jobs 4
python scripts/run_dame_e01_1.py freeze "$ROOT"
timeout 3600 python scripts/run_dame_e01_1.py final "$ROOT" --jobs 4
python scripts/plot_dame_mission02.py inference "$ROOT/final" /tmp/dame-e01-1-coverage.png
```

A amostra curta e a incerteza de dependência entre janelas são os
problemas a levar à revisão humana. Qualquer nova versão inferencial
deve ter uma nova calibração e avaliação sintética independente.
O gate confirmatório permanece fechado.
