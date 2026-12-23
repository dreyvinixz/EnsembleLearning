# E01.3 · Estimando global e planejamento de poder em MTL

Para uma seed, calcule os quatro Briers sobre as mesmas âncoras
de cada pregão e forme A(s,l) = G(s→l) − G(l→s). Os pregões recebem
pesos iguais e as seeds fixadas têm pesos iguais. O estimando global
usa a média dos três pares, definidos pela hipótese de ordenação.
A família secundária preserva os três pares. Um A positivo pode
aparecer com ambos os ganhos negativos. Relatar A junto dos dois G
e dos três pares evita confundir menor perda de transferência com ganho.
As hipóteses foram motivadas pelo T01 observado.

| Período exploratório | A(5,10) | A(5,15) | A(10,15) | A global |
| --- | ---: | ---: | ---: | ---: |
| Fevereiro–abril OOF | +0,000749 | +0,003737 | +0,001863 | +0,002116 |
| Maio desenvolvimento | +0,002401 | +0,002138 | +0,001357 | +0,001965 |

O global foi positivo em 9/10 e 8/10 seeds, respectivamente. Essas
seeds compartilham pregões. O desenho A de E01.1 documentou
subcobertura em amostras curtas. E01.3 não aproveita a redução para
um único estimando primário como correção automática. Resultados do
desenho de agregação D02 permanecem separados.

## Simulação de planejamento

A grade tem 3.024 combinações e 2.048 réplicas por condição de gerador.
Variam comprimento, dependência AR, correlação entre três contrastes,
escala de variação, direção dos efeitos e componente aleatória
de seed. A variância conhecida é uma referência diagnóstica otimista.
HAC Bartlett aplica quantidade de lags floor(n^(1/3)). O global
usa IC bilateral de 95% e os três pares usam Bonferroni bilateral.
Os efeitos opostos mantêm média nula por construção, sem deixar de
gerar alternativas na família de pares. Pequeno resíduo de ponto
flutuante no cálculo da média tem módulo menor que 1e−15. Avaliar
esses casos pelo erro bilateral do global, e não por seu sinal numérico.

| Pregões | AR(1) | Poder global com variância conhecida, efeito 0,001 | Cobertura global HAC | Cobertura conjunta HAC |
| --- | ---: | ---: | ---: | ---: |
| 17 | 0,60 | 0,135 | 0,727 | 0,585 |
| 59 | 0,00 | 0,858 | 0,927 | 0,925 |
| 59 | 0,60 | 0,331 | 0,834 | 0,778 |
| 240 | 0,60 | 0,864 | 0,887 | 0,874 |
| 960 | 0,60 | 1,000 | 0,914 | 0,921 |

O exemplo usa DP marginal 0,003, correlação transversal 0,60
e seeds congeladas. Com 240 pregões autocorrelacionados, poder
do controle de variância conhecida é 0,864. Ao mudar o estimando
para novas seeds, cai para 0,379 com dez seeds e 0,526 com vinte no
cenário aditivo. Em 59 pregões com AR 0,60, o tamanho efetivo é
15,23 e FWER nominal pode ser excedido com HAC. O erro MC máximo
é 0,0111 com 2.048 réplicas. O aparente poder de HAC em células
com baixa cobertura reflete, em parte, intervalos estreitos demais.
O plano não declara 240 pregões suficientes para confirmação.

![Poder no desenho condicional](power.png)

Cada A carrega contrastes de IL compartilhados. Na ordem dos pares
(5,10), (5,15), (10,15), sua contribuição de IL é
(IL10−IL5, IL15−IL5, IL15−IL10). O termo IL10 cancela no global e
os termos IL5/IL15 têm coeficientes −2/3 e +2/3. Mesmo com ruídos IL
independentes e mesma variância, essa contribuição gera covariâncias
com sinais +, − e + entre pares. Com variância v de cada IL, a
componente de variância global é 8v/9 contra 6v/9 se essas três
diferenças fossem independentes. A grade de correlações iguais é
uma sensibilidade, sem presumir que reproduza essa matriz. A
validação futura deve gerar os ILs e MTLs conjuntamente e testar
covariância com sinais, compartilhamento de dias e heterogeneidade
entre janelas, antes de avaliar o procedimento em dados novos.

## Proposta revisada e gate

Congelar A global antes da coleta de períodos independentes. Manter
os três pares e os seis ganhos na divulgação. A precisão deve ser
planejada a partir dos pregões e da heterogeneidade de regimes, sem
contar seeds ou âncoras como novas jornadas. Propor dias contínuos,
pelo menos dois blocos temporais independentes coletados sob protocolo
fixo, com tamanho a definir em nova calibração que estime a dependência
admissível. Comparar pivôs calibrados da próxima grade contra o controle
paramétrico, incluindo efeitos mistos e controle de erro conjunto.
Maio e os 59 pregões já observados não entram como confirmação.
Nenhum novo método foi aprovado. O gate e a revisão humana permanecem.

As simulações levaram 7,5 s em CPU. A tabela publicada é um recorte
de planejamento. A grade integral está local e é reproduzível.

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1
python scripts/run_dame_e01_3.py results/dame-m03-e013-reproduction
python scripts/plot_dame_mission03.py e013 results/dame-m03-e013-reproduction /tmp/e013.png
```
