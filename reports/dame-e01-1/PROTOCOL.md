# E01.1 — Protocolo congelado de calibração

Estimando sintético: média marginal por dia para nove deltas pareados. Uma família
secundária contém três diferenças entre direções (B5/B10, B5/B15, B10/B15).
Os folds sintéticos são independentes dentro da replicação. Cada vetor diário
é reamostrado conjuntamente e os blocos respeitam os limites de fold.

Gerador AR(1) estacionário com burn-in de 160 dias, inovações uniformes centradas
normalizadas e fator comum para correlação entre contrastes. Grade no JSON,
com desvios de referência 0,005, heterogeneidade de escala e rho por tarefa,
mudança de escala entre folds e efeito aleatório aditivo compartilhado por todas
as datas de cada seed. O efeito de seed é gerado para dez seeds independentes
e estimado com as médias pareadas entre direções. O alvo nesse cenário é a
média sobre novas seeds e dias. Nos outros cenários a componente de seed é zero.
A variante exclusiva da avaliação final acrescenta inovações assimétricas e
mudança de escala intrafold. Os deltas têm suporte dentro de [-1,1].
O n efetivo temporal por contraste usa a variância exata da média AR(1)
com o calendário e as escalas do gerador, antes do efeito de seed. Usa-se
cada fold como estrato fixo com peso proporcional ao número de dias.

Candidatos: MBB centrado max-T legado; CBB e SB centrados max-T; CBB com
studentização HAC recalculada a cada sorteio; subsampling com blocos contíguos
de comprimento floor(sqrt(n_fold)) dentro de cada fold, centragem no valor pontual
e escala sqrt(b/n) por fold; HAC Bartlett com Bonferroni bilateral; CBB e HAC
com a componente entre seeds adicional. O CBB com seeds soma sorteios
centrados de seeds aos desvios temporais. O HAC com seeds soma a variância
das médias por seed dividida por dez. Essas decomposições pressupõem efeitos
aditivos. Reportar sensibilidade MBB (blocos 3, 5, 10), e crítico normal simples
para mostrar o efeito de ignorar multiplicidade. Lags HAC = min(5,n_fold-1).
Studentização por HAC é regularizada por 1% da variância IID do estimador
quando necessário. O crítico marginal usa 95%, o conjunto usa 95% para a
estatística máxima ou Bonferroni. Todas as comparações usam amostras pareadas.

Desenvolvimento descreve o comportamento bruto. Calibração estima multiplicadores
de largura por método e família (máximo entre células da razão quantílica
calibrada para cobertura conjunta 0,96, com piso 1). Congelar o arquivo de
multiplicadores e registrar seu hash antes da avaliação final. Reportar os
métodos brutos e calibrados; o conjunto final não determina o multiplicador.
Fluxos independentes por fase, cenário, replicação e reamostragem.

Gate por método e versão (bruta ou calibrada), ambas famílias, todas as células
finais. Limite inferior Wilson 95% da cobertura conjunta >=0,925, limite
superior Wilson 95% da FWER mista <=0,075, e limite inferior Wilson 95% da
menor cobertura marginal nominal >=0,90. Na célula IID com 59 dias também
exigir poder médio simultâneo >=0,80 nas alternativas não nulas de 0,003 e
largura média simultânea <=0,006 Brier em cada família. São tolerâncias
operacionais de simulação. Se nenhum passar, manter o gate fechado.
Mesmo que um passe, exigir revisão humana. Não escolher a partir de dados reais.

Erro I global e cobertura conjunta são complementares por equivariância a
translações. Erro I misto e poder calculados com deslocamentos de ±0,003
no mesmo erro simulado. Forçar pelo menos uma direção não nula e uma nula
em cada família. Reportar média e pior cobertura por coordenada, erro MC,
viés, variância empírica, escala estimada, largura e custo. A independência
entre folds e a forma aditiva das seeds limitam a extrapolação.

Referências: [Künsch, 1989](https://doi.org/10.1214/aos/1176347265),
[Politis e Romano, 1994, stationary bootstrap](https://doi.org/10.1080/01621459.1994.10476870),
[Romano e Wolf, 2005, controle múltiplo](https://doi.org/10.1198/016214504000000539),
[Newey e West, 1987, HAC](https://www.nber.org/papers/t0055).
