# C03 · Protocolo exploratório DAME-8

## Hipótese e população

A oportunidade retrospectiva de oito especialistas da C01 e a heterogeneidade
B01 motivam testar se pesos dinâmicos aprendíveis reduzem Brier frente à
agregação estática. B03/B04/B05 mostram ganhos pequenos, estimativas de vantagem
fracas e controles de capacidade incompletos. A C02 mostrou desempenho
classificatório próximo ao estático, com pior Brier para os novos agregadores.
A C03 é exploratória. Melhor desempenho é uma hipótese, e variação dos pesos
por si só não demonstra ganho.

Usar A04 OOF e as cinco definições B02 congeladas. Reutilizar a população da
C02 e todas as agendas C01/C02. Março é avaliado com histórico OOF de fevereiro,
abril com histórico de fevereiro e março. Aplicar os cortes simulados de
disponibilidade após cada pregão às 18h02. A disponibilidade histórica de B0
segue `NOT_EVALUATED`. A matriz primária usa a média das seeds e as
sensibilidades usam 42/43 separadamente. Maio fica reservado e junho bloqueado.
Manter as previsões, rótulos, limiares e resultados anteriores.

## Modelo e seleção

Para cada horizonte, fold e variante, usar sete coordenadas ortonormais de
Helmert no subespaço de oito logits de soma zero. Para uma matriz preditora
transformada Z, os pesos são softmax de (b + Z A) projetado nessas coordenadas,
e a saída é a média das oito probabilidades daquele horizonte ponderada pelos
pesos. As entradas full incluem somente previsões contemporâneas nos três
horizontes. A perda é Brier médio mais (lambda/2)||A||² e
(0,0001/2)||b − b_ref||². A referência b_ref vem da solução estática histórica
do mesmo histórico, com 5% de massa uniforme misturada para obter logits
finitos. A penalização fixa do intercepto evita divergência. Inclinações zero
recuperam pesos constantes e representam exatamente qualquer ponto no interior
do simplex. As soluções de fronteira da C01 são limites desta parametrização
e a solução simplex arquivada é preservada como controle externo exato.

Comparar as cinco vistas nativas B02 e mais dois controles estruturados
com dimensão pareada. Todas as vistas são centradas e escaladas por coluna
com dados de treino e transformadas via SVD com variância unitária nas
direções retidas. Vistas nativas mantêm todo o rank numérico. LOCAL_STRUCTURED
pareada retém os primeiros 8 componentes e FULL_STRUCTURED pareada retém 24.
Comparar com LOCAL_RAW e FULL_RAW nas dimensões correspondentes. Os pares
equiparam parâmetros e normalização da penalização, com a mesma função
objetivo e orçamento. Direções informacionais e distribuições fora da amostra
podem diferir. Medir o rank e os parâmetros em cada treino e reportar
complexidade efetiva como traço da suavização de Gauss–Newton local
com penalidade. A medida é uma aproximação local, sem equivalência funcional.

Para cada representação, testar quatro lambdas (0,003 / 0,03 / 0,3 / 3) nos
mesmos três blocos internos, 12 ajustes por célula. Selecionar pelo menor Brier
médio simples e desempatar em favor da maior penalização. Usar L-BFGS-B
com gradiente analítico e iniciar no intercepto de referência, com inclinações
zero. O ajuste exige solução finita, sucesso do otimizador e norma infinita
do gradiente ≤ 2×10⁻⁷. Reajustar no histórico externo elegível completo. Um
segundo ajuste externo por célula inicia com logits uniformes e mantém a
penalização selecionada, exclusivamente para diagnóstico de inicialização.
Resultados de avaliação e diferenças entre inicializações não orientam seleção.

## Avaliação e diagnóstico

MCC com limiar 0,5 é a métrica classificatória primária e Brier é a referência
probabilística. Herdar oito métricas, agregações e controles da C02. Registrar
as sete variantes de gate e os dez controles indicados, nas três variantes de
seed, por horizonte, fold, pool março–abril e macro com peso igual entre
horizontes. Na matriz principal, contrastar cada gate com cada controle,
LOCAL_STRUCTURED nativa e pareada contra LOCAL_RAW, FULL_STRUCTURED nativa e
pareada contra FULL_RAW e FULL_RAW_STRUCTURED contra FULL_RAW. Usar 5.000
reamostragens pareadas de pregões com reposição, estratificadas pelo fold e
compartilhadas entre horizontes. Calcular IC max-T de 95% simultâneo para
75 contrastes × MCC/Brier × três horizontes e macro. Seeds individuais são
sensibilidade descritiva.

Registrar pesos, quantis, entropia em nats, número efetivo de especialistas
(1/Σw²), distância L1 à estática histórica da mesma seed, variância de pesos
dentro e entre pregões, estabilidade entre folds/seeds e associação de Pearson
entre peso e erro quadrático realizado do especialista. A associação é
retrospectiva e marginal. Chamar o gate aproximadamente estático dentro de
uma célula quando a média de ||w − média(w)||₁ for menor que 0,05. Este limite
operacional presume redistribuição média menor que 2,5 pontos percentuais de
massa e é independente da distância ao controle C01.

## Registro de correção numérica

Antes de completar a primeira execução, o ajuste alternativo a partir de
pesos uniformes atingiu o limite de iterações em coordenadas diretas. A
implementação passou a pré-condicionar diagonalmente as coordenadas do
otimizador por 1/√(penalidade + 0,01). Na segunda tentativa, a parada por
redução relativa da função ocorreu com gradiente original 2,74×10⁻⁷, acima
do certificado de 2×10⁻⁷. A tolerância relativa `ftol` foi reduzida de
10⁻¹⁴ para 2,3×10⁻¹⁶. Mantiveram-se a função objetivo, os candidatos,
a regra de seleção, as duas inicializações, o limite de 500 iterações
e a exigência de convergência nas coordenadas originais. As tentativas
interrompidas não produziram tabelas ou comparações de avaliação.
