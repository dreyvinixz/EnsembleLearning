# E01.2 — Mecanismos de agregação no gerador congelado

Ajustar agregadores leves usando oito especialistas em trajetórias artificiais.
Seeds 81000–81023. Warm-up 200, development 1500, calibration 401,
evaluation 2401, atraso 1, com descarte na fronteira. Development é a única
partição de ajuste. Calibration é uma verificação descritiva, sem seleção.
Avaliar a mesma configuração de regularização em todos os cenários.

| Cenário | Alteração em relação ao cenário de referência |
| --- | --- |
| visível parcial | parâmetros padrão do gerador, acurácia 0,80 |
| visível perfeito | acurácia 1,0 |
| visível ruído | acurácia 0,50 |
| oculto iid | ocultar sinal (persistência 0,50) |
| visível persistente | persistência 0,90 |
| oculto persistente | ocultar sinal relativo ao visível persistente |
| inversão | inverter sinal apenas em evaluation |
| redundância | compartilhar ruído 100% entre interiores |
| complementaridade | viés oposto +0,06/−0,06 nos dois primeiros interiores |
| qualidade individual | +0,06 em um interior, demais fixos |
| desacordo | raio 0,22 (endpoints), interiores fixos |
| desacordo estreito | raio 0,10, interiores fixos |

Sementes e fluxo de outcomes pareados. Alterar separadamente componentes;
complementaridade aqui é simetria de viés de especialistas, não acesso a um
novo sinal. Exigir resultados e verdade idênticos nas intervenções que
alteram apenas entradas, salvo a mudança explícita do regime persistente.
O canal auxiliar revela uma versão ruidosa do regime, conforme E00.
Medir diversidade por desvio médio entre especialistas, correlação dos erros
e rank efetivo da matriz de diferenças. Informar peso médio e dispersão por
especialista, Brier, risco excessivo sob eta_full, diferenças de Brier pareadas
e custo de ajuste. Reportar estabilidade entre seeds sem inferência confirmatória.

Comparadores: uniforme, melhor em development, C01 simplex, P1 softmax
constante, RAW e STRUCTURED. C03 adaptado ao tensor sintético de oito experts
por três tarefas (probabilidade alvo mais duas auxiliares). RAW usa os valores
das três escalas. STRUCTURED usa média, desvio, contrastes entre grupos de
endpoints/interiores e desvios por expert nas três escalas (desacordo relativo
ao consenso). Ajustar projeções só em development. Usar C03 sem busca
de hiperparâmetros e P1 sem inclinações, com a mesma penalização de intercepto.
A escala fixa da penalização das inclinações é 0,001 e o estimador C03
usa a especificação de otimização versionada. P1 iniciado na referência C01
suavizada e versão de sensibilidade uniforme. As referências são eta_current
com orientação verdadeira do cenário, projeção realizável com orientação
pré-inversão congelada, oráculo latente no envelope e oráculo retrospectivo
com y. Eta_current sob inversão é referência de informação corrente no
gerador, sem pressupor que o ajuste conheça a nova orientação.

Os modelos recebem somente previsões correntes. O regime, os rótulos e a
orientação de inversão em evaluation só entram nos escores e nos controles
analíticos. Histórico de rótulos não é contemplado. Comparar também RAW
utilizando apenas a escala alvo (desacordo sem auxiliares). Orçamento: piloto
de uma seed e depois até 24 trajetórias por cenário com retomada por seed,
máximo 30 minutos de CPU de parede, quatro processos e BLAS de uma thread.
