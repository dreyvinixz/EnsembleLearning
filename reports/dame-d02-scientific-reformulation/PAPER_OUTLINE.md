# Estrutura de oito páginas · artigo em inglês

**Título de trabalho:** *When Retrospective Complementarity Does Not Translate
into Learnable Gains in Expert Aggregation*

**Enquadramento proposto:** Negative Results, se a avaliação independente
demonstrar um limite informativo em condições definidas. Avaliações e
Benchmarks é uma alternativa se a contribuição verificável passar a ser um
protocolo generalizável e suficientemente distinto. A escolha depende do
conteúdo efetivamente concluído e da aprovação dos orientadores.
O edital do ICML 2027 prevê oito páginas de corpo principal, com
referências, apêndices e impacto fora do limite. Verificar as instruções
oficiais novamente antes de submeter. [Edital ICML 2027](https://icml.cc/Conferences/2027/CallForPapers) ·
[Instruções de autores](https://icml.cc/Conferences/2027/AuthorInstructions) ·
[Tipos de contribuição](https://icml.cc/Conferences/2027/ContributionTypes)

| Página | Seção e argumento | Estado da evidência |
|---|---|---|
| 1 | Introdução. Problema de pesar experts correlacionados ao longo do tempo, lacuna entre informação do oráculo e informação da decisão, perguntas e contribuições delimitadas. | O contraste motivador WIN/B0 cabe como estudo exploratório. Uma alegação geral exige confirmação. |
| 2 | Trabalhos relacionados. MoE, seleção de ensembles e oráculos, combinação probabilística condicional, diversidade e shift. Quadro distinguindo o desenho proposto dos precedentes. | Literatura e precedentes verificados. Novidade da combinação experimental ou de um eventual resultado teórico permanece hipótese. |
| 3 | Formulação. Brier condicional, envelope, oráculos por âncora e pregão, simplex e softmax constante. Identificabilidade dos logits, dos pesos e da probabilidade. | Demonstrações estabelecidas e aplicação à estrutura DAME. Uma extensão teórica de amostra finita ou sob mudança entra somente com prova. |
| 4 | Dados e desenho A01–D01. Partições OOF, anchors pareados, oito experts e liberação simulada B0. Esquema de cutoffs, disponibilidade efetiva e fluxo de validação. | Há hashes, replays e cronologia condicional. B0 real continua NOT_EVALUATED e maio teve exposição prévia. |
| 5 | Evidência exploratória. Oráculos (0,092083 por âncora e 0,162747 por pregão), redundância, qualidade versus diversidade, decomposição e contraste adaptativo–estático. | Valores e figuras D01 verificáveis em 19.120 âncoras/horizonte e 42 pregões. Associação e resultados negativos delimitados ao desenho. |
| 6 | Protocolo externo. Alvos, roster, controles, critérios de abertura, estimandos, comparação pareada e poder. Experimentos sintéticos para separar observabilidade e redundância. | Minuta disponível. A versão de submissão deve distinguir planejamento, registro efetivo e estudos executados. |
| 7 | Resultados externos e sintéticos. Reserva de espaço para efeitos, ICs simultâneos, cobertura, controles positivo/negativo e falhas. | Dependem de experimentos autorizados e evidência inédita para a equipe. Sem esses resultados, não preencher com simulações imaginadas ou reclassificar D01 como confirmação. |
| 8 | Discussão e limitações. Condições em que a adaptação pode ajudar, estimandos e generalização, robustez, conclusões; distinguir não superioridade, equivalência, inconclusão e validade de B0. | Lição localizada já sustentada. Discussão ampla depende da validação e da literatura adicional. Conclusão forte limitada ao que os ICs e amostras permitem. |

Apêndices propostos: pseudocódigo e grades, trilha de disponibilidade da informação,
auditoria de exposição, provas completas, detalhes de poder, datas e hashes,
tabelas completas e evidência negativa por condição. Acrescentar as
declarações de impacto e uso de IA conforme o edital e a política de
autores, e garantir anonimização. A outline não é uma submissão.

## Afirmações que podem entrar no estado atual

- No desenvolvimento WIN/B0 auditado, a C01 estática teve Brier macro
  0,165459. O menor Brier macro entre os DAME-8 foi 0,165482. Seus ICs
  em relação à C01 incluíram zero em duas famílias de sensibilidade D01.
- O retrospectivo por observação difere substancialmente do retrospectivo
  por pregão e da decisão baseada na informação disponível. A D01
  separou esses controles e relatou grande redundância entre IL/MTL.
- A avaliação existente é exploratória, condicional à reconstrução
  B0 e à liberação simulada, com dois folds externos e 42 pregões
  efetivamente avaliados. A identidade de Brier é matemática conhecida.

## Afirmações condicionadas a evidência nova

- Generalização a outro mercado, ativo, período ou dataset público, e
  qualquer evidência de ganho ou equivalência confirmatória.
- Isolamento experimental do efeito de observabilidade sob mesmo envelope,
  do efeito da redundância sobre pesos, ou do efeito da composição com
  controle de qualidade. Nenhum desses mecanismos foi estabelecido por
  intervenção controlada na D01.
- Contribuição teórica inédita, entrega de benchmark, proximidade a um
  limite de aprendizagem e disponibilidade histórica B0 em operação.
  [Decisão editorial](DECISION.md) · [Matriz de novidade](NOVELTY_MATRIX.md)
