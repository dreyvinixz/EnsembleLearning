# Decisão científica · recomendação para os orientadores

**Recomendar A como direção primária**, com o DAME como família
experimental. A tese é estudar quando a complementaridade retrospectiva
se traduz em benefício aprendível sob redundância, mudança temporal e
controle estático forte. A D01 observou um oráculo amplo e ausência de
superioridade adaptativa demonstrada no WIN/B0. A literatura já trata
oráculos, pooling dependente do contexto e limites de ensembles. A
contribuição precisa vir de uma pergunta precisa, controles que
discriminem mecanismos e evidência independente. A recomendação depende
de aprovação dos orientadores.

| Alternativa | Argumentos favoráveis | Argumentos desfavoráveis | Critério de reconsideração |
|---|---|---|---|
| **A · Limites da agregação adaptativa** | Alinha o artigo ao resultado observado. Permite comparar adaptação com softmax constante e C01 simplex, combinar um contraste empírico independente e intervenções sintéticas, e preservar resultados negativos. | A D01 cobre somente dois folds externos de desenvolvimento e 42 pregões, com B0 não verificado. A distância entre oráculo e desempenho e a instabilidade temporal têm precedentes. Diferenças próximas de zero com IC largo podem ser pouco informativas. | Se os orientadores aprovarem, avançar apenas após revisão de sobreposição bibliográfica, confirmação de acesso a um conjunto elegível e um plano de poder plausível. Se a adaptação se mostrar superior sob as regras registradas, relatar onde e sob quais condições. |
| **B · Nova contribuição teórica com testes controlados** | Pode formalizar limites de excesso de risco de um gate com experts fixos sob regime parcialmente observável e dependência. Um limite com condição atingível, contraexemplo e implicações verificáveis pode ser mais geral que o caso WIN. | A projeção de η, invariância de translação e decomposição Brier são conhecidas. É incerto se existe um resultado novo, não trivial e útil que distinga a proposta da teoria de MoE, seleção condicional e ensembles recentes. | Reconsiderar como tese principal após formulação precisa, prova revisada que supere deduções padrão, revisão de anterioridade e testes que possam falsificar os mecanismos relevantes. |
| **C · Reformulação arquitetural** | Um mecanismo novo e motivado, por exemplo reduzir instabilidade sob quase duplicação mantendo resposta a um contexto estável, poderia ser testado diante de um diagnóstico reproduzido. | A base atual não mostra que a arquitetura seja o gargalo dominante. Uma busca motivada pelas métricas já observadas aumentaria multiplicidade e custo, sem resolver nem B0 nem a ausência de evidência externa. | Só reconsiderar se houver hipótese anterior à implementação e fundamentada em diagnóstico independente ou resultado teórico, com controle de capacidade e holdout novo. Nenhuma arquitetura foi implementada ou escolhida na D02. |

## Deliberações que permanecem abertas

- Aceitar ou rever o título e o escopo A. Escolher o tipo de contribuição
  pelo que for efetivamente demonstrado. A diretriz *Negative Results* do
  ICML requer um resultado informativo, evidência explicativa e
  originalidade, além de um experimento sem ganho.
- Validar o tamanho mínimo de efeito, a família primária, os comparadores
  e a custódia dos dados. Se falharem poder, direitos ou cronologia, limitar
  o manuscrito ou adiar uma alegação confirmatória. A proposta de 378 dias
  efetivos ilustrativos e a validação de vintages tornam a viabilidade
  pré-submissão incerta. O edital registra prazo de resumo em **14 de
  janeiro de 2027** e de artigo em **22 de janeiro de 2027**, ambos AOE.
  O cronograma não altera critérios de abertura ou evidência.
- Decidir se B0 entra como contexto exploratório ou recebe uma auditoria
  futura própria. A evidência atual justifica a primeira opção. Maio já
  expôs métricas de desenvolvimento e junho segue bloqueado. Os novos
  domínios propostos não herdam independência automaticamente.
- Planejar revisão de literatura complementar e a responsabilidade por
  dados, código, licenças, registro e relato completo, antes de uma nova
  autorização experimental.

[ICML 2027 e critérios](https://icml.cc/Conferences/2027/CallForPapers) ·
[Orientação sobre contribuição](https://icml.cc/Conferences/2027/ContributionTypes) ·
[Protocolo para deliberação](CONFIRMATORY_PROTOCOL_DRAFT.md)
