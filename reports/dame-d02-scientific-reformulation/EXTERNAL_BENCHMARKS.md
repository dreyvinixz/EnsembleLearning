# Matriz externa proposta

As propostas foram selecionadas por disponibilidade de uma ordem temporal,
definição auditável de alvos, possibilidade de pareamento e diversidade de
domínio. Foram consultados catálogos, artigos e licenças. A D02 não
baixou observações, treinou modelos ou examinou resultados desses benchmarks.
Licença do código e permissão de uso dos dados são verificações separadas.

| Papel | Fonte e acesso | Desenho temporal proposto | Condições e limitações |
|---|---|---|---|
| Estrato primário financeiro externo · ECB EXR | Taxas de referência diárias USD, JPY e GBP por EUR, fluxo EXR, chaves `D.{USD,JPY,GBP}.EUR.SP00.A`. API SDMX documentada, cliente próprio a implementar. A política de reutilização permite estatísticas públicas padrão com atribuição, dados/metadata reproduzidos fielmente e ressalvas para terceiros. Publicar código, IDs e hashes, sem redistribuir transformação da série como estatística ECB. | Proposta de desenvolvimento 1999–2019, calibração e elegibilidade 2020–2021, avaliação selada em 2022, 2023 e 2024–2025, sujeita a verificação prévia de exposição e de vintages. Prever probabilidade de aumento da taxa frente ao valor publicado na origem, em 1/2/3 publicações observadas, com igualdade como classe 0. Registrar a chegada efetiva de cada observação. | É uma taxa de referência, em frequência diferente de WIN, e não preço de execução. O horário usual de atualização é de cerca de 16h CET. A chegada efetiva depende de registro. Sem vintages, transferir o estrato para coleta prospectiva ou mantê-lo exploratório. Moedas no mesmo dia compartilham choques, portanto usar o dia conjunto. |
| Estrato primário externo não financeiro · ElectricityLoadDiagrams20112014 | UCI, Artur Trindade (`trindade2015` no BibTeX), DOI `10.24432/C58C86`, CC BY 4.0 com atribuição, arquivo temporal e código cliente genérico do UCI. | Proposta de desenvolvimento 2011, calibração 2012, avaliação selada nos semestres de 2013–2014. Por cliente, prever aumento de consumo em 1/2/3 intervalos fechados de 15 minutos, com igualdade classe 0. Usar clientes ativos segundo critério congelado nos dados disponíveis até 2012 e pesos iguais por dia, sem impor que consumidores sejam réplicas independentes. | A UCI documenta zeros de clientes ainda inativos e duplicações/agregações na mudança de horário. Excluir janelas que toquem dias de mudança e fixar a interpretação de tempo local antes da abertura. Assumir disponibilidade no fechamento apenas sob contrato aprovado e reportar a simulação. A série é pública e histórica, então exigir custódia e triagem de exposição. |
| Estresse externo secundário · Gas Sensor Array Drift | UCI, Vergara (`vergara2012` no BibTeX), DOI `10.24432/C5RP6W`, lotes descarregáveis em formato LIBSVM. O rodapé indica CC BY 4.0, enquanto a descrição restringe o uso a pesquisa. Manter uso acadêmico, confirmar permissão antes de redistribuição ou outro uso e congelar a versão corrigida do lote 10. | Lotes 1–5 desenvolvimento, 6–7 ajustes internos com ordem de lote preservada, 8–10 reservados. Tarefa Etanol (classe 1) versus demais, medida após leitura completa do ensaio. Congelar exclusões só por estrutura e disponibilidade documentada. | O corpus tem dez lotes e não garante ordem fina confiável dentro do lote. Serve para sensibilidade a drift, sem teste confirmatório baseado em linhas ou substituição de um dos estratos primários. |
| Replicação futura do WIN com vintages | Nova coleta B3/fornecedor autorizado e adaptador BovDB com contrato explícito, direitos ainda por confirmar. Não há dados ou código externo liberados por esta proposta. | Períodos prospectivos de pelo menos três janelas não sobrepostas depois do registro e do início de logs auditáveis. Um segundo instrumento, por exemplo dólar futuro WDO, é réplica de domínio condicionada a disponibilidade e permissões. Manter WIN e WDO no mesmo bloco por pregão quando coexistirem. | B0 histórico segue NOT_EVALUATED. Nenhum novo período WIN, nem junho, ganha status confirmatório por simples recorte de datas. Tarefa financeira causal alternativa deve ser registrada separadamente, com alvos e fontes definidos para a nova coleta. |
| Mecanicista sintético | Gerador proposto abaixo, sem dados de terceiros, código ainda inexistente. Publicação futura com licença aprovada pelos autores. | Replicações independentes de séries temporais, desenho fatorial pré-fixado, mesmas sementes de gerador para contrastes pareados e separação de treino, calibração e avaliação. | Resultados sintéticos identificam comportamento sob as manipulações construídas. A validade em mercados ou sensores depende de evidência externa. |

Metodologia e acesso. [ECB EXR](https://data.ecb.europa.eu/methodology/exchange-rates) ·
[API ECB](https://data.ecb.europa.eu/help/api/data) ·
[Política ESCB](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) ·
[UCI Electricity](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) ·
[UCI Gas Sensor](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset)

## Comparadores externos concretos

- **DESlib META-DES e KNORA-E**, BSD de três cláusulas. Reusar a seleção
  dinâmica sobre o mesmo roster, com o conjunto de referência DSEL
  cronológico e elegível. Registrar o tratamento de conjunto vazio pela
  política original e exigir que o escore submetido seja probabilidade
  comparável. O Brier primário não usa votos ou escores sem interpretação
  probabilística. Adaptar somente como baseline secundário e divulgar
  adaptações, pois o espaço de informação original do DES pode diferir.
  [Artigo e software](https://jmlr.org/papers/v21/18-144.html) ·
  [Licença DESlib](https://raw.githubusercontent.com/scikit-learn-contrib/DESlib/master/LICENSE.txt)
- **Hierarchical stacking** para checagem de proximidade, com demonstrações
  e código dos autores. A formulação publicada usa log score e informação
  dependente do contexto; sua execução é opcional e secundária. Licença de
  reutilização não localizada na página do repositório. FFORMA e ADDE são
  referências de agregação de previsões, em grande parte contínuas, sem
  copiar os seus rankings para classificação binária. [Hierarchical stacking](https://doi.org/10.1214/21-BA1287) ·
  [Código dos autores](https://github.com/yao-yl/hierarchical-stacking-code) ·
  [FFORMA](https://doi.org/10.1016/j.ijforecast.2019.02.011) ·
  [ADDE, código MIT](https://github.com/benediktschulz/ADDE)
- **Wild-Time** orienta a escolha entre teste fixo e fluxo de atualização.
  O código de benchmark é MIT e os termos de dados são específicos de cada
  componente. O benchmark é referência metodológica, sem uso de seus datasets
  nesta proposta primária. [Artigo](https://arxiv.org/abs/2211.14238) ·
  [Código e licenças](https://github.com/huaxiuyao/Wild-Time)

## Gerador sintético e controles

A proposta usa um centro previsível `qₜ ∈ [0,25;0,75]` oriundo de um
processo AR(1) estacionário e reescalado, um regime Rₜ ∈ {−1,+1} gerado por
cadeia de Markov simétrica e `Yₜ ~ Bernoulli(qₜ + gRₜ)`. Os dois extremos
fixos em cada âncora são `qₜ ± a`, com a = 0,15 e g em {0; 0,05; 0,10}.
Seis probabilidades interiores são perturbações limitadas, com erros
comuns e idiossincráticos controlados; manipular redundância com duplicatas
exatas ou ruído interior, mantendo extremos e número de especialistas.
O regime começa em distribuição estacionária. No controle de regime oculto
e independente no tempo, as probabilidades disponíveis não revelam R.
No cenário visível, uma vista permitida contemporânea (por exemplo um
horizonte auxiliar) carrega um sinal ruidoso sobre R. Esse sinal é produzido
antes do sorteio de Y. Mantendo a vista do horizonte-alvo fixa, o envelope
e o oráculo realizado permanecem idênticos no pareamento visível/oculto.

Prescrever persistência, por exemplo P(Rₜ=Rₜ₋₁) em {0,50; 0,90},
visibilidade {oculta; acurácia do sinal 0,80}, relação sinal–regime
{estável; invertida no teste} e redundância {interiores distintos;
duplicatas}. Cruzar composição em análise secundária separada com dois
especialistas adicionais de qualidade alta versus baixa e o mesmo
aumento de cardinalidade, definidos por parâmetros do gerador, nunca
pelo desempenho no teste. Comparar Brier OOF, taxa de ganho material,
rank, dispersão das probabilidades e dos pesos e distância ao ótimo
condicional conhecido. Uma duplicata exata preserva a casca convexa
apesar de poder mudar a parametrização e a regularização. Em condição
oculta com R independente e g positivo, um oráculo realizado pode
melhorar sem que a informação disponível permita beneficiar-se de R.

As janelas públicas históricas propostas não são inéditas para a
comunidade. Custódia, registro de exposição e critérios fechados são
necessários. Se o conjunto puder ter orientado decisões nesta equipe ou
faltarem logs de disponibilidade, não o promover a confirmação. A
licença dos datasets é revalidada antes de baixar, derivar ou distribuir
qualquer artefato. [Condições de abertura](CONFIRMATORY_PROTOCOL_DRAFT.md)
