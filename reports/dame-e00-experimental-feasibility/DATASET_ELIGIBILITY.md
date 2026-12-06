# Elegibilidade documental dos estratos externos

**BCE EXR e UCI Electricity: elegibilidade confirmatória bloqueada.**
O acesso público de catálogo e termos de uso puderam ser verificados. A
independência, a trilha informacional e a quantidade de dias efetivamente
elegíveis ainda não estão demonstradas. Maio e junho do estudo WIN,
assim como observações, rótulos e métricas dos recortes externos reservados,
ficaram fora desta verificação.

## BCE EXR · cotações de referência

- **Disponibilidade e acesso.** A documentação oficial anuncia séries
  diárias de referência desde 1999. A API SDMX retornou as três chaves
  `D.USD.EUR.SP00.A`, `D.JPY.EUR.SP00.A` e `D.GBP.EUR.SP00.A`
  pela opção `detail=serieskeysonly`. A resposta XML foi verificada
  sem elementos de observação. Não foi feita consulta de valores.
- **Direitos.** A política ESCB permite reuso das estatísticas públicas
  com citação da fonte, preservação do conteúdo/metadata distribuído e
  ressalva para material de terceiros. Registrar fonte, termos e versão
  no futuro pacote. Publicar transformações próprias separadamente das
  estatísticas originais e obter verificação de direitos antes de redistribuir.
- **Estrutura temporal.** Uma taxa de referência por moeda por dia TARGET,
  normalmente atualizada por volta de 16h CET segundo a documentação.
  A hora usual de atualização é uma descrição operacional, sem garantia
  de chegada por registro. O EXR contém outras frequências, então filtrar
  chaves diárias exatas. Usar o dia conjunto para USD, GBP e JPY. A
  cotação de referência serve para estudar previsão, sem inferência de
  preço de execução.
- **Vintages.** A documentação da API oferece `includeHistory` para
  versões anteriores e `updatedAfter` para deltas. A existência da opção
  não verifica cobertura de revisão, publicação inicial ou horário de
  chegada para essas chaves e datas. Uma auditoria autorizada e segregada
  deve testar os campos e a completude em janela de desenvolvimento e
  obter a linhagem por observação nos recortes. Sem prova suficiente,
  o histórico fica inabilitado para confirmação sob o desenho D02. A
  coleta prospectiva com recepção, UTC, hashes e revisões registrada
  por custodiante é uma alternativa futura, sujeita a aprovação.
- **Alvo proposto.** Após receber o valor da origem, estimar
  `1[taxa(t+h) > taxa(t)]` para h = 1, 2 e 3 publicações. Igualdade é
  classe 0. Pré-especificar o calendário comum e como tratar publicação
  faltante ou fora do horário. Apurar rótulo com o vintage definido no
  registro e admitir treino somente após a divulgação efetiva. Preservar
  as três saídas e agrupar todas as moedas do mesmo dia.

[Metodologia EXR](https://data.ecb.europa.eu/methodology/exchange-rates) ·
[Séries diárias desde 1999](https://www.ecb.europa.eu/stats/ecb_statistics/sdmx/html/index.en.html) ·
[API e histórico](https://data.ecb.europa.eu/help/api/data) ·
[Política ESCB](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html)

## UCI ElectricityLoadDiagrams20112014

- **Disponibilidade e direitos.** Catálogo de Artur Trindade, DOI
  `10.24432/C58C86` e CC BY 4.0. Documenta arquivo de 678,1 MB
  descompactado e download de 249,2 MB. Conservar atribuição, origem,
  hash e declaração de alterações. A E00 não baixou o arquivo.
- **Estrutura.** 370 clientes, intervalo de 15 minutos, 140.256 marcas
  potenciais no arquivo, 2011–2014. Clientes adidos aparecem com zeros
  anteriores à ativação. O arquivo usa horário português e 96 registros
  por dia. O ajuste de março contém zeros artificiais no intervalo
  descrito no catálogo e o de outubro agrega duas horas. São condições
  para máscaras e pré-registro, sem inferência sobre consumo.
- **Vintages.** O catálogo descreve um snapshot histórico e a convenção
  de horário. Não documenta a primeira entrega dos intervalos de cada
  medidor nem correções point-in-time. O fim do intervalo é o limite
  de leitura, sem comprovar disponibilidade na hora. Uma convenção de
  fechamento aprovada só sustenta uma reprodução simulada. Para
  confirmação sob o contrato D02, exigir logs equivalentes ou uma
  coleta externa com versão e disponibilização auditáveis.
- **Alvo proposto.** Por cliente elegível, `1[c(t+h) > c(t)]`, h =
  1/2/3 intervalos fechados (15/30/45 minutos), com igualdade na classe
  0. Fixar clientes usando somente histórico até 2012, convenção de
  rótulo do timestamp e máscara comum de DST, ausência e indisponibilidade
  de rótulo. Excluir janelas que cruzem intervalos inelegíveis.
  Agregar por dia civil documentado e manter clientes no mesmo bloco.

[Catálogo, metadados e licença UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

## Limites de calendário, sem observações

| Estrato e janelas D02 | Calendário potencial | Teto ilustrativo das janelas completas |
|---|---:|---:|
| EXR 2022 | 257 dias TARGET | 254 |
| EXR 2023 | 255 | 252 |
| EXR 2024–2025 | 256 + 255 = 511 | 508 |
| UCI 2013–2014, quatro semestres | 730 dias civis, ou 726 excluindo os quatro dias de transição de horário | 722 |

EXR conta segundas a sextas menos 1º de janeiro, Sexta-Feira Santa,
Segunda-Feira de Páscoa, 1º de maio, 25 e 26 de dezembro pela regra oficial.
A coluna de teto deduz os três últimos dias de cada janela para preservar
três publicações dentro dela. Para UCI, a coluna adicional exclui o dia
terminal de cada semestre como aproximação conservadora para uma grade
diária completa. Os tetos são 1.014 e 722 dias. Eles não são contagens
de observações, disponibilidade garantida ou tamanho efetivo. Falhas de
fonte, revisão, lacunas, atividade dos clientes e anonimização de
exposição podem reduzir o universo. [Calendário TARGET](https://www.ecb.europa.eu/press/pr/date/2000/html/pr001214_4.en.html)

## Custódia independente

A natureza pública permite acesso e também exposição prévia. Nenhum
custodiante foi designado e a independência das janelas D02 não foi
estabelecida. Antes de qualquer abertura, obter aprovação dos orientadores,
custodiante distinto da equipe de ajuste, inventário assinado de exposições
e permissões, manifesto com datas e vintages, logs de recepção e congelamento,
e avaliação única após selar a saída das previsões. Custodiar o snapshot e
armar a avaliação é trabalho futuro. Sem trilha suficiente ou com exposição
metodológica prévia, manter o recorte exploratório ou propor prospectivo
com autorização. [Orçamento](COMPUTATIONAL_BUDGET.md) · [Decisão](GO_NO_GO.md)
