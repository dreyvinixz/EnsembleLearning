# DAME | Auditoria temporal de T01 e T02

**Parecer.** Preservar B5 é defensável para análise retrospectiva sob hipótese explícita de liberação antes do corte seguinte. Disponibilidade histórica e ausência global de vazamento permanecem NOT_EVALUATED.

## A. Estado técnico

Branch research/dame-t02-gradient-diagnostic, HEAD d3eb63e. Entrada limpa. Diagnóstico 8020ba6 e consolidação já commitados. Inventário desde b34f23e (M modificado, A adicionado):

```
M	AI_HANDOFF.md
M	docs/dame-t01-target-auxiliary.md
A	reports/dame-t01-t02-consolidation/RELATORIO.md
A	reports/dame-t01-t02-consolidation/source-sha256.json
A	reports/dame-t01-t02-consolidation/t01-metrics.csv
A	reports/dame-t01-t02-consolidation/t02-gradients-by-fold-epoch.csv
A	reports/dame-t01-t02-consolidation/t02-gradients-summary.csv
A	scripts/consolidate_dame_t01_t02.py
M	scripts/run_dame_t01_b5.py
M	src/ensemble_learning/cli.py
M	src/ensemble_learning/neural_training.py
M	src/ensemble_learning/tracking.py
M	src/ensemble_learning/validation.py
M	tests/test_neural_training.py
M	tests/test_validation.py
```

Nesta revisão, scripts/run_dame_t01_b5.py:63–69 passou a importar o treinador dentro de main. Antes, tests/test_dame_t01_pilot.py:4 carregava o script na linha 13, que exigia torch via src/ensemble_learning/neural_training.py:19. Falha reproduzida. scripts/consolidate_dame_t01_t02.py:8–11 suporta importação como módulo e execução direta. A CLI e summarize mantêm suas assinaturas. Em src/ensemble_learning/cli.py:123 e neural_training.py:24,272 foram ordenados imports e trocado dict por literal com os mesmos campos. Adicionados tests/test_dame_temporal_audit.py e este parecer. AI_HANDOFF.md atualizado. Sem commit ou envio.

**Verificação local** (.github/workflows/ci.yml:8–32). Coleta geral de 231 testes e coleta sem erro com importação de torch bloqueada em processo separado. A primeira simulação via sys.modules=None interferiu no SciPy e foi substituída por bloqueio de importação. Ruff acusou dois I001 e um C408, corrigidos. Ruff em src, tests e ambos os scripts passou. Sem instalação ou execução remota.

62 aprovados, zero falhas finais, 90 avisos. 169 ficaram fora da seleção conservadora. A suíte integral inclui treino mesmo em fixtures sintéticas (tests/test_classical.py:6 e tests/test_neural_training.py). Seleção usada em Bash:

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_{dame_temporal_audit,validation,pairing,dame_t01_pilot,dame_target_tasks,sequence_snapshot,sequences,contracts,splits,coverage,feature_contract,stage12_audit,audit_normalizer_impact,ensembles}.py tests/test_neural_training.py::test_prior_session_policy_preserves_historical_fold_population_without_fit
```

tests/test_dame_temporal_audit.py:9–39 cobre fim anterior, igual e posterior ao corte, liberação tardia ou ausente e imports. Ver também tests/test_validation.py:42,79,104 e tests/test_neural_training.py:354. Consolidação executada com torch bloqueado e OUT redirecionado a diretório temporário. t01-metrics.csv, ambos os CSVs de gradientes e source-sha256.json coincidiram byte a byte. O script usa caminhos fixos por padrão, portanto uma reexecução direta pode sobrescrever derivados. Nenhum arquivo de resultados anterior foi substituído.

## B. Contrato temporal

Em São Paulo, abertura o, fechamento nominal f=o+1 minuto, chegada utilizável a≥f. Âncora t=f e inferência lógica em t, com a=f simulada. Exigir a≤t para cada entrada. Execução física não cronometrada. Janelas de 60 minutos, mínimo de 48 candles fechados, decisões a partir das 10h até 18h. Aberturas de atributos 09h–17h59. Ver scripts/build_win_parquet.py:70,144, scripts/prepare_b0_baseline_snapshot.py:92–116, src/ensemble_learning/sequences.py:36–74 e contracts.py:108–118.

Segundo docs/auditoria-gerador-b0.md:13–26, o B4 trabalha por ativo e sessão, admite aberturas até 18h inclusive, agrega em 5/10/15 min, detecta sequências ascendentes e descendentes, seleciona extremos de fechamento, refina com minutos e pode deslocar o pivô pela barra macro seguinte. A classe se estende até o próximo pivô inclusive. Após o último fica nula. Sequência, extremos e refinamentos podem usar candles posteriores à âncora. segment_end_time é fronteira. A confirmação c, quando o pivô se torna definitivo, não é dedutível dessa fronteira nem do horizonte. Reconstrução documental, sem reexecução do gerador.

O intervalo conservador nominal [s,e] vai de 09h a 18h01. A finalização da fonte, cálculo e publicação p da versão utilizável podem ocorrer mais tarde. Exigir na realidade todas as entradas disponíveis, cálculo concluído e p<C com versões e revisões rastreáveis. C é a primeira decisão da partição seguinte interna ou externa, limite lógico de treino. Em implantação, o modelo também precisa estar pronto antes da inferência.

O adaptador une candles e alvos, retém contexto, registra e e simula publicação às 18h02 (scripts/prepare_b0_sequence_snapshot.py:39–61 e prepare_b0_baseline_snapshot.py:92–116). O treino mascara alvos inelegíveis em cópias, preserva contexto e exige os três alvos nas âncoras. Somente atributos autorizados entram na previsão. Informação futura no alvo é compatível com supervisão retrospectiva. Vazamento ocorreria se chegasse às entradas ou ao ajuste antes de estar disponível. Selecionar âncoras rotuladas retrospectivamente limita a população avaliada e não demonstra cobertura operacional.

## C. Evidências

| Afirmação | Classificação | Fundamento |
|---|---|---|
| Gerador auditado é sessão-local e usa pivôs retrospectivos | Comprovada no código documentado | Auditoria B0, linhas 13–18. Nenhum pregão seguinte necessário à lógica. |
| Apenas candles completos até 18h são lidos | Refutada como regra geral | Auditoria anterior registrou 176 candles iniciados às 18h na seleção dela. Não é contagem do F0 nem prova de mudança de classe. |
| Aberturas após 18h são necessárias | Refutada | Limite inclusivo 18h. Negócios durante esse último minuto podem ocorrer depois das 18h. |
| Cada classe estava confirmada e publicada às 18h ou 18h02 | Não verificada | Faltam registros individuais e versões. |
| Fonte e job terminaram antes do próximo corte | Assumida | Condição da simulação. |
| Fim informacional anterior prova disponibilidade | Refutada | Publicação pode atrasar mesmo com e<C. |
| A versão nunca sofreu revisão posterior | Não verificada | reports/dame-d02-scientific-reformulation/B0_AVAILABILITY_AUDIT.md:13. |

## D. Impacto experimental

Base em results/dame-t02-b5-gradient-20261217/seed42/IL_B5/manifest.json:4–6,258 e seed42 e seed43/pilot_manifest.json. SHA-256 F0 conferido em disco, f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff. 51.058 linhas em 97 sessões de 02/01 a 29/05/2026. Recalculados cortes e janelas. Comparação exata de quadros, inclusive índices, classes e nulos, com validação interna de 20% por sessão. 16 de 16 iguais.

| Mês | Ajuste interno | Validação interna | Reajuste | Avaliação B5 |
|---|---:|---:|---:|---:|
| Fevereiro |7638|2188|9826|7858|
| Março |13859|3825|17684|10091|
| Abril |22454|5321|27775|9029|
| Maio |29345|7459|36804|8121|

Nenhuma diferença observada na composição, efeito da purga ou âncoras. IL e MTL pareados por instrumento, sessão, decisão, escala, fold e classe dentro de cada seed (src/ensemble_learning/pairing.py:13–48). Seleção de épocas continua por perda B5 interna (neural_training.py:398,676,714–735). Não se inferiu igualdade de novos pesos, checkpoints ou previsões. Em outra base, mudanças de elegibilidade poderiam alterar gradientes e época escolhida.

Os oito runs pertencem à política anterior. Nos 26.978 casos OOF de fevereiro a abril, B5+B15 reduziu Brier contra IL em 0,00302 e 0,00077 nas seeds 42 e 43. B5+B10 mudou de sinal. Maio tem 8.121 casos de validação de desenvolvimento separada. Os 31.741 pares de gradientes apresentam alinhamento médio positivo e conflitos locais. Descrições sem prova de ganho geral, causalidade, benefício de pesos adaptativos ou lucro. Ver RELATORIO.md:9–24 e t01-metrics.csv:2–17 nesta pasta. A equivalência não se estende automaticamente a outros protocolos.

## E. Garantias por política

Em src/ensemble_learning/validation.py:53–104, tracking.py:48–65 e neural_training.py:69–89,658–661, snapshot mascara se o máximo de known_at atingir C e valida e<C e known_at<C para alvos presentes. No F0, known_at é simulado. O piloto fixa snapshot em scripts/run_dame_t01_b5.py:89–91. O padrão sem alvo específico também continua histórico. Novas chamadas com alvo explícito usam prior_session. Para reproduzir chamadas antigas fora do piloto, especificar snapshot. Configuração e manifesto registram a escolha (neural_training.py:877,909). O executor recusa diretório existente na linha 698.

prior_session exige data local anterior ao dia de C e e<C em cada tarefa rotulada. Igualdade, fim ausente ou posterior bloqueiam a linha inteira, inclusive para IL. A garantia vale para metadados corretos e corte válido. A máscara ignora known_at, mas contracts.py:127–140 ainda exige esse campo preenchido e ordenado no carregamento. O teste com disponibilidade ausente isola o validador de política. O F0 passa porque contém horário simulado.

- **Histórica comprovada** exige versão efetivamente publicada antes de C. Atraso real conhecido invalida a elegibilidade mesmo se a máscara simulada aceitar.
- **Simulada** permite avaliar o cenário definido pelo relógio artificial ou pela regra de sessão anterior.
- **Conservadora condicionada** exclui a sessão corrente e considera a sessão inteira. Pode ser menos restritiva que snapshot quando a liberação registrada é tardia.
- **Indeterminada** mantém NOT_EVALUATED sem evidência de publicação. Se o próprio intervalo for desconhecido, rejeitar a amostra na análise temporal.

## F. Decisão metodológica

1. Preservar B0 sob condição explícita mantém B5, os pares e a continuidade científica com baixo custo. Depende da hipótese de finalização.
2. Recuperar evidência histórica pode sustentar validade operacional sem mudar a tarefa. Exige rastrear versões e horários por sessão, possivelmente indisponíveis.
3. Reconstruir com limite rígido às 18h excluiria o último minuto aberto. Criaria nova versão do alvo, exigindo nova avaliação e perdendo comparabilidade direta. Tampouco provaria publicação instantânea.
4. Restringir alegações à simulação é imediatamente defensável e limita a generalização ao uso real.

Adotar 1 com o limite científico de 4. Sem treinamento, alteração de rótulos, consulta ao conjunto reservado, T03 ou nova arquitetura.

## G. Única próxima ação

Auditar a trilha de publicação do B0 nas 97 sessões do F0, vinculando cada versão à finalização da fonte, conclusão do job, publicação e revisões antes dos cortes aplicáveis. Essa é a lacuna que a igualdade de âncoras não resolve. Sem registros suficientes, manter NOT_EVALUATED.
