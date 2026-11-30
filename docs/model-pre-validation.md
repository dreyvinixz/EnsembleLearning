# Pré-validação dos modelos — WIN mensal v1

**Estado em 2026-11-30:** parcial; não liberar seleção final.

## População e desenho

A auditoria usou exclusivamente o snapshot de janeiro a maio, SHA-256
`f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`. A seleção
mensal dos contratos não foi alterada. Foram auditados cinco baselines clássicos
e 16 execuções neurais (MLP, CNN1D, LSTM e GRU; Independent e MTL; seeds 42/43).
As partições OOF de fevereiro–abril e validação de maio foram mantidas separadas.
Junho, seus dados e rótulos não foram acessados.

## Evidências disponíveis

- Correção do normalizador de inferência e testes com e sem refit.
- Inventário verificável de 32 execuções e 256 checkpoints refit; recuperação
  neural mensal das 16 execuções sem treinamento.
- Reprodução das probabilidades originais com erro máximo 0, igualdade de
  chaves e `y_true`, 105.297 previsões por execução.
- Matriz de cinco métodos clássicos e 16 execuções neurais, métricas recalculadas,
  contraste pareado por sessão e análise de multiplicidade de Holm.
- Testes de causalidade temporal no gerador real de features e primeira versão
  dos Quality Gates/MPGA.
- Suíte Linux: 91 aprovados no conjunto isolado completo já executado; uma
  repetição direcionada no overlay aprovou 25 testes. Ruff nos arquivos
  alterados, compileall e `git diff --check` passaram.

Resultados, hashes e detalhes quantitativos estão em
`reports/monthly-v1-corrected/REPORT.md` e
`docs/neural-normalization-correction.md`.

## Gates ainda abertos

1. **Disponibilidade dos rótulos/leakage:** `no_leakage_violation` está
   `NOT_EVALUATED`. A hipótese de disponibilidade B0 às 18:02 não é evidência
   histórica. Manter essa incerteza explícita; não marcar o gate como aprovado.
2. **Curvas de treino interno e validação interna por época:** indisponíveis nos
   checkpoints históricos. Se ainda necessárias, executar diagnóstico separado
   com hiperparâmetros e seeds congelados, identificando-o como nova rodada e
   sem misturar com recuperação.
3. **Estatística complementar:** paired max-T corrigido não foi recalculado; a
   comparação legado-mensal não foi atualizada para a correção.
4. **CI remoto:** a branch foi publicada, mas o status combinado do commit no
   GitHub não retornou checks (`statuses: []`); nenhum PR foi aberto. A
   verificação local/Linux não substitui o CI remoto.
## Decisão

Não declarar a tarefa ou Fase 11 concluída enquanto os critérios obrigatórios
forem pendentes. A recuperação quantitativa não demonstra ganho global. Não
executar DAME, tuning, seleção de features, ensembles adicionais ou avaliação
final de junho nesta etapa. Qualquer continuação deve manter a branch separada,
resultados imutáveis e o snapshot/roster atuais.


## Consolidação F0 corrigido — 2026-11-30

A rodada diagnóstica separada concluiu 16 execuções e produziu curvas internas por época; o max-T pareado corrigido para 21 métodos também foi calculado. Os agregados, figuras e detalhes estão em `reports/monthly-v1-corrected/REPORT.md`. A disponibilidade histórica real de B0 permanece `NOT_EVALUATED`; verificações causais e temporais são condicionais às hipóteses documentadas. A divergência legada de 174.189 versus 170.100 previsões permanece no backlog, sem substituir o histórico. O CI do commit anterior `2f7f7a8` passou; conferir o commit final após publicação.
