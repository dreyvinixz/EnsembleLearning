# Baselines para T04 e eventual T03

| Prioridade | Controle | Requisito |
| --- | --- | --- |
| T04 | IL por alvo e MTL uniforme (um e dois auxiliares) | Roster integral por arquitetura, mesmos splits, refit, treino interno, perda por tarefa e seleção por alvo. |
| T03 básico | Auxiliar fixo por ordem temporal, por permutação pré-fixada, e peso zero | Zero recupera IL na unidade de atualização. Usar orçamento comum de steps e manter o controle MTL original. |
| T03 temporal | Scheduler próximo a Wu 2021, com entradas de treino e validação interna | Comparar uma versão fiel ou declarar o substituto. Reportar custo bilevel e mesma oportunidade de seleção para controles. |
| T03 afinidade | Afinidade direcional por mudança de perda após passo virtual (Fifty) | Nenhum update nos modelos originais para diagnóstico desta missão. No futuro, usar gradiente e perda o mais próximos do optimizer real e medir erro de aproximação. |
| T03 alternativa | AMTL estático/direcional, ETAP para predição de ganhos, ForkMerge como intervenção de custo alto | Exigir dados de calibração independentes para estimador aprendido e contabilizar ramos/validação. Priorizar controles simples para o roster pequeno. |

T03.0 foi preservado. O T02.4 e o T02.5 são diagnósticos observacionais.
A adoção de qualquer intervenção real aguarda autorização científica,
comparadores aprovados, estimando congelado e validação temporal adequada.
