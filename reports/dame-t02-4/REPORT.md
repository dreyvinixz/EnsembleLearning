# T02.4 — Valor incremental das trajetórias

Com as famílias e os critérios congelados, adicionar trajetórias aumentou o
erro cronológico tanto no diagnóstico antecipado quanto no retrospectivo.
O resultado é exploratório e vale para esta matriz GRU, este ajuste ridge
e estes folds. Os coeficientes descrevem associação, com grande sobreposição
de sinais entre perda, geometria e convergência.

A auditoria A00 reconstruiu o ΔBrier por fold a partir de probabilidades
pareadas e preservou a tabela T02.3 original, que repetia o desfecho por
período em linhas de folds. O código T02.4 usou 360 linhas por momento (90
contrastes-seed por fold). Todos os braços tinham o prefixo até época 3.
A pontuação cronológica cobre 180 linhas de OOF, nos folds 02–03, e 90
de maio. Fold01 entra no treino, pois não tem um fold precedente para
avaliação cronológica. Maio usa modelos ajustados a fevereiro–abril e
continua sendo desenvolvimento.

| Informação | Período | RMSE M0 | RMSE M1 | RMSE M2 | RMSE M3 |
| --- | --- | ---: | ---: | ---: | ---: |
| Até época 3 | OOF | 0,003639 | 0,004755 | 0,009832 | 0,009994 |
| Até época 3 | Maio | 0,002463 | 0,002816 | 0,003664 | 0,003720 |
| Retrospectiva | OOF | 0,004967 | 0,007105 | 0,017170 | 0,015825 |
| Retrospectiva | Maio | 0,002110 | 0,002885 | 0,003953 | 0,004307 |

![RMSE cronológico por família e disponibilidade](rmse-forward.png)

O MAE, R² em relação à média de treino, Spearman e acerto de sinal estão
em [comparisons.csv](comparisons.csv). No retrospectivo, M3 elevou o R²
descritivo OOF de 0,120 (M0) para 0,509. Na validação cronológica, o
R² de M3 foi −27,91 em OOF e −1,87 em maio. O sinal cronológico de M3
acertou 48%/53% das linhas no retrospectivo e 47%/59% no antecipado.
Esses percentuais são contagens descritivas em grupos que compartilham
pregões e controles IL.

M2 superou M0 em **zero de dez seeds** em cada recorte e momento.
M3 superou M1 em duas seeds de maio no retrospectivo e zero nos
demais recortes. Os três erros de assimetria M3 excederam os de M0
em ambos os recortes e momentos. O ΔRMSE desfavorável permaneceu
com penalidade 0,01, 0,1 e 1, pesos por âncora e depois de retirar
persistência e razão de norma do bloco longitudinal. Também permaneceu
com o contraste ou a tarefa-alvo inteira excluídos do treinamento,
e com LOSO nas mesmas datas. LOSO mede generalização a outras seeds
sobre pregões compartilhados. No contraste excluído para alvo conhecido,
outros contrastes ainda podem reutilizar o mesmo IL.

O bloco longitudinal tem 81 atributos no antecipado e 162 no
retrospectivo antes de remover colunas constantes e codificar ausência.
A penalização e o ajuste são iguais entre famílias, mas a capacidade
efetiva pode mudar com o número e a colinearidade dos atributos. A ordem
cronológica reduz a quantidade de folds disponíveis para ajustar a
relação entre dinâmica e desempenho. Os resultados sustentam rejeitar
essas trajetórias como regra de seleção nesta campanha. Persistência,
dominância e AdamW continuam úteis como descrições para formular hipóteses.
O desenho não identifica efeito causal nem extrapola a junho.

A análise levou 14,5 s de parede em CPU. Os resumos publicados contêm
métricas agregadas. Matrizes, previsões por seed, ablações, assimetrias,
coeficientes e manifesto ficam na saída local. SHA-256 do manifesto:
`438953b8f68331a114bb64019030b7246a8f48ca554190680e95a92023993c90`.

```sh
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
python scripts/audit_dame_mission02.py results/dame-mission02-audit-reproduction
python scripts/run_dame_t02_4.py results/dame-mission02-audit-reproduction results/dame-t02-4-reproduction
python scripts/plot_dame_mission02.py diagnostics results/dame-t02-4-reproduction /tmp/dame-t02-4-rmse.png
```
