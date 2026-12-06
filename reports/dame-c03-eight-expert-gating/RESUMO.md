# C03 · Resumo executivo

Os sete gates DAME-8 foram avaliados em **19.120 âncoras por horizonte**,
em março e abril de 2026. **Nenhum reduziu o Brier macro observado frente
à agregação estática C01.** O melhor gate em Brier, FULL_RAW, obteve
**0,165482**, ante **0,165459** do estático. O intervalo simultâneo de 95%
da diferença foi **[−0,000027; +0,000072]**. O maior MCC macro observado
foi do CatBoost (**0,498531**).

As comparações RAW e estruturada com dimensão pareada tiveram efeitos
pequenos e de direções opostas em Brier, com intervalos incluindo zero.
A vista combinada FULL_RAW_STRUCTURED piorou em relação a FULL_RAW no
horizonte de 15 minutos, tanto em MCC quanto em Brier.

Na análise principal, **36 de 42 ajustes** apresentaram variação dos pesos
abaixo do limite pré-definido para comportamento aproximadamente estático
dentro do fold. Os pesos apresentaram maior variação entre seeds. Uma
inicialização alternativa produziu diferenças grandes em algumas células
de sensibilidade, apesar da convergência numérica.

Os resultados são exploratórios. A disponibilidade histórica de B0
segue `NOT_EVALUATED`, maio continua reservado e junho bloqueado.
Duas execuções reproduziram os hashes dos artefatos. [Relatório técnico](REPORT.md)
